# -*- coding: utf-8 -*-
import argparse
import json
import os
import time
from pathlib import Path
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Model (copied/adapted from predict_once.py) ----
class PointEncoder(nn.Module):
    def __init__(self, geom_dim: int, d_model: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 32, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.geom_mlp = nn.Sequential(
            nn.Linear(geom_dim, 64), nn.ReLU(inplace=True)
        )
        self.proj = nn.Linear(128 + 64, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, patches: torch.Tensor, geoms: torch.Tensor):
        B, K, C, H, W = patches.shape
        f_img = self.cnn(patches.reshape(B * K, C, H, W)).flatten(1)
        f_geo = self.geom_mlp(geoms.reshape(B * K, -1))
        tok = self.proj(torch.cat([f_img, f_geo], dim=1)).reshape(B, K, -1)
        return self.norm(tok)

class SinPosEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor):
        return x + self.pe[:, :x.size(1), :]

class MacroTransformerSA(nn.Module):
    def __init__(self, geom_dim: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 1,
                 a_max: float = 3.0, drop_token_p: float = 0.0, use_posenc: bool = True,
                 logv_min: float = -10.0, logv_max: float = 6.0):
        super().__init__()
        self.point_encoder = PointEncoder(geom_dim=geom_dim, d_model=d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4,
            dropout=0.1, activation="relu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head_shared = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.ReLU(inplace=True))
        self.sa_head = nn.Linear(128, 2)
        self.q_head = nn.Linear(128, 1)
        self.a_max = float(a_max)
        self.drop_token_p = float(drop_token_p)
        self.use_posenc = use_posenc
        self.posenc = SinPosEncoding(d_model) if use_posenc else nn.Identity()
        self.logv_min = float(logv_min)
        self.logv_max = float(logv_max)

    @torch.no_grad()
    def _make_mask(self, B: int, K: int, num_tok: torch.Tensor):
        base = torch.arange(K, device=num_tok.device)[None, :] >= num_tok[:, None]
        return torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=base.device), base], dim=1)

    def forward(self, patches: torch.Tensor, geoms: torch.Tensor, num_tok: torch.Tensor):
        B, K = patches.shape[:2]
        tok = self.point_encoder(patches, geoms)
        if self.training and self.drop_token_p > 0:
            drop = (torch.rand(B, K, 1, device=tok.device) < self.drop_token_p)
            tok = tok.masked_fill(drop, 0.0)
        tok = self.posenc(tok)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, tok], dim=1)
        mask = self._make_mask(B, K, num_tok)
        out = self.enc(x, src_key_padding_mask=mask)
        h = out[:, 0]
        feat = self.head_shared(h)
        sa = self.sa_head(feat)
        s, a_raw = sa[:, 0:1], sa[:, 1:2]
        a = torch.tanh(a_raw) * self.a_max
        lvx = torch.clamp(s + a, self.logv_min, self.logv_max)
        lvy = torch.clamp(s - a, self.logv_min, self.logv_max)
        pred_logvar = torch.cat([lvx, lvy], dim=-1)
        q_logit = self.q_head(feat)
        return pred_logvar, q_logit

# ---- Utils ----
def read_input_bin(path: Path):
    with open(path, "rb") as f:
        header = f.read(16)
        K, C, H, W = np.frombuffer(header, dtype=np.int32, count=4)
        buf = f.read()
    arr = np.frombuffer(buf, dtype=np.uint8)
    if arr.size != K*C*H*W:
        raise RuntimeError("input_bin size mismatch")
    patches = arr.reshape(K, C, H, W).astype(np.float32) / 255.0
    return patches

@torch.no_grad()
def run_inference(patches: np.ndarray, mdls, device: str, G: int, cal):
    K = patches.shape[0]
    patches_t = torch.from_numpy(patches[None, ...]).to(device)
    geoms_norm = torch.zeros((1, K, G), dtype=torch.float32, device=device)
    num_tok = torch.tensor([K], dtype=torch.long, device=device)

    pred_logvars = []
    q_probs = []
    for mdl in mdls:
        lv, ql = mdl(patches_t, geoms_norm, num_tok)
        pred_logvars.append(lv.detach().cpu().numpy())
        q_probs.append(torch.sigmoid(ql).detach().cpu().numpy())
    pred_logvars = np.mean(np.stack(pred_logvars, axis=0), axis=0)
    q_probs = np.mean(np.stack(q_probs, axis=0), axis=0)

    ax, bx = float(cal["x"]["alpha"]), float(cal["x"]["beta"])
    ay, by = float(cal["y"]["alpha"]), float(cal["y"]["beta"])

    lvx = float(ax * pred_logvars[0, 0] + bx)
    lvy = float(ay * pred_logvars[0, 1] + by)
    lvx = float(np.clip(lvx, -5.0, 2.0))
    lvy = float(np.clip(lvy, -5.0, 2.0))
    vx = float(np.exp(lvx))
    vy = float(np.exp(lvy))
    q = float(q_probs[0, 0])
    return vx, vy, q

# ---- Server main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold_root", required=True)
    ap.add_argument("--calibrator_json", required=True)
    ap.add_argument("--geom_stats", required=True)
    ap.add_argument("--tmp_dir", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    stats = np.load(args.geom_stats)
    G = int(stats["mean"].shape[0])

    mdls = []
    for i in range(5):
        ckpt_path = Path(args.fold_root) / f"fold{i}" / "best_macro_sa.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(str(ckpt_path))
        ckpt = torch.load(str(ckpt_path), map_location=device)
        a = ckpt.get("args", {})
        d_model = a.get("d_model", 128)
        heads = a.get("heads", a.get("n_heads", 4))
        layers = a.get("layers", a.get("n_layers", 1))
        a_max = a.get("a_max", 3.0)
        logv_min = a.get("logv_min", -10.0)
        logv_max = a.get("logv_max", 6.0)
        mdl = MacroTransformerSA(geom_dim=G, d_model=d_model, n_heads=heads, n_layers=layers,
                                 a_max=a_max, drop_token_p=0.0, use_posenc=True,
                                 logv_min=logv_min, logv_max=logv_max).to(device)
        mdl.load_state_dict(ckpt["model"], strict=False)
        mdl.eval()
        mdls.append(mdl)

    with open(args.calibrator_json, "r", encoding="utf-8") as f:
        cal = json.load(f)

    seen = {}
    while True:
        try:
            for p in tmp_dir.glob("*.bin"):
                out_txt = p.with_suffix(".txt")
                t_bin = p.stat().st_mtime
                t_out = out_txt.stat().st_mtime if out_txt.exists() else 0.0
                key = (p.name, t_bin)
                if t_out >= t_bin:
                    seen[key] = True
                    continue
                if key in seen:
                    continue
                patches = read_input_bin(p)
                vx, vy, q = run_inference(patches, mdls, device, G, cal)
                tmp_path = out_txt.with_suffix(".txt.tmp")
                with open(tmp_path, "w", encoding="utf-8") as f:
                    K = patches.shape[0]
                    f.write(f"{K}\n")
                    line = f"{vx:.8g} {vy:.8g} {q:.8g}\n"
                    for _ in range(K):
                        f.write(line)
                os.replace(tmp_path, out_txt)
                seen[key] = True
        except Exception:
            traceback.print_exc()
        if (tmp_dir / "shutdown").exists():
            break
        time.sleep(0.01)

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
import argparse
import json
import os
import time
from pathlib import Path
import traceback
import shutil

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
        if len(header) != 16:
            raise RuntimeError("input_bin header size mismatch")
        K, C, H, W = np.frombuffer(header, dtype=np.int32, count=4)
        buf = f.read()
    base = int(K) * int(C) * int(H) * int(W)
    if len(buf) < base:
        raise RuntimeError("input_bin size too small")
    patch_buf = memoryview(buf)[:base]
    patches = np.frombuffer(patch_buf, dtype=np.uint8).reshape(int(K), int(C), int(H), int(W)).astype(np.float32) / 255.0
    extra = len(buf) - base
    geoms_raw = None
    if extra > 0:
        if extra % (4 * int(K)) != 0:
            raise RuntimeError("input_bin geom size mismatch")
        G_raw = extra // (4 * int(K))
        geom_buf = memoryview(buf)[base:]
        geoms_raw = np.frombuffer(geom_buf, dtype=np.float32).reshape(int(K), int(G_raw))
    return patches, geoms_raw

@torch.no_grad()
def run_inference(patches: np.ndarray, geoms_raw: np.ndarray, mdls, device: str,
                  G: int, mean: np.ndarray, std: np.ndarray, cal,
                  clip_lvx_min=None, clip_lvx_max=None, clip_lvy_min=None, clip_lvy_max=None):
    K = patches.shape[0]
    patches_t = torch.from_numpy(patches[None, ...]).to(device)

    geoms_norm = np.zeros((K, G), dtype=np.float32)
    if geoms_raw is not None:
        if geoms_raw.shape[1] == G:
            geoms_norm = (geoms_raw.astype(np.float32) - mean) / std
        elif geoms_raw.shape[1] == 21:
            raw = geoms_raw.astype(np.float32)
            idx_map = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23]
            for src, dst in enumerate(idx_map):
                geoms_norm[:, dst] = (raw[:, src] - mean[dst]) / std[dst]
        elif geoms_raw.shape[1] == 7:
            raw = geoms_raw.astype(np.float32)
            idx_map = [0, 1, 4, 10, 12, 18, 16]
            for src, dst in enumerate(idx_map):
                geoms_norm[:, dst] = (raw[:, src] - mean[dst]) / std[dst]
    geoms_t = torch.from_numpy(geoms_norm[None, ...]).to(device)
    num_tok = torch.tensor([K], dtype=torch.long, device=device)

    pred_logvars = []
    q_probs = []
    for mdl in mdls:
        lv, ql = mdl(patches_t, geoms_t, num_tok)
        pred_logvars.append(lv.detach().cpu().numpy())
        q_probs.append(torch.sigmoid(ql).detach().cpu().numpy())
    pred_logvars = np.mean(np.stack(pred_logvars, axis=0), axis=0)
    q_probs = np.mean(np.stack(q_probs, axis=0), axis=0)

    ax, bx = float(cal["x"]["alpha"]), float(cal["x"]["beta"])
    ay, by = float(cal["y"]["alpha"]), float(cal["y"]["beta"])

    lvx = float(ax * pred_logvars[0, 0] + bx)
    lvy = float(ay * pred_logvars[0, 1] + by)
    if clip_lvx_min is not None and clip_lvx_max is not None:
        lvx = float(np.clip(lvx, float(clip_lvx_min), float(clip_lvx_max)))
    if clip_lvy_min is not None and clip_lvy_max is not None:
        lvy = float(np.clip(lvy, float(clip_lvy_min), float(clip_lvy_max)))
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
    ap.add_argument("--archive_dir", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_logv_clip_mode", choices=["fixed", "model", "none"], default="fixed")
    ap.add_argument("--out_logv_min", type=float, default=-5.0)
    ap.add_argument("--out_logv_max", type=float, default=2.0)
    args = ap.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Use queue/archive subdirectories to avoid scanning an ever-growing directory.
    # - queue_dir: where new *.bin requests are written by the client
    # - archive_dir: where processed *.bin/.txt are moved after successful inference
    queue_dir = tmp_dir
    archive_dir = Path(args.archive_dir) if str(args.archive_dir).strip() else (tmp_dir.parent / "archive")
    archive_dir.mkdir(parents=True, exist_ok=True)

    stats = np.load(args.geom_stats)
    mean = stats["mean"].astype(np.float32)
    std = stats["std"].astype(np.float32)
    G = int(mean.shape[0])

    mdls = []
    model_logv_min = None
    model_logv_max = None
    for i in range(5):
        ckpt_path = Path(args.fold_root) / ("fold{}".format(i)) / "best_macro_sa.pt"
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
        if model_logv_min is None:
            model_logv_min = float(logv_min)
        if model_logv_max is None:
            model_logv_max = float(logv_max)
        mdl = MacroTransformerSA(geom_dim=G, d_model=d_model, n_heads=heads, n_layers=layers,
                                 a_max=a_max, drop_token_p=0.0, use_posenc=True,
                                 logv_min=logv_min, logv_max=logv_max).to(device)
        mdl.load_state_dict(ckpt["model"], strict=False)
        mdl.eval()
        mdls.append(mdl)

    with open(args.calibrator_json, "r", encoding="utf-8") as f:
        cal = json.load(f)

    clip_lvx_min = None
    clip_lvx_max = None
    clip_lvy_min = None
    clip_lvy_max = None
    if args.out_logv_clip_mode == "fixed":
        mn = float(args.out_logv_min)
        mx = float(args.out_logv_max)
        if mn > mx:
            mn, mx = mx, mn
        clip_lvx_min, clip_lvx_max = mn, mx
        clip_lvy_min, clip_lvy_max = mn, mx
    elif args.out_logv_clip_mode == "model":
        ax, bx = float(cal["x"]["alpha"]), float(cal["x"]["beta"])
        ay, by = float(cal["y"]["alpha"]), float(cal["y"]["beta"])
        x1 = ax * float(model_logv_min) + bx
        x2 = ax * float(model_logv_max) + bx
        y1 = ay * float(model_logv_min) + by
        y2 = ay * float(model_logv_max) + by
        clip_lvx_min, clip_lvx_max = (min(x1, x2), max(x1, x2))
        clip_lvy_min, clip_lvy_max = (min(y1, y2), max(y1, y2))
    elif args.out_logv_clip_mode == "none":
        pass

    while True:
        try:
            # Only scan the queue directory for new *.bin requests.
            for p in queue_dir.glob("*.bin"):
                out_txt = p.with_suffix(".txt")
                try:
                    t_bin = p.stat().st_mtime
                except FileNotFoundError:
                    # Another process might have removed/moved it after glob() enumerated.
                    continue
                t_out = out_txt.stat().st_mtime if out_txt.exists() else 0.0

                # If we already have a fresh txt newer than bin, just archive the bin.
                if t_out >= t_bin and out_txt.exists():
                    dst_bin = archive_dir / p.name
                    try:
                        os.replace(p, dst_bin)
                    except FileNotFoundError:
                        # Already moved/removed by another process; ignore.
                        pass
                    except Exception:
                        traceback.print_exc()
                    continue

                # Need to run inference for this bin.
                try:
                    if not p.exists():
                        continue
                    patches, geoms_raw = read_input_bin(p)
                    vx, vy, q = run_inference(
                        patches, geoms_raw, mdls, device, G, mean, std, cal,
                        clip_lvx_min=clip_lvx_min, clip_lvx_max=clip_lvx_max,
                        clip_lvy_min=clip_lvy_min, clip_lvy_max=clip_lvy_max,
                    )
                    tmp_path = out_txt.with_suffix(".txt.tmp")
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        K = patches.shape[0]
                        f.write("{}\n".format(K))
                        line = "{:.8g} {:.8g} {:.8g}\n".format(vx, vy, q)
                        for _ in range(K):
                            f.write(line)
                    dst_txt = archive_dir / out_txt.name
                    try:
                        if not dst_txt.exists():
                            shutil.copy2(tmp_path, dst_txt)
                    except Exception:
                        traceback.print_exc()
                    # Atomically publish txt at the expected location so C++ can see it.
                    os.replace(tmp_path, out_txt)

                    # Move the processed bin to archive to keep queue size small.
                    dst_bin = archive_dir / p.name
                    try:
                        os.replace(p, dst_bin)
                    except FileNotFoundError:
                        # Already moved/removed by another process; ignore.
                        pass
                    except Exception:
                        traceback.print_exc()
                except FileNotFoundError:
                    continue
                except Exception:
                    print(f"[VISNN] Failed to process {p}", flush=True)
                    traceback.print_exc()
                    bad_dst = archive_dir / (p.name + ".bad")
                    try:
                        os.replace(p, bad_dst)
                    except FileNotFoundError:
                        # Input already disappeared.
                        pass
                    except Exception:
                        traceback.print_exc()
                    continue
        except Exception:
            traceback.print_exc()
        if (tmp_dir / "shutdown").exists():
            break
        time.sleep(0.01)

if __name__ == "__main__":
    main()

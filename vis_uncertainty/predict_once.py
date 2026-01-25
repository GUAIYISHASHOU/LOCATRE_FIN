# -*- coding: utf-8 -*-
import argparse
import json
import os
import struct
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Minimal model definition fragments reconstructed from vis.txt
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


def load_fold_models(fold_root: Path, geom_dim: int, device: str):
    mdls = []
    args_first = None
    for i in range(5):
        ckpt = torch.load(str(fold_root / f"fold{i}" / "best_macro_sa.pt"), map_location=device)
        a = ckpt.get("args", {})
        d_model = a.get("d_model", 128)
        heads = a.get("heads", a.get("n_heads", 4))
        layers = a.get("layers", a.get("n_layers", 1))
        a_max = a.get("a_max", 3.0)
        logv_min = a.get("logv_min", -10.0)
        logv_max = a.get("logv_max", 6.0)
        mdl = MacroTransformerSA(geom_dim=geom_dim, d_model=d_model, n_heads=heads, n_layers=layers,
                                 a_max=a_max, drop_token_p=0.0, use_posenc=True,
                                 logv_min=logv_min, logv_max=logv_max).to(device)
        mdl.load_state_dict(ckpt["model"], strict=False)
        mdl.eval()
        mdls.append(mdl)
        if args_first is None:
            args_first = dict(d_model=d_model, heads=heads, layers=layers, a_max=a_max,
                              logv_min=logv_min, logv_max=logv_max)
    return mdls, args_first


def read_input_bin(path: Path):
    with open(path, "rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise RuntimeError("input_bin header size mismatch")
        K, C, H, W = struct.unpack("<4i", header)
        buf = f.read()
    base = K * C * H * W
    if len(buf) < base:
        raise RuntimeError("input_bin size too small")
    patch_buf = memoryview(buf)[:base]
    patches = np.frombuffer(patch_buf, dtype=np.uint8).reshape(K, C, H, W).astype(np.float32) / 255.0
    extra = len(buf) - base
    geoms_raw = None
    if extra > 0:
        if extra % (4 * K) != 0:
            raise RuntimeError("input_bin geom size mismatch")
        G_raw = extra // (4 * K)
        geom_buf = memoryview(buf)[base:]
        geoms_raw = np.frombuffer(geom_buf, dtype=np.float32).reshape(K, G_raw)
    return patches, geoms_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_bin", required=True)
    ap.add_argument("--fold_root", required=True)
    ap.add_argument("--calibrator_json", required=True)
    ap.add_argument("--geom_stats", required=True)
    ap.add_argument("--output_txt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--logv_min", type=float, default=-5.0)
    ap.add_argument("--logv_max", type=float, default=2.0)
    args = ap.parse_args()
    t0 = time.time()
    print(f"VISNN start input={args.input_bin} fold_root={args.fold_root} device={args.device}", flush=True)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    print(f"VISNN device={device}", flush=True)

    patches, geoms_raw = read_input_bin(Path(args.input_bin))  # (K,2,H,W) and optional (K,G_raw)
    K, C, H, W = patches.shape
    print(f"VISNN K={K} C={C} H={H} W={W}", flush=True)

    stats = np.load(args.geom_stats)
    mean = stats["mean"].astype(np.float32)
    std = stats["std"].astype(np.float32)
    G = int(mean.shape[0])
    print(f"VISNN geom_dim={G}", flush=True)

    # Build normalized geoms: default all zeros (no geometric features).
    geoms_norm = np.zeros((K, G), dtype=np.float32)
    if geoms_raw is not None:
        if geoms_raw.shape[1] == G:
            # Full 24-D raw geoms.
            geoms_norm = (geoms_raw.astype(np.float32) - mean) / std
        elif geoms_raw.shape[1] == 21:
            # Rich compact subset aligned with 24-D training geoms.
            raw = geoms_raw.astype(np.float32)
            idx_map = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23]
            for src, dst in enumerate(idx_map):
                geoms_norm[:, dst] = (raw[:, src] - mean[dst]) / std[dst]
        elif geoms_raw.shape[1] == 7:
            # Compact subset: [u1_norm, v1_norm, radius1_norm,
            #                 grad_mean1, corner_score1, mean_luminance1,
            #                 token_rank_norm]
            raw = geoms_raw.astype(np.float32)
            idx_map = [0, 1, 4, 10, 12, 18, 16]
            for src, dst in enumerate(idx_map):
                geoms_norm[:, dst] = (raw[:, src] - mean[dst]) / std[dst]
        else:
            print(f"VISNN warning: unsupported geoms_raw dim={geoms_raw.shape[1]}, using zeros", flush=True)

    mdls, margs = load_fold_models(Path(args.fold_root), geom_dim=G, device=device)
    print(f"VISNN models_loaded={len(mdls)}", flush=True)

    with open(args.calibrator_json, "r", encoding="utf-8") as f:
        cal = json.load(f)
    ax, bx = float(cal["x"]["alpha"]), float(cal["x"]["beta"])
    ay, by = float(cal["y"]["alpha"]), float(cal["y"]["beta"])
    print("VISNN calibrator_loaded", flush=True)

    patches_t = torch.from_numpy(patches[None, ...]).to(device)  # (1,K,2,H,W)
    geoms_t = torch.from_numpy(geoms_norm[None, ...]).to(device)  # (1,K,G)
    num_tok = torch.tensor([K], dtype=torch.long, device=device)

    pred_logvars = []
    q_probs = []
    with torch.no_grad():
        for mdl in mdls:
            lv, ql = mdl(patches_t, geoms_t, num_tok)
            pred_logvars.append(lv.detach().cpu().numpy())  # (1,2)
            q_probs.append(torch.sigmoid(ql).detach().cpu().numpy())  # (1,1)

    pred_logvars = np.mean(np.stack(pred_logvars, axis=0), axis=0)  # (1,2)
    q_probs = np.mean(np.stack(q_probs, axis=0), axis=0)  # (1,1)

    lvx = float(ax * pred_logvars[0, 0] + bx)
    lvy = float(ay * pred_logvars[0, 1] + by)
    lvx = float(np.clip(lvx, args.logv_min, args.logv_max))
    lvy = float(np.clip(lvy, args.logv_min, args.logv_max))

    vx = float(np.exp(lvx))
    vy = float(np.exp(lvy))
    q = float(q_probs[0, 0])

    with open(args.output_txt, "w", encoding="utf-8") as f:
        f.write(f"{K}\n")
        line = f"{vx:.8g} {vy:.8g} {q:.8g}\n"
        for _ in range(K):
            f.write(line)
    print(f"VISNN wrote {args.output_txt} K={K} elapsed={time.time()-t0:.3f}s", flush=True)

if __name__ == "__main__":
    main()

import os
from pathlib import Path
import numpy as np
import math
try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

if nn is None:
    # Create a dummy nn module to prevent class definition errors
    class MockNN:
        class Module:
            def __init__(self): pass
            def __call__(self, *args, **kwargs): pass
        class Conv1d(Module):
            def __init__(self, *args, **kwargs): super().__init__()
        class Sequential(Module):
            def __init__(self, *args, **kwargs): super().__init__()
        class GELU(Module): pass
        class Dropout(Module):
            def __init__(self, p=0.5): super().__init__()
        class TransformerEncoderLayer(Module):
            def __init__(self, *args, **kwargs): super().__init__()
        class TransformerEncoder(Module):
            def __init__(self, *args, **kwargs): super().__init__()
        @staticmethod
        def init_zeros_(tensor): pass
    nn = MockNN()


_MODEL_CACHE = {}
_SCALER_CACHE = {}
_FOLD_LIST_CACHE = {}
if 'torch' in globals() and torch is not None:
    try:
        bench = str(os.getenv('OKVIS_CUDNN_BENCH', '0')).lower() in ('1', 'true', 'yes')
        torch.backends.cudnn.benchmark = bench
    except Exception:
        pass
    try:
        prec = os.getenv('OKVIS_TORCH_F32_MATMUL', '')
        if prec:
            torch.set_float32_matmul_precision(prec)
    except Exception:
        pass


def _sliding_windows_leftpad(x: np.ndarray, w: int) -> np.ndarray:
    pad = np.repeat(x[:1], w - 1, axis=0)
    xp = np.concatenate([pad, x], axis=0)
    from numpy.lib.stride_tricks import sliding_window_view as swv
    return swv(xp, w)  # (T, w)


def _sliding_windows_leftpad_axes(x: np.ndarray, w: int) -> np.ndarray:
    pad = np.repeat(x[:1], w - 1, axis=0)
    xp = np.concatenate([pad, x], axis=0)
    from numpy.lib.stride_tricks import sliding_window_view as swv
    V = swv(xp, (w, x.shape[1]))
    return V.reshape(x.shape[0], w, x.shape[1])  # (T, w, 3)


def _compute_dual_feats(A: np.ndarray, W: np.ndarray,
                        win: int = 128, dt: float = 0.005,
                        fc: float = 0.3, nfft: int = 128,
                        dyn_axes: bool = True):
    T = A.shape[0]
    va = A.astype(np.float64)
    vw = W.astype(np.float64)

    anrm = np.sqrt(np.sum(va * va, axis=1))
    wnrm = np.sqrt(np.sum(vw * vw, axis=1))

    dva = np.diff(va, axis=0) / max(dt, 1e-9)
    dvw = np.diff(vw, axis=0) / max(dt, 1e-9)
    jn_a = np.concatenate([np.zeros((1,), dtype=np.float64), np.sqrt(np.sum(dva * dva, axis=1))], axis=0)
    jn_w = np.concatenate([np.zeros((1,), dtype=np.float64), np.sqrt(np.sum(dvw * dvw, axis=1))], axis=0)

    Wa = _sliding_windows_leftpad(anrm, win)
    Ww = _sliding_windows_leftpad(wnrm, win)
    std_a = np.std(Wa, axis=-1)
    std_w = np.std(Ww, axis=-1)
    med_a = np.median(Wa, axis=-1, keepdims=True)
    mad_a = np.median(np.abs(Wa - med_a), axis=-1)

    Xa = Wa - Wa.mean(axis=-1, keepdims=True)
    Xw = Ww - Ww.mean(axis=-1, keepdims=True)
    Fa = np.fft.rfft(Xa, n=nfft, axis=-1)
    Fw = np.fft.rfft(Xw, n=nfft, axis=-1)
    Pa = (Fa.real ** 2 + Fa.imag ** 2)
    Pw = (Fw.real ** 2 + Fw.imag ** 2)
    suma = Pa.sum(axis=-1, keepdims=True) + 1e-12
    sumw = Pw.sum(axis=-1, keepdims=True) + 1e-12
    kcut = max(1, int(np.floor(fc * (nfft // 2))))
    hf_a = (Pa[:, kcut:].sum(axis=-1) / (Pa.sum(axis=-1) + 1e-12))
    hf_w = (Pw[:, kcut:].sum(axis=-1) / (Pw.sum(axis=-1) + 1e-12))
    p_a = Pa / suma
    spec_entropy_a = -(p_a * (np.log(p_a + 1e-12))).sum(axis=-1) / np.log(Pa.shape[-1])
    P1a = Pa.copy()
    P1a[..., :1] = 0.0
    idx_a = np.argmax(P1a, axis=-1)
    f_peak_a = idx_a / float(nfft // 2 if (nfft // 2) > 0 else 1)
    sgn_a = np.sign(Xa)
    zcr_a = (np.diff(sgn_a, axis=-1) != 0).sum(axis=-1) / float(win - 1)

    feats_base = np.stack([
        anrm, wnrm, jn_a, jn_w,
        std_a, std_w, mad_a,
        hf_a, hf_w, spec_entropy_a, f_peak_a, zcr_a
    ], axis=-1).astype(np.float32)

    if dyn_axes:
        Vwa = _sliding_windows_leftpad_axes(va, win)
        std_axes_a = np.std(Vwa, axis=1)
        Xwa = Vwa - Vwa.mean(axis=1, keepdims=True)
        FA = np.fft.rfft(Xwa, n=nfft, axis=1)
        PA = (FA.real ** 2 + FA.imag ** 2)
        suma_axes_a = PA.sum(axis=1) + 1e-12
        hf_axes_a = (PA[:, kcut:, :].sum(axis=1) / suma_axes_a)
        j_axes_a = np.concatenate([np.zeros((1, va.shape[1]), dtype=np.float64), np.abs(dva)], axis=0)

        Vww = _sliding_windows_leftpad_axes(vw, win)
        std_axes_w = np.std(Vww, axis=1)
        Xww = Vww - Vww.mean(axis=1, keepdims=True)
        FW = np.fft.rfft(Xww, n=nfft, axis=1)
        PW = (FW.real ** 2 + FW.imag ** 2)
        sumw_axes_w = PW.sum(axis=1) + 1e-12
        hf_axes_w = (PW[:, kcut:, :].sum(axis=1) / sumw_axes_w)
        j_axes_w = np.concatenate([np.zeros((1, vw.shape[1]), dtype=np.float64), np.abs(dvw)], axis=0)

        feats_axes = np.concatenate([
            j_axes_a, j_axes_w,
            std_axes_a, std_axes_w,
            hf_axes_a, hf_axes_w
        ], axis=-1).astype(np.float32)
    else:
        feats_axes = np.zeros((T, 18), dtype=np.float32)

    return feats_base, feats_axes


def _load_nominal_sigmas(fold_root: Path):
    sg = float(os.getenv('OKVIS_IMU_SIGMA_G_C', '1.7e-4'))
    sa = float(os.getenv('OKVIS_IMU_SIGMA_A_C', '2.0e-3'))
    return np.array([sg, sg, sg], dtype=float), np.array([sa, sa, sa], dtype=float)


class _BoundedLogVar(nn.Module):
    def __init__(self, logv_min=-10.0, logv_max=4.0, kind: str = 'none'):
        super().__init__()
        self.kind = kind
        self.logv_min = float(logv_min)
        self.logv_max = float(logv_max)
        self.mid = 0.5 * (logv_min + logv_max)
        self.rad = 0.5 * (logv_max - logv_min)
    def forward(self, raw):
        if self.kind == 'tanh':
            return self.mid + self.rad * torch.tanh(raw)
        if self.kind == 'clamp':
            return torch.clamp(raw, self.logv_min, self.logv_max)
        if self.kind == 'none':
            return raw
        return raw


class _CausalConv1d(nn.Conv1d):
    def __init__(self, in_ch, out_ch, k, dilation=1):
        super().__init__(in_ch, out_ch, k, padding=(k - 1) * dilation, dilation=dilation)
        self.left = (k - 1) * dilation
    def forward(self, x):
        y = super().forward(x)
        return y[..., :-self.left] if self.left > 0 else y


class _TCNBlock(nn.Module):
    def __init__(self, ch, k=5, d=1, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            _CausalConv1d(ch, ch, k, d), nn.GELU(), nn.Dropout(p),
            _CausalConv1d(ch, ch, k, 1), nn.GELU(), nn.Dropout(p)
        )
        self.proj = nn.Conv1d(ch, ch, 1)
    def forward(self, x):
        return self.proj(x) + self.net(x)


class _IMUSA3(nn.Module):
    def __init__(self, d_in, d_model=128, n_tcn=4, k=5, n_tf=0, n_heads=4, logv_min=-10.0, logv_max=4.0, bound_kind='tanh'):
        super().__init__()
        self.enc = nn.Conv1d(d_in, d_model, 1)
        self.tcn = nn.Sequential(*[_TCNBlock(d_model, k, d=2 ** i) for i in range(n_tcn)])
        self.tf = None
        if int(n_tf) > 0:
            enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, batch_first=True, activation='gelu')
            self.tf = nn.TransformerEncoder(enc, num_layers=int(n_tf))
        self.head_s = nn.Conv1d(d_model, 1, 1)
        self.head_a = nn.Conv1d(d_model, 3, 1)
        self.q_head = nn.Conv1d(d_model, 1, 1)
        self.bound = _BoundedLogVar(logv_min, logv_max, kind=bound_kind)
        with torch.no_grad():
            nn.init.zeros_(self.head_s.weight); nn.init.zeros_(self.head_s.bias)
            nn.init.zeros_(self.head_a.weight); nn.init.zeros_(self.head_a.bias)
            nn.init.zeros_(self.q_head.weight); nn.init.zeros_(self.q_head.bias)
    def forward(self, X):  # X: (B,T,D)
        h = self.enc(X.transpose(1, 2))
        h = self.tcn(h)
        if self.tf is not None:
            h = self.tf(h.transpose(1, 2)).transpose(1, 2)
        s = self.head_s(h).transpose(1, 2)           # (B,T,1)
        a = self.head_a(h).transpose(1, 2)           # (B,T,3)
        a = a - a.mean(dim=-1, keepdim=True)
        logv = self.bound(s + a)                     # (B,T,3)
        return logv


def _find_route_folds(fold_root: Path, route: str, model_root: Path = None):
    route = route.lower()
    scene = os.getenv('OKVIS_IMU_SCENE', '').strip().lower()
    try:
        fr = fold_root.resolve()
    except Exception:
        fr = fold_root
    mr = None
    mr_str = ''
    if model_root is not None:
        try:
            mr = model_root.resolve()
        except Exception:
            mr = model_root
        mr_str = str(mr)
    key = (str(fr), route, scene, mr_str)
    if key in _FOLD_LIST_CACHE:
        return _FOLD_LIST_CACHE[key]
    if mr is not None:
        direct = []
        try:
            direct = list(mr.glob('fold*/best.pt'))
        except Exception:
            direct = []
        if direct:
            direct.sort(key=lambda p: str(p))
            _FOLD_LIST_CACHE[key] = direct
            return direct
    roots = [fr]
    parent = fr.parent
    if parent != fr:
        roots.append(parent)
    # If an explicit model root is provided, also search there and its parent
    if model_root is not None:
        if mr not in roots:
            roots.append(mr)
        parent_mr = mr.parent
        if parent_mr != mr and parent_mr not in roots:
            roots.append(parent_mr)
    found = []
    for r in roots:
        patterns = [
            f"runs/*{route}*dual*/fold*/best.pt",
            f"runs/*{route}*/fold*/best.pt",
            f"**/{route}*/fold*/best.pt",
            f"**/fold*/{route}*/best.pt",
            f"**/{route}*/best.pt",
            f"**/{route}_oof*/*/oof/fold*/best.pt",
        ]
        for pat in patterns:
            try:
                found += list(r.glob(pat))
            except Exception:
                continue
        if scene:
            scene_patterns = [
                f"**/{scene}*/oof/*/fold*/best.pt",
                f"**/{scene}*/fold*/best.pt",
            ]
            for pat in scene_patterns:
                try:
                    found += list(r.glob(pat))
                except Exception:
                    continue
    uniq = []
    seen = set()
    for p in found:
        sp = str(p)
        if sp not in seen:
            seen.add(sp); uniq.append(p)
    if scene:
        uniq.sort(key=lambda p: (scene not in str(p).lower(), route not in str(p).lower()))
    _FOLD_LIST_CACHE[key] = uniq
    return uniq


def _load_scaler_for_fold(ckpt_path: Path):
    key = str(ckpt_path)
    if key in _SCALER_CACHE:
        return _SCALER_CACHE[key]
    cand = [ckpt_path.parent / 'scaler.npz', ckpt_path.parent.parent / 'scaler.npz']
    for p in cand:
        if p.exists():
            try:
                s = np.load(p)
                mu = np.asarray(s['mean']).astype(np.float32)
                std = np.asarray(s['std']).astype(np.float32)
                if mu.ndim == 0 or std.ndim == 0:
                    continue
                _SCALER_CACHE[key] = (mu, std)
                return mu, std
            except Exception:
                continue
    return None, None


def _safe_to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _infer_route(X_route: np.ndarray, route: str, device: str, fold_root: Path, model_root: Path = None):
    if torch is None:
        print(f"IMU_PLUGIN warn: torch not available; route={route}, falling back to nominal sigmas.", flush=True)
        return None  # no torch -> let caller fallback
    K, D = X_route.shape
    folds = _find_route_folds(fold_root, route, model_root=model_root)
    if not folds:
        print(f"IMU_PLUGIN warn: no model folds found for route={route}, fold_root={fold_root}, model_root={model_root}; "
              f"falling back to nominal sigmas.", flush=True)
        return None
    dev = torch.device(device if device and torch.cuda.is_available() and device.startswith('cuda') else 'cpu')
    # optional: limit how many folds to ensemble (speed/accuracy tradeoff)
    try:
        max_folds = int(os.getenv('OKVIS_IMU_MAX_FOLDS', '0'))
    except Exception:
        max_folds = 0
    if max_folds > 0:
        folds = folds[:max_folds]
    # optional: mixed precision on CUDA
    precision = str(os.getenv('OKVIS_NN_PRECISION', '')).lower()
    use_fp16 = (dev.type == 'cuda' and precision in ('fp16', 'half', '16'))
    dtype_key = 'fp16' if use_fp16 else 'fp32'
    preds = []
    for ckpt_path in folds:
        key = (str(ckpt_path), str(dev), dtype_key)
        model = None
        mu = None
        std = None
        d_in = D
        entry = _MODEL_CACHE.get(key)
        if entry is not None:
            model = entry.get('model', None)
            mu = entry.get('mu', None)
            std = entry.get('std', None)
            d_in = int(entry.get('d_in', D))
        if model is None:
            try:
                ck = torch.load(str(ckpt_path), map_location='cpu')
            except Exception:
                continue
            d_in = int(ck.get('d_in', D))
            args = ck.get('args', {})
            dm = int(args.get('d_model', 128))
            nt = int(args.get('n_tcn', 4))
            k = int(args.get('kernel', 5)) if 'kernel' in args else int(args.get('k', 5))
            ntf = int(args.get('n_tf', 0))
            nheads = int(args.get('n_heads', 4))
            lvmin = float(args.get('logv_min', -10.0))
            lvmax = float(args.get('logv_max', 4.0))
            try:
                bkind_env = str(os.getenv('OKVIS_IMU_BOUND_KIND', '')).strip().lower()
            except Exception:
                bkind_env = ''
            bkind = bkind_env if bkind_env else str(args.get('bound_kind', 'tanh'))
            model = _IMUSA3(d_in=d_in, d_model=dm, n_tcn=nt, k=k, n_tf=ntf, n_heads=nheads, logv_min=lvmin, logv_max=lvmax, bound_kind=bkind)
            try:
                msd = ck['model'] if 'model' in ck else ck
                model.load_state_dict(msd, strict=False)
            except Exception:
                continue
            try:
                print(
                    f"IMU_PLUGIN info: route={route} bound_kind={bkind} logv_min={lvmin} logv_max={lvmax} ckpt={ckpt_path}",
                    flush=True,
                )
            except Exception:
                pass
            model.eval().to(dev)
            if use_fp16:
                try:
                    model.half()
                except Exception:
                    pass
            mu, std = _load_scaler_for_fold(ckpt_path)
            if mu is None or std is None or mu.shape[0] != d_in or std.shape[0] != d_in:
                mu = np.zeros((d_in,), np.float32)
                std = np.ones((d_in,), np.float32)
            _MODEL_CACHE[key] = {'model': model, 'mu': mu, 'std': std, 'd_in': d_in}
        # Ensure we only feed as many channels as the model expects
        if d_in > D:
            try:
                print(f"IMU_PLUGIN warn: model d_in={d_in} > feature_dim={D} for route={route}, ckpt={ckpt_path}; skipping this fold.", flush=True)
            except Exception:
                pass
            continue
        feat = X_route.astype(np.float32)[..., :d_in]
        if mu is None or std is None or mu.shape[0] != d_in or std.shape[0] != d_in:
            mu = np.zeros((d_in,), np.float32)
            std = np.ones((d_in,), np.float32)
        Xn = (feat - mu) / (std + 1e-8)
        try:
            with torch.no_grad():
                if dev.type == 'cuda':
                    try:
                        Xt = torch.from_numpy(Xn[None, ...]).pin_memory().to(dev, non_blocking=True)
                    except Exception:
                        Xt = torch.from_numpy(Xn[None, ...]).to(dev)
                else:
                    Xt = torch.from_numpy(Xn[None, ...]).to(dev)
                if use_fp16:
                    try:
                        Xt = Xt.half()
                    except Exception:
                        pass
                logv = model(Xt)[0]
                preds.append(_safe_to_np(logv))
        except Exception as e:
            print(f"IMU_PLUGIN warn: inference failed for route={route}, ckpt={ckpt_path}: {e}; skipping this fold.",
                  flush=True)
            continue
    if not preds:
        print(f"IMU_PLUGIN warn: all model folds failed for route={route}; falling back to nominal sigmas.", flush=True)
        return None
    logv_mean = np.mean(np.stack(preds, axis=0), axis=0)  # (T,3)
    # Compute exp in float32 to avoid overflow/inf issues when upstream inference used fp16
    logv_mean = np.asarray(logv_mean, dtype=np.float32)
    e2 = np.exp(np.clip(logv_mean, -60.0, 60.0)).astype(np.float32)  # uncalibrated per-axis variance
    return e2


def predict(**kwargs):
    K = int(kwargs.get('K', 0))
    ax = np.asarray(kwargs.get('ax', np.zeros((K,), dtype=float)), dtype=float)
    ay = np.asarray(kwargs.get('ay', np.zeros((K,), dtype=float)), dtype=float)
    az = np.asarray(kwargs.get('az', np.zeros((K,), dtype=float)), dtype=float)
    gx = np.asarray(kwargs.get('gx', np.zeros((K,), dtype=float)), dtype=float)
    gy = np.asarray(kwargs.get('gy', np.zeros((K,), dtype=float)), dtype=float)
    gz = np.asarray(kwargs.get('gz', np.zeros((K,), dtype=float)), dtype=float)
    fold_root = Path(kwargs.get('fold_root', '.'))
    acc_model_root_raw = kwargs.get('acc_model_root', None)
    gyr_model_root_raw = kwargs.get('gyr_model_root', None)
    acc_model_root = Path(acc_model_root_raw) if isinstance(acc_model_root_raw, str) and acc_model_root_raw else None
    gyr_model_root = Path(gyr_model_root_raw) if isinstance(gyr_model_root_raw, str) and gyr_model_root_raw else None
    device = str(kwargs.get('device', 'cpu'))

    A = np.stack([ax, ay, az], axis=-1).astype(np.float32)
    W = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

    try:
        win = int(os.getenv('OKVIS_IMU_FEATS_WIN', '128'))
    except Exception:
        win = 128
    try:
        nfft = int(os.getenv('OKVIS_IMU_FEATS_NFFT', '128'))
    except Exception:
        nfft = 128
    try:
        fc = float(os.getenv('OKVIS_IMU_FEATS_FC', '0.3'))
    except Exception:
        fc = 0.3
    try:
        dtv = float(os.getenv('OKVIS_IMU_DT', '0.005'))
    except Exception:
        dtv = 0.005
    dyn_axes = os.getenv('OKVIS_IMU_FEATS_DYN_AXES', '1') not in ('0', 'false', 'False')

    feats_base, feats_axes = _compute_dual_feats(
        A, W, win=win, dt=dtv, fc=fc, nfft=nfft, dyn_axes=dyn_axes
    )
    # Compose 33-ch features by route definition (0..2 raw, 3..14 base 12, 15..32 axes 18)
    X_acc = np.concatenate([A, feats_base, feats_axes], axis=-1)
    X_gyr = np.concatenate([W, feats_base, feats_axes], axis=-1)
    e2_acc = _infer_route(X_acc, 'acc', device, fold_root, model_root=acc_model_root)
    e2_gyr = _infer_route(X_gyr, 'gyr', device, fold_root, model_root=gyr_model_root)

    if e2_acc is None or e2_gyr is None:
        try:
            print(f"IMU_PLUGIN info: using nominal IMU sigmas (e2_acc None? {e2_acc is None}, e2_gyr None? {e2_gyr is None})",
                  flush=True)
        except Exception:
            pass
        sgg_nom, saa_nom = _load_nominal_sigmas(fold_root)
        sgg = np.repeat(sgg_nom.reshape(1, 3), K, axis=0)
        saa = np.repeat(saa_nom.reshape(1, 3), K, axis=0)
        return {
            'mode': 'density',
            'sgg': sgg,
            'saa': saa,
            'X_acc_shape': X_acc.shape,
            'X_gyr_shape': X_gyr.shape,
        }
    return {
        'mode': 'variance',
        'e2_acc': np.asarray(e2_acc, dtype=float),
        'e2_gyr': np.asarray(e2_gyr, dtype=float),
        'X_acc_shape': X_acc.shape,
        'X_gyr_shape': X_gyr.shape,
    }

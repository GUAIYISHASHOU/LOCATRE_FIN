import argparse
import struct
from pathlib import Path
import json
import os
import sys
import importlib.util

_CALIB_PATH_CACHE = {}
_CALIB_JSON_CACHE = {}

import numpy as np


def read_input_bin(p: Path):
    with open(p, 'rb') as f:
        buf = f.read()
    off = 0
    def read(fmt, count=1):
        nonlocal off
        size = struct.calcsize(fmt)
        if count == 1:
            val = struct.unpack_from(fmt, buf, off)
            off += size
            return val[0]
        else:
            arr = struct.unpack_from(f"{count}{fmt}", buf, off)
            off += size * count
            return np.array(arr)
    K = read('i')
    t_ns = read('q', K)
    gx = read('d', K)
    gy = read('d', K)
    gz = read('d', K)
    ax = read('d', K)
    ay = read('d', K)
    az = read('d', K)
    return K, t_ns, gx, gy, gz, ax, ay, az


def load_nominal_from_calibrator(fold_root: Path):
    # Try several common filenames; fall back to env or defaults
    candidates = [
        'calibrator_oof_imu.json',
        'calibrator_oof.json',
        'imu_calibrator.json',
        'calibrator.json',
    ]
    for name in candidates:
        p = fold_root / name
        if p.exists():
            try:
                with open(p, 'r') as f:
                    J = json.load(f)
                def _vec3(x, default_val):
                    if isinstance(x, (list, tuple, np.ndarray)) and len(x) == 3:
                        return np.array(x, dtype=float)
                    if isinstance(x, (int, float)):
                        return np.array([x, x, x], dtype=float)
                    return np.array([default_val, default_val, default_val], dtype=float)
                sg = _vec3(J.get('sigma_g_c', None), float(os.getenv('OKVIS_IMU_SIGMA_G_C', '1.7e-4')))
                sa = _vec3(J.get('sigma_a_c', None), float(os.getenv('OKVIS_IMU_SIGMA_A_C', '2.0e-3')))
                return sg, sa
            except Exception:
                pass
    sg = float(os.getenv('OKVIS_IMU_SIGMA_G_C', '1.7e-4'))
    sa = float(os.getenv('OKVIS_IMU_SIGMA_A_C', '2.0e-3'))
    return np.array([sg, sg, sg], dtype=float), np.array([sa, sa, sa], dtype=float)


def _compute_dt_sec(t_ns: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ns, dtype=np.int64)
    if t.size == 0:
        return np.empty((0,), dtype=np.float64)
    if t.size == 1:
        md = float(os.getenv('OKVIS_IMU_RATE_HZ', '200'))
        md = 1.0 / (md if md > 0 else 200.0)
        return np.full((1,), md, dtype=np.float64)
    d = np.diff(t).astype(np.float64) * 1e-9
    md = np.median(d[d > 0]) if np.any(d > 0) else 1.0 / 200.0
    d = np.concatenate(([md], d))
    d = np.where(d <= 0, md, d)
    return d


def _try_import_plugin(fold_root: Path):
    cands = [
        fold_root / 'predict_once_impl.py',
        fold_root / 'infer.py',
        fold_root / 'runner.py',
    ]
    for p in cands:
        if p.exists():
            try:
                spec = importlib.util.spec_from_file_location('imu_uncert_plugin', str(p))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if hasattr(mod, 'predict'):
                        print(f"IMU_PLUGIN info: loaded plugin from {p}", flush=True)
                        return getattr(mod, 'predict')
            except Exception as e:
                print(f"IMU_PLUGIN warn: failed to import plugin from {p}: {e}", flush=True)
                pass
    # Fallback: try default plugin location under repo (imu_mh)
    fallback_cands = [
        Path(__file__).parent / 'imu_mh' / 'predict_once_impl.py',
        Path(__file__).parent / 'predict_once_impl.py',
    ]
    for p in fallback_cands:
        if p.exists():
            try:
                spec = importlib.util.spec_from_file_location('imu_uncert_plugin', str(p))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if hasattr(mod, 'predict'):
                        print(f"IMU_PLUGIN info: loaded fallback plugin from {p}", flush=True)
                        return getattr(mod, 'predict')
            except Exception as e:
                print(f"IMU_PLUGIN warn: failed to import fallback plugin from {p}: {e}", flush=True)
                pass
    print("IMU_PLUGIN warn: no plugin found; daemon will use nominal IMU sigmas.", flush=True)
    return None


def _find_calibrator_json(fold_root: Path, route: str, calib_root: Path = None):
    route = route.lower()
    scene = os.getenv('OKVIS_IMU_SCENE', '').strip().lower()

    try:
        fr = fold_root.resolve()
    except Exception:
        fr = fold_root

    try:
        cr = calib_root.resolve() if calib_root is not None else None
    except Exception:
        cr = calib_root
    key = (str(fr), str(cr) if cr is not None else "", route, scene)
    if key in _CALIB_PATH_CACHE:
        cached = _CALIB_PATH_CACHE[key]
        return Path(cached) if cached else None

    roots = []
    if cr is not None:
        roots.append(cr)
        parent_cr = cr.parent
        if parent_cr != cr:
            roots.append(parent_cr)
    roots.append(fr)

    for r in roots:
        cand = r / f"calibrator_{route}.json"
        if cand.exists():
            _CALIB_PATH_CACHE[key] = str(cand)
            return cand

    pref = []
    try:
        for r in roots:
            for p in r.glob('*.json'):
                n = p.name.lower()
                if 'calib' in n or 'calibrat' in n:
                    pref.append(p)
    except Exception:
        pref = []
    if not pref:
        _CALIB_PATH_CACHE[key] = ""
        return None
    if scene:
        pref_scene = [p for p in pref if scene in str(p).lower()]
        if pref_scene:
            pref = pref_scene
    if route in ('acc', 'gyr'):
        route_files = [p for p in pref if route in str(p).lower()]
        if route_files:
            pref = route_files
    out = pref[0] if pref else None
    _CALIB_PATH_CACHE[key] = str(out) if out is not None else ""
    return out


def _apply_calibrator_if_any(route: str, e2: np.ndarray, fold_root: Path, calib_root: Path = None) -> np.ndarray:
    route_l = route.lower()
    scene = os.getenv('OKVIS_IMU_SCENE', '').strip().lower()
    try:
        fr = fold_root.resolve()
    except Exception:
        fr = fold_root
    try:
        cr = calib_root.resolve() if calib_root is not None else None
    except Exception:
        cr = calib_root
    key = (str(fr), str(cr) if cr is not None else "", route_l, scene)
    if key in _CALIB_JSON_CACHE:
        J = _CALIB_JSON_CACHE[key]
        if J is None:
            return e2
    else:
        p = _find_calibrator_json(fold_root, route_l, calib_root=cr)
        if p is None:
            _CALIB_JSON_CACHE[key] = None
            return e2
        try:
            with open(p, 'r') as f:
                J = json.load(f)
            _CALIB_JSON_CACHE[key] = J
        except Exception:
            _CALIB_JSON_CACHE[key] = None
            return e2
    try:
        # Piecewise axes support: each axis may have {bins, betas}
        if 'axes' in J and isinstance(J['axes'], list) and len(J['axes']) >= 3:
            loge2 = np.log(np.clip(e2, 1e-12, None))
            out = np.array(e2, dtype=float)
            for j in range(3):
                ax = J['axes'][j] if isinstance(J['axes'][j], dict) else {}
                alpha = float(ax.get('alpha', 1.0))
                beta = float(ax.get('beta', 0.0))
                bins = ax.get('bins', None)
                betas = ax.get('betas', None)
                add = 0.0
                if isinstance(bins, list) and isinstance(betas, list) and len(bins) > 0 and len(betas) > 0:
                    # digitize over log-domain
                    bins_arr = np.array(bins, dtype=float).reshape(-1)
                    betas_arr = np.array(betas, dtype=float).reshape(-1)
                    idx = np.digitize(loge2[:, j], bins_arr, right=False)
                    # support betas len == bins len or bins len + 1
                    idx = np.clip(idx, 0, len(betas_arr) - 1)
                    add = betas_arr[idx]
                lj = alpha * loge2[:, j] + beta
                lj = lj + (add if np.ndim(add) else float(add))
                out[:, j] = np.exp(lj)
            return out
        # Fallback: global or route-wise alpha/beta
        a, b = _parse_alpha_beta(J, route)
        if a is None or b is None:
            return e2
        e2c = np.exp(a.reshape(1, 3) * np.log(np.clip(e2, 1e-12, None)) + b.reshape(1, 3))
        return e2c
    except Exception:
        return e2


def _parse_alpha_beta(J, route: str):
    route = route.lower()
    def _to_vec3(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            x = np.array(x, dtype=float).reshape(-1)
            if x.size == 1:
                return np.repeat(x[0], 3)
            if x.size >= 3:
                return x[:3]
        if isinstance(x, (int, float)):
            return np.array([x, x, x], dtype=float)
        return None
    ak = f'alpha_{route}'
    bk = f'beta_{route}'
    a = J.get(ak, None)
    b = J.get(bk, None)
    if a is not None and b is not None:
        av = _to_vec3(a)
        bv = _to_vec3(b)
        if av is not None and bv is not None:
            return av, bv
    if route in J and isinstance(J[route], dict):
        sub = J[route]
        a = sub.get('alpha', None)
        b = sub.get('beta', None)
        av = _to_vec3(a)
        bv = _to_vec3(b)
        if av is not None and bv is not None:
            return av, bv
    # Support simple per-axis form: {"axes":[{"alpha":..,"beta":..}, x3]}
    if 'axes' in J and isinstance(J['axes'], list) and len(J['axes']) >= 3:
        A = []; B = []
        for j in range(3):
            ax = J['axes'][j] if isinstance(J['axes'][j], dict) else {}
            A.append(float(ax.get('alpha', 1.0)))
            B.append(float(ax.get('beta', 0.0)))
        return np.array(A, dtype=float), np.array(B, dtype=float)
    a = J.get('alpha', None)
    b = J.get('beta', None)
    av = _to_vec3(a)
    bv = _to_vec3(b)
    if av is not None and bv is not None:
        return av, bv
    return None, None


def _sanitize(mat: np.ndarray, fill: np.ndarray) -> np.ndarray:
    m = np.array(mat, dtype=float)
    bad = ~np.isfinite(m)
    if bad.any():
        fill_v = np.array(fill, dtype=float).reshape(-1)
        rr, cc = np.where(bad)
        if fill_v.size == 0:
            m[rr, cc] = 0.0
        elif fill_v.size == 1:
            m[rr, cc] = float(fill_v[0])
        else:
            m[rr, cc] = fill_v[np.clip(cc, 0, fill_v.size - 1)]
    return m


def _write_output(out_path: Path, sgg: np.ndarray, saa: np.ndarray):
    K = int(sgg.shape[0])
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, 'w') as f:
        f.write(f"{K}\n")
        for i in range(K):
            gx, gy, gz = sgg[i]
            ax, ay, az = saa[i]
            f.write(f"{gx:.8f} {gy:.8f} {gz:.8f} {ax:.8f} {ay:.8f} {az:.8f}\n")
    os.replace(tmp_path, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_bin', type=str, required=True)
    parser.add_argument('--fold_root', type=str, required=True)
    parser.add_argument('--output_txt', type=str, required=True)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--imu_output_type', type=str, default='density')
    args = parser.parse_args()

    in_path = Path(args.input_bin)
    fold_root = Path(args.fold_root)
    out_path = Path(args.output_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        K, tns, gx, gy, gz, ax, ay, az = read_input_bin(in_path)
    except Exception as e:
        print(f'failed to read input bin: {e}', file=sys.stderr)
        sys.exit(2)

    dt = _compute_dt_sec(tns)
    sgg_nom, saa_nom = load_nominal_from_calibrator(fold_root)
    sgg = np.repeat(sgg_nom.reshape(1, 3), K, axis=0)
    saa = np.repeat(saa_nom.reshape(1, 3), K, axis=0)

    predict = _try_import_plugin(fold_root)
    if predict is not None:
        try:
            res = predict(
                K=K,
                t_ns=np.array(tns, dtype=np.int64),
                gx=np.array(gx, dtype=float),
                gy=np.array(gy, dtype=float),
                gz=np.array(gz, dtype=float),
                ax=np.array(ax, dtype=float),
                ay=np.array(ay, dtype=float),
                az=np.array(az, dtype=float),
                device=args.device,
                fold_root=str(fold_root),
            )
        except Exception:
            res = None
        if isinstance(res, dict):
            mode = str(res.get('mode', 'density')).lower()
            if 'sgg' in res and 'saa' in res:
                sgg = np.array(res['sgg'], dtype=float)
                saa = np.array(res['saa'], dtype=float)
                if mode == 'variance' or mode == 'var' or mode == 'e2':
                    dtv = dt.reshape(-1, 1)
                    sgg = np.sqrt(np.clip(sgg, 0.0, None) * np.clip(dtv, 1e-9, None))
                    saa = np.sqrt(np.clip(saa, 0.0, None) * np.clip(dtv, 1e-9, None))
            elif 'e2_gyr' in res and 'e2_acc' in res:
                eg = np.array(res['e2_gyr'], dtype=float)
                ea = np.array(res['e2_acc'], dtype=float)
                eg = _apply_calibrator_if_any('gyr', eg, fold_root)
                ea = _apply_calibrator_if_any('acc', ea, fold_root)
                dtv = dt.reshape(-1, 1)
                sgg = np.sqrt(np.clip(eg, 0.0, None) * np.clip(dtv, 1e-9, None))
                saa = np.sqrt(np.clip(ea, 0.0, None) * np.clip(dtv, 1e-9, None))

    sgg = _sanitize(sgg, sgg_nom)
    saa = _sanitize(saa, saa_nom)

    try:
        scale_g = float(os.getenv('IMUNN_SIGMA_SCALE_GYR', '1.0'))
    except Exception:
        scale_g = 1.0
    try:
        scale_a = float(os.getenv('IMUNN_SIGMA_SCALE_ACC', '1.0'))
    except Exception:
        scale_a = 1.0
    if np.isfinite(scale_g) and scale_g > 0:
        sgg = sgg * scale_g
    if np.isfinite(scale_a) and scale_a > 0:
        saa = saa * scale_a
    if sgg.shape != (K, 3) or saa.shape != (K, 3):
        sgg = np.repeat(sgg_nom.reshape(1, 3), K, axis=0)
        saa = np.repeat(saa_nom.reshape(1, 3), K, axis=0)

    _write_output(out_path, sgg, saa)
    sys.exit(0)


if __name__ == '__main__':
    main()

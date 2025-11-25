#!/usr/bin/env python3
import argparse
import time
from pathlib import Path
import sys
import traceback

# Reuse existing single-shot inference logic
# We import predict_once.py and call its internal helpers to avoid spawning a new process each time.
# This keeps model weights loaded only once inside this daemon.
try:
    import importlib.util
    import numpy as np
except Exception as e:
    print(f"IMU_DAEMON import error: {e}", flush=True)
    sys.exit(2)


def _import_predict_once(predict_once_path: Path):
    spec = importlib.util.spec_from_file_location("imu_predict_once", str(predict_once_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import predict_once from {predict_once_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp_dir", type=str, required=False,
                    default=str((Path(__file__).parent / "tmp").resolve()))
    ap.add_argument("--fold_root", type=str, required=False,
                    default=str((Path(__file__).parent / "imu_mh").resolve()))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--sleep_ms", type=int, default=50)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    tmp_dir = Path(args.tmp_dir)
    fold_root = Path(args.fold_root)
    device = args.device
    sleep_s = max(1, int(args.sleep_ms)) / 1000.0

    predict_once_py = (Path(__file__).parent / "predict_once.py").resolve()
    po = _import_predict_once(predict_once_py)

    # Try to import plugin once so that model weights are kept in memory
    predict_fn = po._try_import_plugin(fold_root)
    if predict_fn is None:
        print("IMU_DAEMON warn: plugin not found; will fall back to nominal sigmas.", flush=True)

    # Cache nominal sigmas once
    sgg_nom, saa_nom = po.load_nominal_from_calibrator(fold_root)

    print(f"IMU_DAEMON start tmp_dir={tmp_dir} fold_root={fold_root} device={device}", flush=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Track files we've processed to avoid repeats
    processed = set()

    while True:
        try:
            for bin_path in tmp_dir.glob("*.bin"):
                if bin_path in processed:
                    continue
                txt_path = bin_path.with_suffix('.txt')

                # If txt already exists and seems complete (first line equals K), skip
                try:
                    if txt_path.exists():
                        with open(bin_path, 'rb') as f:
                            import struct
                            header = f.read(4)
                            if len(header) < 4:
                                continue
                            K = struct.unpack('<i', header)[0]
                        with open(txt_path, 'r') as f:
                            first = f.readline().strip()
                            if first.isdigit() and int(first) == int(K):
                                processed.add(bin_path)
                                continue
                except Exception:
                    # Fall through to attempt processing
                    pass

                # Try single-shot inference using in-memory module / plugin
                t0 = time.time()
                try:
                    K, tns, gx, gy, gz, ax, ay, az = po.read_input_bin(bin_path)
                    dt = po._compute_dt_sec(tns)
                    import numpy as np
                    sgg = np.repeat(sgg_nom.reshape(1, 3), K, axis=0)
                    saa = np.repeat(saa_nom.reshape(1, 3), K, axis=0)

                    if predict_fn is not None:
                        try:
                            res = predict_fn(
                                K=K,
                                t_ns=np.array(tns, dtype=np.int64),
                                gx=np.array(gx, dtype=float),
                                gy=np.array(gy, dtype=float),
                                gz=np.array(gz, dtype=float),
                                ax=np.array(ax, dtype=float),
                                ay=np.array(ay, dtype=float),
                                az=np.array(az, dtype=float),
                                device=device,
                                fold_root=str(fold_root),
                            )
                        except Exception:
                            res = None
                        if isinstance(res, dict):
                            mode = str(res.get('mode', 'density')).lower()
                            if 'sgg' in res and 'saa' in res:
                                sgg = np.array(res['sgg'], dtype=float)
                                saa = np.array(res['saa'], dtype=float)
                                if mode in ('variance', 'var', 'e2'):
                                    dtv = dt.reshape(-1, 1)
                                    sgg = np.sqrt(np.clip(sgg, 0.0, None) * np.clip(dtv, 1e-9, None))
                                    saa = np.sqrt(np.clip(saa, 0.0, None) * np.clip(dtv, 1e-9, None))
                            elif 'e2_gyr' in res and 'e2_acc' in res:
                                eg = np.array(res['e2_gyr'], dtype=float)
                                ea = np.array(res['e2_acc'], dtype=float)
                                eg = po._apply_calibrator_if_any('gyr', eg, fold_root)
                                ea = po._apply_calibrator_if_any('acc', ea, fold_root)
                                dtv = dt.reshape(-1, 1)
                                sgg = np.sqrt(np.clip(eg, 0.0, None) * np.clip(dtv, 1e-9, None))
                                saa = np.sqrt(np.clip(ea, 0.0, None) * np.clip(dtv, 1e-9, None))

                    sgg = po._sanitize(sgg, sgg_nom)
                    saa = po._sanitize(saa, saa_nom)
                    if sgg.shape != (K, 3) or saa.shape != (K, 3):
                        sgg = np.repeat(sgg_nom.reshape(1, 3), K, axis=0)
                        saa = np.repeat(saa_nom.reshape(1, 3), K, axis=0)

                    po._write_output(txt_path, sgg, saa)
                    processed.add(bin_path)
                    t1 = time.time()
                    if args.verbose:
                        print(f"IMU_DAEMON wrote {txt_path.name} K={K} elapsed={t1-t0:.3f}s", flush=True)
                except Exception as e:
                    # If failed, do not mark as processed; try again next loop
                    if args.verbose:
                        print(f"IMU_DAEMON error processing {bin_path.name}: {e}", flush=True)
                        traceback.print_exc()

            time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("IMU_DAEMON stopped by user.", flush=True)
            break
        except Exception as e:
            # Do not crash the daemon; report and continue
            print(f"IMU_DAEMON loop error: {e}", flush=True)
            time.sleep(sleep_s)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import time
from pathlib import Path
import os
import sys
import traceback
import shutil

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
    ap.add_argument("--acc_model_root", type=str, required=False, default="",
                    help="Optional root directory for accelerometer IMU NN models")
    ap.add_argument("--gyr_model_root", type=str, required=False, default="",
                    help="Optional root directory for gyroscope IMU NN models")
    ap.add_argument("--archive_dir", type=str, required=False, default="",
                    help="Optional directory to archive processed IMU .bin/.txt files")
    ap.add_argument("--max_folds", type=int, required=False, default=1,
                    help="If >0, limit how many folds are ensembled per route (speed/accuracy tradeoff)")
    ap.add_argument("--nn_precision", type=str, required=False, default="",
                    help="Optional: set OKVIS_NN_PRECISION (e.g. fp16) for CUDA inference")
    ap.add_argument("--dyn_axes", type=int, required=False, default=-1,
                    help="If 0/1, override OKVIS_IMU_FEATS_DYN_AXES (0 disables axis FFT features for speed)")
    ap.add_argument("--warmup", type=int, required=False, default=1,
                    help="If nonzero, run one dummy inference at startup to warm up model loading / CUDA")
    ap.add_argument("--max_tmp_txt", type=int, required=False, default=0,
                    help="If >0, keep only the most recent N .txt files in tmp_dir")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    tmp_dir = Path(args.tmp_dir)
    fold_root = Path(args.fold_root)
    archive_dir = Path(args.archive_dir).resolve() if args.archive_dir else None
    max_tmp_txt = max(0, int(args.max_tmp_txt))
    device = args.device
    sleep_s = max(1, int(args.sleep_ms)) / 1000.0

    if int(args.max_folds) > 0:
        os.environ["OKVIS_IMU_MAX_FOLDS"] = str(int(args.max_folds))
    if str(args.nn_precision).strip():
        os.environ["OKVIS_NN_PRECISION"] = str(args.nn_precision).strip()
    if int(args.dyn_axes) in (0, 1):
        os.environ["OKVIS_IMU_FEATS_DYN_AXES"] = "1" if int(args.dyn_axes) == 1 else "0"

    predict_once_py = (Path(__file__).parent / "predict_once.py").resolve()
    po = _import_predict_once(predict_once_py)

    # Try to import plugin once so that model weights are kept in memory
    predict_fn = po._try_import_plugin(fold_root)
    if predict_fn is None:
        print("IMU_DAEMON warn: plugin not found; will fall back to nominal sigmas.", flush=True)

    # Cache nominal sigmas once
    sgg_nom, saa_nom = po.load_nominal_from_calibrator(fold_root)

    print(f"IMU_DAEMON start tmp_dir={tmp_dir} fold_root={fold_root} device={device}", flush=True)
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        cuda_name = torch.cuda.get_device_name(0) if cuda_ok else ""
        print(f"IMU_DAEMON torch cuda_available={cuda_ok} cuda0={cuda_name}", flush=True)
    except Exception:
        pass
    try:
        print(
            "IMU_DAEMON settings "
            f"OKVIS_IMU_MAX_FOLDS={os.getenv('OKVIS_IMU_MAX_FOLDS','')} "
            f"OKVIS_NN_PRECISION={os.getenv('OKVIS_NN_PRECISION','')} "
            f"OKVIS_IMU_FEATS_DYN_AXES={os.getenv('OKVIS_IMU_FEATS_DYN_AXES','')}",
            flush=True,
        )
    except Exception:
        pass
    if args.acc_model_root or args.gyr_model_root:
        print(f"IMU_DAEMON models acc_model_root={args.acc_model_root} gyr_model_root={args.gyr_model_root}", flush=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)

    if predict_fn is not None and int(args.warmup) != 0:
        try:
            import numpy as np
            t_w0 = time.time()
            K0 = 128
            t_ns = (np.arange(K0, dtype=np.int64) * 5_000_000)
            z = np.zeros((K0,), dtype=float)
            _ = predict_fn(
                K=K0,
                t_ns=t_ns,
                gx=z,
                gy=z,
                gz=z,
                ax=z,
                ay=z,
                az=z,
                device=device,
                fold_root=str(fold_root),
                acc_model_root=args.acc_model_root or None,
                gyr_model_root=args.gyr_model_root or None,
            )
            t_w1 = time.time()
            print(f"IMU_DAEMON warmup elapsed={t_w1 - t_w0:.3f}s", flush=True)
        except Exception as e:
            if args.verbose:
                print(f"IMU_DAEMON warmup failed: {e}", flush=True)

    # Track files we've processed to avoid repeats
    processed = set()

    while True:
        try:
            did_work = False
            t_scan0 = time.time()
            bin_paths = list(tmp_dir.glob("*.bin"))
            try:
                bin_paths.sort(key=lambda p: p.stat().st_mtime)
            except Exception:
                pass
            t_scan1 = time.time()
            scan_s = t_scan1 - t_scan0
            n_bins = len(bin_paths)
            for bin_path in bin_paths:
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
                                did_work = True
                                if archive_dir is not None:
                                    try:
                                        bin_arch = archive_dir / bin_path.name
                                        txt_arch = archive_dir / txt_path.name
                                        shutil.copy2(bin_path, bin_arch)
                                        if not txt_arch.exists():
                                            try:
                                                shutil.copy2(txt_path, txt_arch)
                                            except FileNotFoundError:
                                                pass
                                    except Exception as e:
                                        if args.verbose:
                                            print(f"IMU_DAEMON warn: failed to archive {bin_path.name}: {e}", flush=True)
                                processed.add(bin_path)
                                try:
                                    bin_path.unlink()
                                except FileNotFoundError:
                                    pass
                                except Exception:
                                    pass
                                continue
                except Exception:
                    # Fall through to attempt processing
                    pass

                # Try single-shot inference using in-memory module / plugin
                t0 = time.time()
                t_read = None
                t_pred = None
                t_write = None
                t_arch = None
                t_cleanup = None
                try:
                    K, tns, gx, gy, gz, ax, ay, az = po.read_input_bin(bin_path)
                    t_read = time.time()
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
                                acc_model_root=args.acc_model_root or None,
                                gyr_model_root=args.gyr_model_root or None,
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
                                eg = po._apply_calibrator_if_any('gyr', eg, fold_root, calib_root=Path(args.gyr_model_root) if args.gyr_model_root else None)
                                ea = po._apply_calibrator_if_any('acc', ea, fold_root, calib_root=Path(args.acc_model_root) if args.acc_model_root else None)
                                dtv = dt.reshape(-1, 1)
                                sgg = np.sqrt(np.clip(eg, 0.0, None) * np.clip(dtv, 1e-9, None))
                                saa = np.sqrt(np.clip(ea, 0.0, None) * np.clip(dtv, 1e-9, None))

                    t_pred = time.time()

                    sgg = po._sanitize(sgg, sgg_nom)
                    saa = po._sanitize(saa, saa_nom)
                    if sgg.shape != (K, 3) or saa.shape != (K, 3):
                        sgg = np.repeat(sgg_nom.reshape(1, 3), K, axis=0)
                        saa = np.repeat(saa_nom.reshape(1, 3), K, axis=0)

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

                    po._write_output(txt_path, sgg, saa)
                    t_write = time.time()
                    did_work = True
                    if archive_dir is not None:
                        try:
                            bin_arch = archive_dir / bin_path.name
                            txt_arch = archive_dir / txt_path.name
                            shutil.copy2(bin_path, bin_arch)
                            if not txt_arch.exists():
                                try:
                                    shutil.copy2(txt_path, txt_arch)
                                except FileNotFoundError:
                                    pass
                            t_arch = time.time()
                        except Exception as e:
                            if args.verbose:
                                print(f"IMU_DAEMON warn: failed to archive {bin_path.name}: {e}", flush=True)

                    processed.add(bin_path)
                    try:
                        bin_path.unlink()
                    except FileNotFoundError:
                        pass
                    except Exception:
                        pass
                    t_cleanup = time.time()
                    t1 = time.time()
                    if args.verbose:
                        read_s = (t_read - t0) if t_read is not None else -1.0
                        pred_s = (t_pred - t_read) if (t_pred is not None and t_read is not None) else -1.0
                        write_s = (t_write - t_pred) if (t_write is not None and t_pred is not None) else -1.0
                        total_s = (t1 - t0)
                        print(
                            f"IMU_DAEMON wrote {txt_path.name} K={K} elapsed={total_s:.3f}s "
                            f"(read={read_s:.3f}s pred={pred_s:.3f}s write={write_s:.3f}s)",
                            flush=True,
                        )
                        print(f"IMU_DAEMON pending bins={n_bins} scan={scan_s:.3f}s", flush=True)
                    if args.verbose and archive_dir is not None and t_write is not None and t_arch is not None:
                        try:
                            print(f"IMU_DAEMON timing archive={t_arch - t_write:.3f}s cleanup={t_cleanup - (t_arch or t_write):.3f}s", flush=True)
                        except Exception:
                            pass
                except Exception as e:
                    # If failed, do not mark as processed; try again next loop
                    if args.verbose:
                        print(f"IMU_DAEMON error processing {bin_path.name}: {e}", flush=True)
                        traceback.print_exc()

            # Optionally prune old .txt files in tmp_dir to bound directory size
            if max_tmp_txt > 0:
                try:
                    txt_files = list(tmp_dir.glob("*.txt"))
                    if len(txt_files) > max_tmp_txt:
                        txt_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                        for old in txt_files[max_tmp_txt:]:
                            try:
                                old.unlink()
                            except FileNotFoundError:
                                pass
                            except Exception as e:
                                if args.verbose:
                                    print(f"IMU_DAEMON warn: failed to delete old txt {old.name}: {e}", flush=True)
                except Exception as e:
                    if args.verbose:
                        print(f"IMU_DAEMON warn: pruning txt files failed: {e}", flush=True)

            try:
                processed = {p for p in processed if p.exists()}
            except Exception:
                pass

            if not did_work:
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

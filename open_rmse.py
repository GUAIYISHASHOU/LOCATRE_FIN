#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import math
from pathlib import Path
from typing import Tuple, Dict

import numpy as np


def parse_open_baseline(baseline_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse baseline_est.txt: t(sec), px, py, pz, qw, qx, qy, qz.

    - 首列是以秒为单位的浮点时间戳，需要转换为秒数组。
    - 四元数原始顺序为 qw, qx, qy, qz，我们内部统一为 (w, x, y, z)。
    """
    ts_sec, pos, quat_wxyz = [], [], []
    with baseline_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header_checked = False
        for row in reader:
            if not row:
                continue
            # 跳过表头
            if not header_checked:
                header_checked = True
                # 简单判断是否是 header 行
                try:
                    float(row[0])
                except ValueError:
                    # 例如 "t,px,py,..."
                    continue
            try:
                t_val = float(row[0])
                if t_val < 0:
                    # 跳过无效占位时间戳，如 -1.0
                    continue
                px, py, pz = map(float, row[1:4])
                # 文件格式: qw, qx, qy, qz
                qw, qx, qy, qz = map(float, row[4:8])
            except (ValueError, IndexError):
                continue
            ts_sec.append(t_val)
            pos.append([px, py, pz])
            quat_wxyz.append([qw, qx, qy, qz])

    if not ts_sec:
        raise ValueError(f"No valid poses found in baseline file: {baseline_path}")

    t = np.asarray(ts_sec, dtype=np.float64)
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(quat_wxyz, dtype=np.float64)
    order = np.argsort(t)
    return t[order], p[order], q[order]


def parse_euroc_groundtruth(gt_csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse EuRoC ground truth CSV.

    期待格式: timestamp[ns], px, py, pz, qw, qx, qy, qz
    """
    ts_ns, pos, quat_wxyz = [], [], []
    with gt_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            try:
                t_ns = int(row[0])
                px, py, pz = map(float, row[1:4])
                qw, qx, qy, qz = map(float, row[4:8])
            except (ValueError, IndexError):
                continue
            ts_ns.append(t_ns)
            pos.append([px, py, pz])
            quat_wxyz.append([qw, qx, qy, qz])

    if not ts_ns:
        raise ValueError(f"No valid ground truth poses found in: {gt_csv_path}")

    t = np.asarray(ts_ns, dtype=np.float64) / 1e9
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(quat_wxyz, dtype=np.float64)
    order = np.argsort(t)
    return t[order], p[order], q[order]


def interpolate_position(times_src: np.ndarray, data_src: np.ndarray, times_query: np.ndarray) -> np.ndarray:
    """Linear interpolation for positions (N, 3)."""
    out = np.zeros((times_query.size, 3), dtype=np.float64)
    for j in range(3):
        out[:, j] = np.interp(times_query, times_src, data_src[:, j])
    return out


def _slerp_vectorized(q0, q1, t):
    """Vectorized SLERP between q0 and q1 with factor t.

    q0, q1: (N, 4), (w, x, y, z)
    t: (N,)
    """
    dot = np.sum(q0 * q1, axis=1)

    mask_neg = dot < 0
    q1 = q1.copy()
    q1[mask_neg] = -q1[mask_neg]
    dot[mask_neg] = -dot[mask_neg]

    dot = np.clip(dot, -1.0, 1.0)

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)

    mask_close = sin_theta_0 < 1e-6
    res = np.empty_like(q0)

    mask_normal = ~mask_close
    if np.any(mask_normal):
        t_n = t[mask_normal]
        th_n = theta_0[mask_normal]
        sin_th_n = sin_theta_0[mask_normal]

        s0 = np.sin((1.0 - t_n) * th_n) / sin_th_n
        s1 = np.sin(t_n * th_n) / sin_th_n

        res[mask_normal] = (q0[mask_normal].T * s0).T + (q1[mask_normal].T * s1).T

    if np.any(mask_close):
        t_c = t[mask_close]
        res[mask_close] = (1.0 - t_c)[:, None] * q0[mask_close] + t_c[:, None] * q1[mask_close]
        norms = np.linalg.norm(res[mask_close], axis=1, keepdims=True)
        res[mask_close] /= norms

    return res


def slerp_quaternions(times_src: np.ndarray, quats_src: np.ndarray, times_query: np.ndarray) -> np.ndarray:
    """Spherical Linear Interpolation (SLERP) for quaternions (w, x, y, z)."""
    idxs = np.searchsorted(times_src, times_query)
    idxs = np.clip(idxs, 1, len(times_src) - 1)

    idx0 = idxs - 1
    idx1 = idxs

    t0 = times_src[idx0]
    t1 = times_src[idx1]

    dt = t1 - t0
    dt[dt == 0] = 1e-9
    alpha = (times_query - t0) / dt
    alpha = np.clip(alpha, 0.0, 1.0)

    q0 = quats_src[idx0]
    q1 = quats_src[idx1]

    return _slerp_vectorized(q0, q1, alpha)


def umeyama_alignment(source_pts: np.ndarray, target_pts: np.ndarray, allow_scale: bool = False):
    """Umeyama alignment (closed-form) on 3D points."""
    if source_pts.shape != target_pts.shape:
        raise ValueError("Source and target must have the same shape")
    n = source_pts.shape[0]
    if n < 2:
        raise ValueError("At least two points are required for alignment")

    mu_s = source_pts.mean(axis=0)
    mu_t = target_pts.mean(axis=0)
    X = source_pts - mu_s
    Y = target_pts - mu_t

    cov = (X.T @ Y) / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.ones(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[-1] = -1.0
    R_mat = Vt.T @ np.diag(D) @ U.T

    var_s = np.mean(np.sum(X ** 2, axis=1))
    if allow_scale:
        s_sca = float((S @ D) / (var_s + 1e-12))
    else:
        s_sca = 1.0
    t_vec = mu_t - s_sca * (R_mat @ mu_s)
    return R_mat, t_vec, s_sca


def quat_multiply(q1, q2):
    """Multiply two quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=1)


def compute_angle_diff(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Compute angle difference in degrees between two sets of quaternions (w,x,y,z).

    Angle = 2 * acos(|q1 . q2|)
    """
    dot = np.abs(np.sum(q1 * q2, axis=1))
    dot = np.clip(dot, -1.0, 1.0)
    angles_rad = 2 * np.arccos(dot)
    return np.degrees(angles_rad)


def compute_ate_detailed(times_est: np.ndarray, pos_est: np.ndarray, quat_est: np.ndarray,
                         times_gt: np.ndarray, pos_gt: np.ndarray, quat_gt: np.ndarray,
                         align: str = "se3", max_time_diff: float = 0.02):
    t_min = max(times_est[0], times_gt[0])
    t_max = min(times_est[-1], times_gt[-1])
    mask = (times_est >= t_min) & (times_est <= t_max)

    t_est_ov = times_est[mask]
    p_est_ov = pos_est[mask]
    q_est_ov = quat_est[mask]

    if t_est_ov.size < 2:
        raise RuntimeError("Insufficient temporal overlap.")

    p_gt_interp = interpolate_position(times_gt, pos_gt, t_est_ov)
    q_gt_interp = slerp_quaternions(times_gt, quat_gt, t_est_ov)

    idxs = np.searchsorted(times_gt, t_est_ov)
    idxs = np.clip(idxs, 1, len(times_gt) - 1)
    near_dt = np.minimum(np.abs(t_est_ov - times_gt[idxs - 1]),
                         np.abs(t_est_ov - times_gt[idxs]))
    keep = near_dt <= float(max_time_diff)

    t_common = t_est_ov[keep]
    p_est_c = p_est_ov[keep]
    q_est_c = q_est_ov[keep]
    p_gt_c = p_gt_interp[keep]
    q_gt_c = q_gt_interp[keep]

    if t_common.size < 2:
        raise RuntimeError("Too few matched samples after time filtering.")

    allow_scale = (align.lower() == "sim3")
    R_mat, t_vec, s_sca = umeyama_alignment(p_est_c, p_gt_c, allow_scale=allow_scale)

    p_est_aligned = (s_sca * (p_est_c @ R_mat.T)) + t_vec

    tr = R_mat[0, 0] + R_mat[1, 1] + R_mat[2, 2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (R_mat[2, 1] - R_mat[1, 2]) / S
        qy = (R_mat[0, 2] - R_mat[2, 0]) / S
        qz = (R_mat[1, 0] - R_mat[0, 1]) / S
    elif (R_mat[0, 0] > R_mat[1, 1]) and (R_mat[0, 0] > R_mat[2, 2]):
        S = math.sqrt(1.0 + R_mat[0, 0] - R_mat[1, 1] - R_mat[2, 2]) * 2
        qw = (R_mat[2, 1] - R_mat[1, 2]) / S
        qx = 0.25 * S
        qy = (R_mat[0, 1] + R_mat[1, 0]) / S
        qz = (R_mat[0, 2] + R_mat[2, 0]) / S
    elif R_mat[1, 1] > R_mat[2, 2]:
        S = math.sqrt(1.0 + R_mat[1, 1] - R_mat[0, 0] - R_mat[2, 2]) * 2
        qw = (R_mat[0, 2] - R_mat[2, 0]) / S
        qx = (R_mat[0, 1] + R_mat[1, 0]) / S
        qy = 0.25 * S
        qz = (R_mat[1, 2] + R_mat[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R_mat[2, 2] - R_mat[0, 0] - R_mat[1, 1]) * 2
        qw = (R_mat[1, 0] - R_mat[0, 1]) / S
        qx = (R_mat[0, 2] + R_mat[2, 0]) / S
        qy = (R_mat[1, 2] + R_mat[2, 1]) / S
        qz = 0.25 * S

    q_align_wxyz = np.array([qw, qx, qy, qz])
    q_align_rep = np.tile(q_align_wxyz, (len(q_est_c), 1))

    q_est_aligned = quat_multiply(q_align_rep, q_est_c)

    pos_err = p_est_aligned - p_gt_c
    pos_err_norm = np.linalg.norm(pos_err, axis=1)

    rot_err_deg = compute_angle_diff(q_est_aligned, q_gt_c)

    stats = {
        "rmse_pos": np.sqrt(np.mean(pos_err_norm ** 2)),
        "mean_pos": np.mean(pos_err_norm),
        "median_pos": np.median(pos_err_norm),
        "min_pos": np.min(pos_err_norm),
        "max_pos": np.max(pos_err_norm),
        "std_pos": np.std(pos_err_norm),
        "rmse_rot_deg": np.sqrt(np.mean(rot_err_deg ** 2)),
        "mean_rot_deg": np.mean(rot_err_deg),
        "median_rot_deg": np.median(rot_err_deg),
        "max_rot_deg": np.max(rot_err_deg),
    }

    return stats, (R_mat, t_vec, s_sca)


def process_single_file(est_path: Path, gt_path: Path, args) -> Dict:
    try:
        t_est, p_est, q_est = parse_open_baseline(est_path)
        t_gt, p_gt, q_gt = parse_euroc_groundtruth(gt_path)

        stats, (R_mat, t_vec, s_sca) = compute_ate_detailed(
            t_est, p_est, q_est,
            t_gt, p_gt, q_gt,
            align=args.align,
            max_time_diff=args.max_time_diff,
        )

        return {
            "file": est_path.name,
            "rmse_pos": stats["rmse_pos"],
            "rmse_rot": stats["rmse_rot_deg"],
            "scale": s_sca,
            "status": "OK",
        }
    except Exception as e:
        return {
            "file": est_path.name,
            "rmse_pos": None,
            "rmse_rot": None,
            "scale": None,
            "status": f"Error: {str(e)}",
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="ATE RMSE for open baseline_est.txt (Position + Rotation)")
    ap.add_argument("--est", type=str, default="mh01open/baseline_est.txt",
                    help="Path to baseline_est.txt (open trajectory)")
    ap.add_argument("--gt", type=str, default=str(Path("state_groundtruth_estimate0") / "data.csv"),
                    help="EuRoC GT CSV (state_groundtruth_estimate0/data.csv)")
    ap.add_argument("--align", choices=["se3", "sim3"], default="se3")
    ap.add_argument("--max_time_diff", type=float, default=0.02)
    args = ap.parse_args()

    est_path = Path(args.est)
    gt_path = Path(args.gt)

    if not est_path.exists():
        print(f"Error: Est path not found {est_path}")
        return

    if not gt_path.exists():
        print(f"Error: Ground truth file not found {gt_path}")
        return

    print(f"Loading Est: {est_path}")
    print(f"Loading Ground Truth: {gt_path}")

    print("-" * 80)
    print(f"{'File':<30} | {'ATE RMSE [m]':<12} | {'Rot RMSE [deg]':<15} | {'Scale':<8} | {'Status'}")
    print("-" * 80)

    res = process_single_file(est_path, gt_path, args)
    if res["status"] == "OK":
        print(f"{res['file']:<30} | {res['rmse_pos']:<12.6f} | {res['rmse_rot']:<15.6f} | {res['scale']:<8.4f} | OK")
    else:
        print(f"{res['file']:<30} | {'-':<12} | {'-':<15} | {'-':<8} | {res['status']}")

    print("-" * 80)


if __name__ == "__main__":
    main()

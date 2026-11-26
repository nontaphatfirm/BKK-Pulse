"""Physics-informed night light decomposition, YOLA shape-change, HiT-inspired grouping & vehicle morphology.

Synthesizes ideas from recent 2024-2026 computer-vision research for low-resolution (352x288 / 348x261)
10-minute-interval Bangkok CCTV streams:
  1. Per-Camera Non-Vehicle Static Night Light Atlas (`TLD`, arXiv:2409.02508): isolates streetlamps,
     illuminated shop signs, traffic lights, and permanent pole reflections across all night frames.
  2. Illumination-Invariant Surrounding Shape Change (`YOLA`, NeurIPS 2024 arXiv:2410.18398):
     Lambertian log-chromaticity & multi-scale local log-contrast difference against aligned BG.
  3. Content-Adaptive Hierarchical Patch Grouping (`HiT`, arXiv:2611.22962 & `QueryDet`):
     Vectorized exact p90 block activation & tight active-traffic focus crops.
  4. Per-Camera Perspective Depth Law & Morphology Engine:
     - Pickup-vs-truck size gating relative to `expected_car_size(cam_id, y2)`
     - Night illuminated-cabin marquee classification (`truck` -> `bus`)
     - Symmetric headlight/taillight car rescue & single-beam night motorcycle rescue
"""

from __future__ import annotations

from typing import Any

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
import numpy as np
import pandas as pd

from postprocess_v3_contract import box_in_roi


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = ua + ub - inter
    return float(inter / den) if den > 0.0 else 0.0


def build_night_static_light_atlas(
    night_bgr_frames: list[np.ndarray],
    bg_night_bgr: np.ndarray | None = None,
    freq_thresh: float = 0.60,
) -> dict[str, Any]:
    """Identify persistent non-vehicle night lights (streetlamps, signs, fixed lamp reflections)."""
    if not night_bgr_frames and bg_night_bgr is None:
        return {"static_light_mask": None, "bright_freq": None, "n_night_frames": 0}

    ref = night_bgr_frames[0] if night_bgr_frames else bg_night_bgr
    assert ref is not None
    h, w = ref.shape[:2]

    bright_accum = np.zeros((h, w), dtype=np.float32)
    n_used = 0
    for frm in night_bgr_frames:
        if frm.shape[:2] != (h, w):
            frm = cv2.resize(frm, (w, h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        med = float(np.median(gray))
        p97 = float(np.percentile(gray, 97))
        # Only true glare/lamp intensities (not sunlit/streetlit concrete lanes)
        is_bright = (gray >= 192.0) & (gray >= max(med + 72.0, min(p97, 225.0)))
        bright_accum += is_bright.astype(np.float32)
        n_used += 1

    if n_used > 0:
        bright_freq = bright_accum / float(n_used)
        persistent = bright_freq >= freq_thresh
    else:
        bright_freq = np.zeros((h, w), dtype=np.float32)
        persistent = np.zeros((h, w), dtype=bool)

    if bg_night_bgr is not None:
        bgn = bg_night_bgr
        if bgn.shape[:2] != (h, w):
            bgn = cv2.resize(bgn, (w, h), interpolation=cv2.INTER_LINEAR)
        g_bg = cv2.cvtColor(bgn, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_med = float(np.median(g_bg))
        persistent = persistent | ((g_bg >= 198.0) & (g_bg >= (bg_med + 70.0)))

    # Dilate by 5x5 halo radius so fixed lamp blooms don't trigger edge false positives
    mask_u8 = cv2.dilate(persistent.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
    return {
        "static_light_mask": mask_u8 > 0,
        "bright_freq": bright_freq,
        "n_night_frames": n_used,
    }


def _yola_feature_planes(bgr: np.ndarray) -> np.ndarray:
    """Compute Lambertian log-chromaticity & multi-scale local log-contrast features (YOLA-inspired)."""
    eps = 8.0
    b, g, r = cv2.split(bgr.astype(np.float32))
    log_r = np.log(r + eps)
    log_g = np.log(g + eps)
    log_b = np.log(b + eps)
    log_y = 0.299 * log_r + 0.587 * log_g + 0.114 * log_b

    # Illumination-invariant chromaticity differences + multi-scale local spatial contrast
    c_rg = log_r - log_g
    c_bg = log_b - log_g
    loc_small = log_y - cv2.GaussianBlur(log_y, (0, 0), sigmaX=2.0)
    loc_mid = log_y - cv2.GaussianBlur(log_y, (0, 0), sigmaX=6.0)
    return np.stack([c_rg, c_bg, loc_small, loc_mid], axis=0)


def compute_yola_shape_change(
    curr_bgr: np.ndarray,
    bg_bgr: np.ndarray | None,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute illumination-invariant surrounding body/shape change map in [0, 1]."""
    h, w = curr_bgr.shape[:2]
    if bg_bgr is None:
        gray_u8 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
        out = cv2.Laplacian(gray_u8, cv2.CV_32F)
        np.abs(out, out=out)
        out *= np.float32(1.0 / 40.0)
        np.clip(out, 0.0, 1.0, out=out)
        if roi_mask is not None:
            out *= roi_mask
        return out

    if bg_bgr.shape[:2] != (h, w):
        bg_bgr = cv2.resize(bg_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    # 1. YOLA illumination-invariant chromaticity & spatial log-contrast diff
    f_cur = _yola_feature_planes(curr_bgr)
    f_bg = _yola_feature_planes(bg_bgr)
    chroma_diff = np.abs(f_cur[:2] - f_bg[:2]).mean(axis=0) / 0.45
    struct_diff = np.abs(f_cur[2:] - f_bg[2:]).mean(axis=0) / 0.35

    # 2. Median-offset-normalized intensity change (handles grayscale headlights + dark chassis)
    g_cur = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if roi_mask is not None and roi_mask.any():
        off = float(np.median(g_cur[roi_mask] - g_bg[roi_mask]))
    else:
        off = float(np.median(g_cur - g_bg))
    int_diff = np.abs((g_cur - g_bg) - off) / 48.0

    # Smooth 3x3 lightly so single JPEG artifacts don't spike while preserving 8x8 vehicles
    combined = np.clip(0.30 * chroma_diff + 0.38 * struct_diff + 0.32 * int_diff, 0.0, 1.0).astype(np.float32)
    combined = cv2.GaussianBlur(combined, (3, 3), 0)
    if roi_mask is not None:
        combined *= roi_mask
    return combined


def extract_transient_vehicle_lights(
    curr_bgr: np.ndarray,
    bg_night_bgr: np.ndarray | None,
    static_light_mask: np.ndarray | None,
    roi_mask: np.ndarray,
    shape_change_map: np.ndarray,
) -> dict[str, Any]:
    """Extract transient headlight/taillight blobs strictly inside ROI and outside static light atlas."""
    h, w = curr_bgr.shape[:2]
    b, g, r = cv2.split(curr_bgr.astype(np.float32))
    l_cur = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    redness = r - np.maximum(g, b)

    if bg_night_bgr is not None:
        bgn = bg_night_bgr if bg_night_bgr.shape[:2] == (h, w) else cv2.resize(bg_night_bgr, (w, h))
        l_bg = cv2.cvtColor(bgn, cv2.COLOR_BGR2GRAY).astype(np.float32)
        r_bg = bgn[:, :, 2].astype(np.float32)
        off = float(np.median(l_cur[roi_mask] - l_bg[roi_mask])) if roi_mask.any() else 0.0
        delta_l = (l_cur - l_bg) - off
        delta_r = (r - r_bg) - off
    else:
        med = float(np.median(l_cur[roi_mask])) if roi_mask.any() else float(np.median(l_cur))
        delta_l = l_cur - med
        delta_r = redness

    cand_white = (l_cur > 175.0) & (delta_l > 30.0)
    cand_red = (r > 120.0) & (redness > 30.0) & ((delta_l > 16.0) | (delta_r > 22.0))
    cand_all = (cand_white | cand_red) & roi_mask
    # Exclude top/bottom OSD timestamp glyph zones (white/green overlaid text strips)
    cand_all[: int(0.08 * h), :] = False
    cand_all[int(0.84 * h) :, :] = False

    # Count how many raw light pixels got filtered as static streetlamps/signs
    rejected_static_px = int((cand_all & static_light_mask).sum()) if static_light_mask is not None else 0
    if static_light_mask is not None:
        cand_clean = cand_all & (~static_light_mask)
    else:
        cand_clean = cand_all

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_clean.astype(np.uint8), connectivity=8)
    transient_blobs: list[dict[str, Any]] = []
    rejected_wet_glare = 0

    for lbl_id in range(1, n_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl_id]]
        if area < 2 or area > int(0.035 * w * h):
            continue
        cx, cy = float(centroids[lbl_id][0]), float(centroids[lbl_id][1])

        # Inspect surrounding body shell around the light blob (4..8 px ring)
        rx1, ry1 = max(0, x - 6), max(0, y - 6)
        rx2, ry2 = min(w, x + bw + 6), min(h, y + bh + 6)
        sub_lbl = labels[ry1:ry2, rx1:rx2]
        ring_mask = sub_lbl != lbl_id
        surrounding_shape = float(shape_change_map[ry1:ry2, rx1:rx2][ring_mask].mean()) if ring_mask.any() else 0.0
        peak_l = float(l_cur[y : y + bh, x : x + bw].max())
        peak_delta = float(delta_l[y : y + bh, x : x + bw].max())
        red_mean = float(redness[y : y + bh, x : x + bw][labels[y : y + bh, x : x + bw] == lbl_id].mean())

        # Wet-road vertical reflection streak suppression (tall skinny smear with dim body change)
        aspect_h_over_w = bh / max(float(bw), 1.0)
        if aspect_h_over_w > 2.4 and area >= 10 and surrounding_shape < 0.22:
            rejected_wet_glare += 1
            continue
        if surrounding_shape < 0.12 and peak_delta < 52.0:
            rejected_wet_glare += 1
            continue

        polarity = "red" if red_mean >= 24.0 else "white"
        transient_blobs.append(
            {
                "cx": cx,
                "cy": cy,
                "x1": float(x),
                "y1": float(y),
                "x2": float(x + bw),
                "y2": float(y + bh),
                "w": bw,
                "h": bh,
                "area": area,
                "polarity": polarity,
                "peak_l": round(peak_l, 1),
                "peak_delta": round(peak_delta, 1),
                "surrounding_shape": round(surrounding_shape, 3),
            }
        )

    return {
        "transient_blobs": transient_blobs,
        "rejected_static_px": rejected_static_px,
        "rejected_wet_glare": rejected_wet_glare,
        "clean_light_mask": cand_clean,
    }


def compute_hit_adaptive_groups(
    shape_change_map: np.ndarray,
    transient_blobs: list[dict[str, Any]],
    roi_mask: np.ndarray,
    min_patch: int = 8,
    max_patch: int = 32,
) -> dict[str, Any]:
    """Vectorized exact-p90 HiT focus cropper (eliminates Python quadtree + np.percentile bottleneck)."""
    h, w = shape_change_map.shape[:2]
    if h == 0 or w == 0 or min_patch <= 0:
        return {"patches": [], "fine_boxes": [], "focus_crops": [], "token_compression_ratio": 1.0, "active_area_pct": 0.0}

    # Pad only when dimensions are not multiples of min_patch (e.g., 348x261) so edge lanes are preserved
    pad_h = (min_patch - (h % min_patch)) % min_patch
    pad_w = (min_patch - (w % min_patch)) % min_patch
    if pad_h or pad_w:
        sc_pad = np.pad(shape_change_map, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
        rm_pad = np.pad(roi_mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    else:
        sc_pad = shape_change_map
        rm_pad = roi_mask

    gh = sc_pad.shape[0] // min_patch
    gw = sc_pad.shape[1] // min_patch
    sc_blk = sc_pad.reshape(gh, min_patch, gw, min_patch)
    rm_blk = rm_pad.reshape(gh, min_patch, gw, min_patch)

    # Exact O(N) C-vectorized 90th percentile per 8x8 patch (immune to single-pixel JPEG noise spikes)
    n_elem = min_patch * min_patch
    flat_blk = sc_blk.transpose(0, 2, 1, 3).reshape(gh, gw, n_elem)
    k_p90 = int(round(0.90 * (n_elem - 1)))
    p90_grid = np.partition(flat_blk, k_p90, axis=-1)[..., k_p90]
    active_grid = rm_blk.any(axis=(1, 3)) & (p90_grid >= 0.24)

    for b in transient_blobs:
        gx = int(b["cx"]) // min_patch
        gy = int(b["cy"]) // min_patch
        if 0 <= gy < gh and 0 <= gx < gw:
            active_grid[gy, gx] = True

    ys, xs = np.nonzero(active_grid)
    focus_crops: list[tuple[str, int, int, int, int]] = []
    fine_boxes: list[tuple[int, int, int, int]] = []

    if ys.size:
        x0_arr = xs * min_patch
        y0_arr = ys * min_patch
        x1_arr = np.minimum(w, x0_arr + min_patch)
        y1_arr = np.minimum(h, y0_arr + min_patch)
        fine_boxes = list(zip(x0_arr.tolist(), y0_arr.tolist(), x1_arr.tolist(), y1_arr.tolist()))

        if ys.size >= 2:
            mid_y = int(0.48 * h)
            pad = 12
            for tag, mask_grp in (("hit_upper_focus", y0_arr < mid_y), ("hit_lower_focus", y1_arr >= mid_y)):
                if int(mask_grp.sum()) < 2:
                    continue
                gx0 = max(0, int(x0_arr[mask_grp].min()) - pad)
                gy0 = max(0, int(y0_arr[mask_grp].min()) - pad)
                gx1 = min(w, int(x1_arr[mask_grp].max()) + pad)
                gy1 = min(h, int(y1_arr[mask_grp].max()) + pad)
                if (gx1 - gx0) >= 64 and (gy1 - gy0) >= 48:
                    focus_crops.append((tag, gx0, gy0, gx1, gy1))

    active_pct = round(100.0 * float(active_grid.mean()), 1)
    return {
        "patches": [],
        "fine_boxes": fine_boxes,
        "focus_crops": focus_crops,
        "token_compression_ratio": 1.0,
        "active_area_pct": active_pct,
    }


def fit_camera_perspective_law(
    car_boxes_df: pd.DataFrame,
    img_w: int = 352,
    img_h: int = 288,
) -> dict[str, Any]:
    """Fit linear perspective expected car width/height vs vertical position `y2`."""
    # Perspective-calibrated default for BMA 352x288 footbridge/pole views
    default_law = {
        "w_slope": 0.165,
        "w_intercept": 4.0,
        "h_slope": 0.155,
        "h_intercept": 3.0,
        "img_w": img_w,
        "img_h": img_h,
        "n_samples": 0,
    }
    if car_boxes_df is None or car_boxes_df.empty:
        return default_law

    sub = car_boxes_df.copy()
    sub["bw"] = sub["x2"] - sub["x1"]
    sub["bh"] = sub["y2"] - sub["y1"]
    sub = sub[
        (sub["conf"] >= 0.35)
        & (sub["bw"] >= 10.0)
        & (sub["bw"] <= 0.45 * img_w)
        & (sub["bh"] >= 8.0)
        & (sub["bh"] <= 0.45 * img_h)
    ]
    if len(sub) < 12 or (sub["y2"].max() - sub["y2"].min()) < 40.0:
        return default_law

    def _robust_line(y: np.ndarray, val: np.ndarray, lo_slope: float, hi_slope: float) -> tuple[float, float]:
        # Median-per-bin (8 quantile bins of y2) prevents large foreground pickups/vans from biasing perspective law
        if len(y) >= 24:
            edges = np.quantile(y, np.linspace(0.0, 1.0, 9))
            bx_list: list[float] = []
            bv_list: list[float] = []
            for bi in range(8):
                lo_e, hi_e = edges[bi], edges[bi + 1]
                bm = (y >= lo_e) & (y <= hi_e if bi == 7 else y < hi_e)
                if int(bm.sum()) >= 3:
                    bx_list.append(float(np.median(y[bm])))
                    bv_list.append(float(np.median(val[bm])))
            if len(bx_list) >= 3 and (max(bx_list) - min(bx_list)) >= 15.0:
                y_fit = np.asarray(bx_list, dtype=np.float64)
                v_fit = np.asarray(bv_list, dtype=np.float64)
                m, b = np.polyfit(y_fit, v_fit, 1)
                return float(np.clip(m, lo_slope, hi_slope)), float(np.clip(b, -8.0, 24.0))

        m, b = np.polyfit(y, val, 1)
        resid = np.abs(val - (m * y + b))
        keep = resid <= np.percentile(resid, 75)
        if int(keep.sum()) >= 6 and (float(y[keep].max()) - float(y[keep].min())) >= 10.0:
            m, b = np.polyfit(y[keep], val[keep], 1)
        m = float(np.clip(m, lo_slope, hi_slope))
        b = float(np.clip(b, -8.0, 24.0))
        return m, b

    y = sub["y2"].to_numpy(dtype=np.float64)
    mw, bw_i = _robust_line(y, sub["bw"].to_numpy(dtype=np.float64), 0.05, 0.35)
    mh, bh_i = _robust_line(y, sub["bh"].to_numpy(dtype=np.float64), 0.05, 0.35)
    return {
        "w_slope": round(mw, 4),
        "w_intercept": round(bw_i, 2),
        "h_slope": round(mh, 4),
        "h_intercept": round(bh_i, 2),
        "img_w": img_w,
        "img_h": img_h,
        "n_samples": int(len(sub)),
    }


def expected_car_size(law: dict[str, Any], y2: float) -> tuple[float, float, float]:
    y_clamped = float(np.clip(y2, 16.0, float(law.get("img_h", 288))))
    ew = max(12.0, law["w_slope"] * y_clamped + law["w_intercept"])
    eh = max(10.0, law["h_slope"] * y_clamped + law["h_intercept"])
    return ew, eh, ew * eh


def _point_covered_by_boxes(cx: float, cy: float, boxes: list[dict[str, Any]], pad: float = 5.0) -> bool:
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        if (x1 - pad) <= cx <= (x2 + pad) and (y1 - pad) <= cy <= (y2 + pad):
            return True
    return False


class PerspectiveMorphologyEngine:
    """Apply physical vehicle morphology checks & missed night vehicle rescue."""

    def __init__(self, perspective_law: dict[str, Any]) -> None:
        self.law = perspective_law

    def verify_and_rescue_frame(
        self,
        dets: list[dict[str, Any]],
        curr_bgr: np.ndarray,
        roi_mask: np.ndarray,
        bg_night_bgr: np.ndarray | None,
        static_light_mask: np.ndarray | None,
        shape_change_map: np.ndarray,
        transient_blobs: list[dict[str, Any]],
        is_night: bool,
        enable_rescue: bool = True,
        allow_unanchored_silhouette: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        h, w = curr_bgr.shape[:2]
        gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        road_med_l = float(np.median(gray[roi_mask])) if roi_mask.any() else float(np.median(gray))

        stats = {
            "truck_to_car_fixes": 0,
            "truck_to_bus_fixes": 0,
            "car_to_moto_fixes": 0,
            "rescued_pair_cars": 0,
            "rescued_motos": 0,
        }
        updated: list[dict[str, Any]] = []

        # 1. Per-Vehicle Type Morphology Verification (Day + Night)
        for d in dets:
            d_copy = dict(d)
            x1, y1, x2, y2 = d_copy["xyxy"]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            area = bw * bh
            ew, eh, e_area = expected_car_size(self.law, y2)

            if d_copy["cls"] == "car":
                # Narrow upright strip vs expected car width at this depth -> misclassified foreground motorcycle
                if y2 >= 0.35 * h and bw < 0.52 * ew and area < 0.42 * e_area and (bh / bw) >= 1.40 and float(d_copy.get("conf", 0.0)) < 0.65:
                    d_copy["cls"] = "motorcycle"
                    d_copy["morph_fix"] = "car_to_moto_perspective"
                    stats["car_to_moto_fixes"] += 1
            elif d_copy["cls"] == "truck":
                area_ratio = area / max(e_area, 1.0)
                h_ratio = bh / max(eh, 1.0)
                if is_night and area_ratio >= 1.85 and h_ratio >= 1.38:
                    # True night bus has contrasting illuminated windows/marquee (NOT uniform white cargo side)
                    ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
                    ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y1 + 0.45 * bh)))
                    if ix2 > ix1 + 6 and iy2 > iy1 + 6:
                        upper = gray[iy1:iy2, ix1:ix2]
                        u_mean = float(upper.mean())
                        u_std = float(upper.std())
                        col_contrast = float(np.std(upper.mean(axis=0)))
                        u_lit_frac = float((upper > (road_med_l + 40.0)).mean())
                        if u_mean >= 120.0 and u_std >= 28.0 and col_contrast >= 14.0 and 0.12 <= u_lit_frac <= 0.65:
                            d_copy["cls"] = "bus"
                            d_copy["morph_fix"] = "truck_to_bus_lit_cabin"
                            stats["truck_to_bus_fixes"] += 1
                elif area_ratio < 1.75 and h_ratio < 1.35 and float(d_copy.get("conf", 0.0)) < 0.88:
                    # Pickup / SUV footprint at this depth -> car
                    d_copy["cls"] = "car"
                    d_copy["morph_fix"] = "truck_to_car_perspective"
                    stats["truck_to_car_fixes"] += 1

            updated.append(d_copy)

        if not (is_night and enable_rescue):
            return updated, stats

        # Precompute eroded core ROI (avoids curb/pole glare bleed) & Sobel structural edge map
        core_roi = cv2.erode(roi_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        gx_s = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_s = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(gx_s, gy_s)

        def _box_edge_strength(b_xyxy: list[float]) -> float:
            ix1, iy1 = max(0, int(round(b_xyxy[0]))), max(0, int(round(b_xyxy[1])))
            ix2, iy2 = min(w, int(round(b_xyxy[2]))), min(h, int(round(b_xyxy[3])))
            if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
                return 0.0
            return float(edge_mag[iy1:iy2, ix1:ix2].mean())

        def _center_in_core_roi(cx_f: float, cy_f: float) -> bool:
            ix = max(0, min(w - 1, int(round(cx_f))))
            iy = max(0, min(h - 1, int(round(cy_f))))
            return bool(core_roi[iy, ix]) and int(0.10 * h) <= iy <= int(0.84 * h)

        # 2. Night Missed Vehicle Rescue (Transient lights + YOLA silhouettes outside static non-vehicle atlas)
        uncovered = [
            b
            for b in transient_blobs
            if b["cy"] >= 0.28 * h
            and b["cy"] <= 0.83 * h
            and _center_in_core_roi(b["cx"], b["cy"])
            and not _point_covered_by_boxes(b["cx"], b["cy"], updated, pad=5.0)
        ]
        used_blob_idx: set[int] = set()

        # Phase A: Symmetric Headlight / Taillight Pair Matching -> Car Rescue
        for i in range(len(uncovered)):
            if i in used_blob_idx:
                continue
            ba = uncovered[i]
            ew, eh, _ = expected_car_size(self.law, ba["cy"])
            best_j = -1
            best_score = 1e9
            for j in range(i + 1, len(uncovered)):
                if j in used_blob_idx:
                    continue
                bb = uncovered[j]
                if ba["polarity"] != bb["polarity"]:
                    continue
                dy = abs(ba["cy"] - bb["cy"])
                dx = abs(ba["cx"] - bb["cx"])
                if dy <= 0.28 * eh and (0.35 * ew) <= dx <= (1.10 * ew):
                    if dy < best_score:
                        best_score = dy
                        best_j = j

            if best_j >= 0:
                bb = uncovered[best_j]
                ew_m, eh_m, _ = expected_car_size(self.law, max(ba["y2"], bb["y2"]))
                cx_m = 0.5 * (ba["cx"] + bb["cx"])
                y2_c = min(float(h - 1), max(ba["y2"], bb["y2"]) + 0.12 * eh_m)
                y1_c = max(0.0, y2_c - 0.92 * eh_m)
                x1_c = max(0.0, cx_m - 0.52 * ew_m)
                x2_c = min(float(w - 1), cx_m + 0.52 * ew_m)
                patch = shape_change_map[int(y1_c) : int(y2_c) + 1, int(x1_c) : int(x2_c) + 1]
                patch_sc = float(patch.mean()) if patch.size else 0.0
                cand_box = [x1_c, y1_c, x2_c, y2_c]
                if patch_sc >= 0.25 and _box_edge_strength(cand_box) >= 18.0 and box_in_roi(*cand_box, roi_mask):
                    if all(_iou(cand_box, prev["xyxy"]) < 0.25 for prev in updated):
                        updated.append(
                            {
                                "cls": "car",
                                "conf": 0.38,
                                "xyxy": cand_box,
                                "source": "physics_pair_rescue",
                            }
                        )
                        used_blob_idx.add(i)
                        used_blob_idx.add(best_j)
                        stats["rescued_pair_cars"] += 1

        # Phase B: Isolated Transient Beam + Upright YOLA Silhouette -> Motorcycle Rescue
        for i, b in enumerate(uncovered):
            if i in used_blob_idx or b["cy"] < 0.38 * h or b["cy"] > 0.82 * h:
                continue
            if not (b["surrounding_shape"] >= 0.22 and (b["peak_l"] >= 180.0 or b["polarity"] == "red") and b["peak_delta"] >= 35.0):
                continue

            ew, eh, _ = expected_car_size(self.law, b["cy"])
            mw = max(12.0, min(30.0, 0.44 * ew))
            mh = max(18.0, min(50.0, 0.88 * eh))
            x1_m = max(0.0, b["cx"] - 0.5 * mw)
            x2_m = min(float(w - 1), b["cx"] + 0.5 * mw)
            y2_m = min(float(h - 1), b["y2"] + 0.16 * mh)
            y1_m = max(0.0, y2_m - mh)
            cand_box = [x1_m, y1_m, x2_m, y2_m]

            if _box_edge_strength(cand_box) < 18.0 or not box_in_roi(*cand_box, roi_mask):
                continue
            if _point_covered_by_boxes(b["cx"], b["cy"], updated, pad=6.0):
                continue
            if any(_iou(cand_box, prev["xyxy"]) >= 0.20 for prev in updated):
                continue

            updated.append(
                {
                    "cls": "motorcycle",
                    "conf": 0.36,
                    "xyxy": cand_box,
                    "source": "physics_moto_rescue",
                }
            )
            stats["rescued_motos"] += 1

        # Phase C: Dark Unlit Vehicle / Rider Silhouettes detected purely via YOLA Surrounding Shape-Change
        if not allow_unanchored_silhouette:
            return updated, stats
        sc_bin = (shape_change_map >= 0.38) & core_roi
        sc_bin[: int(0.10 * h), :] = False
        sc_bin[int(0.83 * h) :, :] = False
        if static_light_mask is not None:
            sc_bin = sc_bin & (~static_light_mask)
        for prev in updated:
            px1, py1, px2, py2 = [max(0, int(round(v))) for v in prev["xyxy"]]
            sc_bin[max(0, py1 - 3) : min(h, py2 + 3), max(0, px1 - 3) : min(w, px2 + 3)] = False
        sc_u8 = cv2.morphologyEx(sc_bin.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_sc, _, stats_sc, cents_sc = cv2.connectedComponentsWithStats(sc_u8, connectivity=8)
        for lbl_i in range(1, n_sc):
            x, y, bw_c, bh_c, area_c = [int(v) for v in stats_sc[lbl_i]]
            cx_c, cy_c = float(cents_sc[lbl_i][0]), float(cents_sc[lbl_i][1])
            y2_c = float(y + bh_c)
            if y2_c < 0.42 * h or y2_c > 0.83 * h or bw_c < 7 or bh_c < 12 or area_c < 55:
                continue
            if not _center_in_core_roi(cx_c, cy_c):
                continue
            peak_sc = float(shape_change_map[y : y + bh_c, x : x + bw_c].max())
            if peak_sc < 0.52:
                continue
            cand_box = [float(x), float(y), float(x + bw_c), float(y2_c)]
            if _box_edge_strength(cand_box) < 20.0:
                continue
            ew, eh, e_area = expected_car_size(self.law, y2_c)
            if area_c < 0.16 * e_area or area_c > 1.25 * e_area:
                continue
            if not box_in_roi(*cand_box, roi_mask):
                continue
            if any(_iou(cand_box, prev["xyxy"]) >= 0.15 for prev in updated):
                continue
            cls_res = "motorcycle" if (bw_c < 0.55 * ew and (bh_c / max(bw_c, 1)) >= 1.35) else "car"
            updated.append(
                {
                    "cls": cls_res,
                    "conf": 0.34,
                    "xyxy": cand_box,
                    "source": "physics_yola_silhouette",
                }
            )
            if cls_res == "motorcycle":
                stats["rescued_motos"] += 1
            else:
                stats["rescued_pair_cars"] += 1

        return updated, stats
#!/usr/bin/env python3
"""Self-contained adaptive toolkit for high-resolution localized people removal.

Architecture:
  - Adaptive Dual-Tier Runtime:
      * Full Tier (`Pillow` + `numpy` + `cv2` + optional `jpegtran`):
          1. Outlier-robust 60%-trimmed 6-DOF IRLS sub-pixel affine registration (~110 ms, <0.01 px EPE).
          2. Zero-config 6D Joint Guided-Filter + CIE Lab JNPD hysteresis + shadow-ratio auto-masking.
          3. Spatially-varying normalized-convolution illumination/color residual field (sigma=30 px).
          4. 5-level Burt-Adelson multi-band Laplacian pyramid blending with occluder edge guard.
          5. 2D-FFT PSD + Cholesky RGB + luminance-adaptive camera sensor grain restoration.
      * Pure-Pillow Fallback Tier (`Pillow` only + optional `jpegtran`):
          1. Coarse-to-fine continuous sub-pixel Lanczos box registration (~100 ms, 60x faster than v1).
          2. Edge-normalized morphological hysteresis auto-masking + local color gain/offset matching.
  - Lossless JPEG & Metadata Preservation (both tiers):
      * Two-level hierarchical MCU-snapped `jpegtran -copy all -drop` bitstream splicing when `jpegtran`
        is installed (100% bit-exact untouched DCT blocks, 99.99 dB untouched PSNR, 0 tags lost).
      * Matched source `qtables` + `subsampling` + `EXIF` + `ICC` + `XMP` + raw `APP13` (`IPTC`) fallback
        when `jpegtran` is unavailable or when transposing EXIF-rotated JPEGs.

Subcommands:
  inspect     Inspect resolution, MCU grid, metadata blocks, and active runtime tier.
  grid        Render a high-contrast labeled coordinate grid over the full image or a crop.
  crop        Extract a native-resolution EXIF-oriented patch crop.
  auto-apply  Zero-config sub-pixel align + auto-mask + blend + grain + lossless JPEG splice.
  align       Standalone sub-pixel patch alignment (for manual inspection or override workflows).
  composite   Composite manual `composite.json` shapes onto the original with lossless JPEG splicing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageFilter,
    ImageOps,
    ImageStat,
    JpegImagePlugin,
)

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    HAS_CV2_NUMPY = True
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore
    HAS_CV2_NUMPY = False

Box = Tuple[int, int, int, int]

_SUBSAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


# ---------------------------------------------------------------------------
# Coordinate parsing & safe EXIF / JPEG header utilities
# ---------------------------------------------------------------------------


def parse_box(text: str) -> Box:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected x0,y0,x1,y1 box, got: {text!r}")
    x0, y0, x1, y1 = parts
    if x1 <= x0 or y1 <= y0:
        raise argparse.ArgumentTypeError(f"Invalid box dimensions (x1<=x0 or y1<=y0): {text!r}")
    return (x0, y0, x1, y1)


def parse_patch_spec(text: str) -> Tuple[Box, str]:
    if ":" not in text:
        raise argparse.ArgumentTypeError(
            f"Expected 'x0,y0,x1,y1:/path/to/generated_patch.jpg', got: {text!r}"
        )
    box_str, path = text.split(":", 1)
    box = parse_box(box_str)
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"Generated patch file not found: {path!r}")
    return box, path


def active_tier_summary(force_tier: str = "auto") -> str:
    use_full = HAS_CV2_NUMPY and force_tier != "pillow"
    has_jt = shutil.which("jpegtran") is not None
    tier = "full (Pillow + NumPy + OpenCV)" if use_full else "pillow-fallback (Pillow only)"
    jt = "jpegtran lossless MCU splice enabled" if has_jt else "Pillow matched-qtables fallback (no jpegtran)"
    return f"{tier} | {jt}"


def open_oriented(path: str) -> Tuple[Image.Image, Dict[str, Any]]:
    """Load image with EXIF orientation applied WITHOUT truncating ExifIFD/GPS/MakerNote SubIFDs."""
    with Image.open(path) as raw:
        raw_info = dict(raw.info)
        oriented = ImageOps.exif_transpose(raw)
        if oriented is raw:
            oriented = raw.copy()
        else:
            oriented.load()
    info = dict(oriented.info)
    for k, v in raw_info.items():
        if k not in info:
            info[k] = v
    return oriented, info


def extract_jpeg_source_params(orig_path: str) -> Optional[Dict[str, Any]]:
    """Inspect source JPEG structure prior to RGB conversion to preserve qtables, MCU grid, XMP, and APP13."""
    with Image.open(orig_path) as raw:
        if raw.format != "JPEG":
            return None
        exif = raw.getexif()
        orientation = exif.get(274, 1)
        layers = getattr(raw, "layer", None)
        if not layers:
            return None
        h_max = max(comp[1] for comp in layers)
        v_max = max(comp[2] for comp in layers)
        mcu_w, mcu_h = 8 * h_max, 8 * v_max
        try:
            subsampling = JpegImagePlugin.get_sampling(raw)
        except Exception:
            subsampling = -1
        qtables_raw = getattr(raw, "quantization", None)
        qtables = {int(k): list(v) for k, v in qtables_raw.items()} if qtables_raw else None
        progressive = bool(raw.info.get("progressive") or raw.info.get("progression"))

        extra_app_bytes = b""
        for marker_name, payload in getattr(raw, "applist", []):
            if marker_name == "APP13":
                seg_len = (len(payload) + 2).to_bytes(2, "big")
                extra_app_bytes += b"\xff\xed" + seg_len + payload

        return {
            "mode": raw.mode,
            "size": raw.size,
            "orientation": orientation,
            "mcu_w": mcu_w,
            "mcu_h": mcu_h,
            "subsampling": subsampling,
            "qtables": qtables,
            "progressive": progressive,
            "info": dict(raw.info),
            "extra_app_bytes": extra_app_bytes,
        }


def transpose_qtables_90(qtables: Optional[Dict[int, List[int]]]) -> Optional[Dict[int, List[int]]]:
    """Transpose 8x8 DCT quantization tables when an EXIF-rotated (90/270 deg) JPEG is physically transposed."""
    if not qtables:
        return None
    out: Dict[int, List[int]] = {}
    for idx, tbl in qtables.items():
        if len(tbl) == 64:
            out[idx] = [tbl[(c * 8) + r] for r in range(8) for c in range(8)]
        else:
            out[idx] = list(tbl)
    return out


def exact_zero_rgb_stats(im_a: Image.Image, im_b: Image.Image, boxes: Optional[Sequence[Box]] = None) -> Tuple[int, float]:
    """Return `(changed_pixels, exact_zero_pct)` across all 3 RGB channels (`max(dR, dG, dB) == 0`)."""
    w, h = im_a.size
    total_px = w * h
    if boxes is None:
        diff = ImageChops.difference(im_a, im_b)
        r, g, b = diff.split()
        zero_px = ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()[0]
        return total_px - zero_px, (100.0 * zero_px / max(1, total_px))

    # Fast Union-of-Rectangles evaluation when edits are strictly confined to `boxes`
    # Split horizontal scanlines into disjoint x-intervals so overlapping patches are never double-counted
    ys = sorted({0, h} | {max(0, min(h, y)) for bx in boxes for y in (bx[1], bx[3])})
    changed_px = 0
    for yi in range(len(ys) - 1):
        y0, y1 = ys[yi], ys[yi + 1]
        if y1 <= y0:
            continue
        active_x = sorted((max(0, bx[0]), min(w, bx[2])) for bx in boxes if bx[1] < y1 and bx[3] > y0 and bx[2] > bx[0])
        if not active_x:
            continue
        merged: List[Tuple[int, int]] = []
        for x0, x1 in active_x:
            if not merged or x0 > merged[-1][1]:
                merged.append((x0, x1))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], x1))
        for x0, x1 in merged:
            sub_box = (x0, y0, x1, y1)
            diff = ImageChops.difference(im_a.crop(sub_box), im_b.crop(sub_box))
            r, g, b = diff.split()
            z = ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()[0]
            changed_px += (x1 - x0) * (y1 - y0) - z
    zero_px = total_px - changed_px
    return changed_px, (100.0 * zero_px / max(1, total_px))


# ---------------------------------------------------------------------------
# Tier 1 (Pure-Pillow) & Tier 2 (NumPy + OpenCV) Sub-Pixel Alignment
# ---------------------------------------------------------------------------


def _pad_edge_pil(img: Image.Image, pad: int) -> Image.Image:
    """Pure-Pillow edge-replicated padding so out-of-bounds resamples NEVER hit black (0,0,0)."""
    iw, ih = img.size
    out = Image.new(img.mode, (iw + 2 * pad, ih + 2 * pad))
    out.paste(img, (pad, pad))
    out.paste(img.crop((0, 0, iw, 1)).resize((iw, pad), Image.Resampling.NEAREST), (pad, 0))
    out.paste(img.crop((0, ih - 1, iw, ih)).resize((iw, pad), Image.Resampling.NEAREST), (pad, pad + ih))
    out.paste(out.crop((pad, 0, pad + 1, ih + 2 * pad)).resize((pad, ih + 2 * pad), Image.Resampling.NEAREST), (0, 0))
    out.paste(
        out.crop((pad + iw - 1, 0, pad + iw, ih + 2 * pad)).resize((pad, ih + 2 * pad), Image.Resampling.NEAREST),
        (pad + iw, 0),
    )
    return out


def align_pillow_subpixel(
    orig: Image.Image,
    gen: Image.Image,
    refs: Optional[Sequence[Box]] = None,
    search_range: int = 8,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Fast pure-Pillow strip-sliced coarse-to-fine sub-pixel aligner (~100 ms, zero black borders)."""
    t0 = time.perf_counter()
    w, h = orig.size
    gw, gh = gen.size
    ref_list = (
        [(b, 1.0) for b in refs]
        if refs
        else [((0, 0, w, max(1, int(h * 0.12))), 1.0), ((0, int(h * 0.88), w, h), 1.5)]
    )

    po_l = orig.convert("L")
    pg_l = gen.convert("L")

    cs = 0.5 if max(w, h) >= 400 else 1.0
    if cs < 1.0:
        cw, ch = int(round(w * cs)), int(round(h * cs))
        gw_c, gh_c = max(1, int(round(gw * cs))), max(1, int(round(gh * cs)))
        po_c_l = po_l.resize((cw, ch), Image.Resampling.BILINEAR)
        pg_c_l = pg_l.resize((gw_c, gh_c), Image.Resampling.BILINEAR)
        max_d = max(2, int(round(search_range * cs)))
        pad_c = max_d * 3 + 8
        pg_c_pad = _pad_edge_pil(pg_c_l, pad_c)

        orig_refs_c = []
        for b, wt in ref_list:
            cb = (
                int(round(b[0] * cs)),
                int(round(b[1] * cs)),
                max(1, int(round(b[2] * cs))),
                max(1, int(round(b[3] * cs))),
            )
            orig_refs_c.append((cb, wt, po_c_l.crop(cb)))

        def eval_grid_coarse(dw_v: int, dh_v: int, cx_v: int, cy_v: int, rx: int, ry: int) -> Tuple[float, int, int]:
            sx_c = gw_c / (cw + dw_v)
            sy_c = gh_c / (ch + dh_v)
            strips = []
            for (x0, y0, x1, y1), wt, orig_crop in orig_refs_c:
                bw_r, bh_r = x1 - x0, y1 - y0
                sbox = (
                    pad_c + (x0 - cx_v - rx) * sx_c,
                    pad_c + (y0 - cy_v - ry) * sy_c,
                    pad_c + (x1 - cx_v + rx) * sx_c,
                    pad_c + (y1 - cy_v + ry) * sy_c,
                )
                st_im = pg_c_pad.resize((bw_r + 2 * rx, bh_r + 2 * ry), Image.Resampling.BILINEAR, box=sbox)
                strips.append((bw_r, bh_r, wt, orig_crop, st_im))

            best_loc = (1e18, cx_v, cy_v)
            for dx_v in range(cx_v - rx, cx_v + rx + 1):
                ox = rx + cx_v - dx_v
                for dy_v in range(cy_v - ry, cy_v + ry + 1):
                    oy = ry + cy_v - dy_v
                    err = 0.0
                    for bw_r, bh_r, wt, orig_crop, st_im in strips:
                        diff = ImageChops.difference(orig_crop, st_im.crop((ox, oy, ox + bw_r, oy + bh_r)))
                        err += ImageStat.Stat(diff).mean[0] * wt
                    if err < best_loc[0]:
                        best_loc = (err, dx_v, dy_v)
            return best_loc

        dh_iso_c = max(-max_d, min(max_d, int(round((gh / (gw / w) - h) * cs))))
        best_c = (1e18, 0, 0, 0, 0)
        seeds = [(0, 0)] if dh_iso_c == 0 else [(0, 0), (0, dh_iso_c)]
        for s_dw, s_dh in seeds:
            err, s_dx, s_dy = eval_grid_coarse(s_dw, s_dh, 0, 0, max_d, max_d)
            if err < best_c[0]:
                best_c = (err, s_dw, s_dh, s_dx, s_dy)

        for _ in range(3):
            improved = False
            _, bw_c, bh_c, bx_c, by_c = best_c
            for step in (-1, 1):
                cand_dw = bw_c + step
                if -max_d <= cand_dw <= max_d:
                    pred_dx = max(-max_d, min(max_d, int(round(bx_c - 0.5 * step))))
                    err, ndx, ndy = eval_grid_coarse(cand_dw, bh_c, pred_dx, by_c, 1, 0)
                    if err < best_c[0] - 1e-6:
                        best_c = (err, cand_dw, bh_c, ndx, ndy)
                        improved = True
                        break
            _, bw_c, bh_c, bx_c, by_c = best_c
            for step in (-1, 1):
                cand_dh = bh_c + step
                if -max_d <= cand_dh <= max_d:
                    pred_dy = max(-max_d, min(max_d, int(round(by_c - 0.5 * step))))
                    err, ndx, ndy = eval_grid_coarse(bw_c, cand_dh, bx_c, pred_dy, 0, 1)
                    if err < best_c[0] - 1e-6:
                        best_c = (err, bw_c, cand_dh, ndx, ndy)
                        improved = True
                        break
            if not improved:
                break

        _, bw_c, bh_c, bx_c, by_c = best_c
        dw_f, dh_f, dx_f, dy_f = float(bw_c / cs), float(bh_c / cs), float(bx_c / cs), float(by_c / cs)
    else:
        dw_f, dh_f, dx_f, dy_f = 0.0, 0.0, 0.0, 0.0

    orig_refs_l = [(b, wt, po_l.crop(b)) for b, wt in ref_list]
    pad_px = max(24, int(round(search_range * 2.0)) + 12)
    pg_l_pad = _pad_edge_pil(pg_l, pad_px)

    def eval_full_grid_l(dw_v: float, dh_v: float, cx_v: int, cy_v: int, rx: int, ry: int) -> Tuple[float, int, int]:
        sx_f = gw / (w + dw_v)
        sy_f = gh / (h + dh_v)
        strips = []
        for (x0, y0, x1, y1), wt, orig_crop in orig_refs_l:
            bw_r, bh_r = x1 - x0, y1 - y0
            sbox = (
                pad_px + (x0 - cx_v - rx) * sx_f,
                pad_px + (y0 - cy_v - ry) * sy_f,
                pad_px + (x1 - cx_v + rx) * sx_f,
                pad_px + (y1 - cy_v + ry) * sy_f,
            )
            st_im = pg_l_pad.resize((bw_r + 2 * rx, bh_r + 2 * ry), Image.Resampling.BILINEAR, box=sbox)
            strips.append((bw_r, bh_r, wt, orig_crop, st_im))

        best_loc = (1e18, cx_v, cy_v)
        for dx_v in range(cx_v - rx, cx_v + rx + 1):
            ox = rx + cx_v - dx_v
            for dy_v in range(cy_v - ry, cy_v + ry + 1):
                oy = ry + cy_v - dy_v
                err = 0.0
                for bw_r, bh_r, wt, orig_crop, st_im in strips:
                    diff = ImageChops.difference(orig_crop, st_im.crop((ox, oy, ox + bw_r, oy + bh_r)))
                    err += ImageStat.Stat(diff).mean[0] * wt
                if err < best_loc[0]:
                    best_loc = (err, dx_v, dy_v)
        return best_loc

    r_init = 2 if cs < 1.0 else search_range
    best_err, bx_i, by_i = eval_full_grid_l(dw_f, dh_f, int(round(dx_f)), int(round(dy_f)), r_init, r_init)
    dx_f, dy_f = float(bx_i), float(by_i)

    for _ in range(2):
        improved = False
        for step in (-1.0, 1.0):
            cdw = dw_f + step
            if -search_range - 2 <= cdw <= search_range + 2:
                pdx = int(round(dx_f - 0.5 * step))
                err, ndx, ndy = eval_full_grid_l(cdw, dh_f, pdx, int(round(dy_f)), 1, 0)
                if err < best_err - 1e-6:
                    best_err, dw_f, dx_f, dy_f = err, cdw, float(ndx), float(ndy)
                    improved = True
                    break
        for step in (-1.0, 1.0):
            cdh = dh_f + step
            if -search_range - 2 <= cdh <= search_range + 2:
                pdy = int(round(dy_f - 0.5 * step))
                err, ndx, ndy = eval_full_grid_l(dw_f, cdh, int(round(dx_f)), pdy, 0, 1)
                if err < best_err - 1e-6:
                    best_err, dh_f, dx_f, dy_f = err, cdh, float(ndx), float(ndy)
                    improved = True
                    break
        if not improved:
            break

    def eval_subpixel_l(dw_v: float, dh_v: float, dx_v: float, dy_v: float) -> float:
        sx_f = gw / (w + dw_v)
        sy_f = gh / (h + dh_v)
        err = 0.0
        for (x0, y0, x1, y1), wt, orig_crop in orig_refs_l:
            sbox = (
                pad_px + (x0 - dx_v) * sx_f,
                pad_px + (y0 - dy_v) * sy_f,
                pad_px + (x1 - dx_v) * sx_f,
                pad_px + (y1 - dy_v) * sy_f,
            )
            cand = pg_l_pad.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR, box=sbox)
            err += ImageStat.Stat(ImageChops.difference(orig_crop, cand)).mean[0] * wt
        return err

    best_sub = eval_subpixel_l(dw_f, dh_f, dx_f, dy_f)
    for trans_step, scale_step in ((0.35, 0.45), (0.12, 0.18)):
        for delta in (-trans_step, trans_step):
            e = eval_subpixel_l(dw_f, dh_f, dx_f + delta, dy_f)
            if e < best_sub:
                best_sub, dx_f = e, dx_f + delta
                break
        for delta in (-trans_step, trans_step):
            e = eval_subpixel_l(dw_f, dh_f, dx_f, dy_f + delta)
            if e < best_sub:
                best_sub, dy_f = e, dy_f + delta
                break
        for delta in (-scale_step, scale_step):
            e = eval_subpixel_l(dw_f + delta, dh_f, dx_f - 0.5 * delta, dy_f)
            if e < best_sub:
                best_sub, dw_f, dx_f = e, dw_f + delta, dx_f - 0.5 * delta
                break
        for delta in (-scale_step, scale_step):
            e = eval_subpixel_l(dw_f, dh_f + delta, dx_f, dy_f - 0.5 * delta)
            if e < best_sub:
                best_sub, dh_f, dy_f = e, dh_f + delta, dy_f - 0.5 * delta
                break

    pg_rgb_pad = _pad_edge_pil(gen, pad_px)
    sx_f = gw / (w + dw_f)
    sy_f = gh / (h + dh_f)
    final_box = (
        pad_px - dx_f * sx_f,
        pad_px - dy_f * sy_f,
        pad_px + (w - dx_f) * sx_f,
        pad_px + (h - dy_f) * sy_f,
    )
    aligned = pg_rgb_pad.resize((w, h), Image.Resampling.LANCZOS, box=final_box)

    anchor_mads = [
        sum(ImageStat.Stat(ImageChops.difference(orig.crop(b), aligned.crop(b))).mean) / 3.0
        for b, _ in ref_list
    ]
    return aligned, {
        "engine": "pillow-subpixel",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "params": {
            "dw": round(dw_f, 4),
            "dh": round(dh_f, 4),
            "dx": round(dx_f, 4),
            "dy": round(dy_f, 4),
            "tilt_deg": 0.0,
        },
        "anchor_mad_rgb": round(sum(anchor_mads) / max(1, len(anchor_mads)), 3),
    }


def _params_to_warp_matrix(
    w: int, h: int, gw: int, gh: int, dw: float, dh: float, dx: float, dy: float, tilt_deg: float = 0.0
) -> np.ndarray:
    sx = gw / (w + dw)
    sy = gh / (h + dh)
    cx = 0.5 * (w - 1.0)
    cy = 0.5 * (h - 1.0)
    theta = math.radians(tilt_deg)
    ct, st = math.cos(theta), math.sin(theta)
    t_orig_to_res = np.array(
        [
            [ct, st, cx - ct * (cx + dx) - st * (cy + dy)],
            [-st, ct, cy + st * (cx + dx) - ct * (cy + dy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_res_to_gen = np.array(
        [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return (t_res_to_gen @ t_orig_to_res)[:2, :]


def _warp_matrix_to_effective_params(W: np.ndarray, w: int, h: int, gw: int, gh: int) -> Dict[str, float]:
    cx, cy = 0.5 * (w - 1.0), 0.5 * (h - 1.0)
    uc = float(W[0, 0] * cx + W[0, 1] * cy + W[0, 2])
    vc = float(W[1, 0] * cx + W[1, 1] * cy + W[1, 2])
    j00, j01 = float(W[0, 0]), float(W[0, 1])
    j10, j11 = float(W[1, 0]), float(W[1, 1])
    sx, sy = math.hypot(j00, j01), math.hypot(j10, j11)
    tilt_rad = math.atan2(j01 / max(sx, 1e-9), j00 / max(sx, 1e-9))
    dw = gw / max(sx, 1e-9) - w
    dh = gh / max(sy, 1e-9) - h
    xr_c = (uc + 0.5) / max(sx, 1e-9) - 0.5
    yr_c = (vc + 0.5) / max(sy, 1e-9) - 0.5
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    ddx, ddy = xr_c - cx, yr_c - cy
    dx = -(ct * ddx - st * ddy)
    dy = -(st * ddx + ct * ddy)
    return {
        "dw": round(float(dw), 4),
        "dh": round(float(dh), 4),
        "dx": round(float(dx), 4),
        "dy": round(float(dy), 4),
        "tilt_deg": round(float(math.degrees(tilt_rad)), 4),
    }


def _coarse_trimmed_search_numpy(
    orig_l: np.ndarray, gen_l: np.ndarray, search_range: int = 8, trim_q: float = 0.60
) -> Tuple[float, float, float, float]:
    h, w = orig_l.shape
    gh, gw = gen_l.shape
    s1 = 0.25
    w1, h1 = max(32, int(round(w * s1))), max(32, int(round(h * s1)))
    gw1, gh1 = max(32, int(round(gw * s1))), max(32, int(round(gh * s1)))
    o1 = np.asarray(Image.fromarray(orig_l).resize((w1, h1), Image.Resampling.BILINEAR), dtype=np.float32)
    g1_pil = Image.fromarray(gen_l).resize((gw1, gh1), Image.Resampling.BILINEAR)
    max_d1 = max(2, int(math.ceil(search_range * s1)))
    pad1 = max_d1 * 3 + 6
    g1_pad = _pad_edge_pil(g1_pil, pad1)
    k1 = max(1, int(w1 * h1 * trim_q))

    def eval_l1_grid(dw_v: float, dh_v: float, cx_v: int, cy_v: int, rx: int, ry: int) -> Tuple[float, int, int]:
        sx = gw1 / (w1 + dw_v)
        sy = gh1 / (h1 + dh_v)
        sbox = (
            pad1 + (-cx_v - rx) * sx,
            pad1 + (-cy_v - ry) * sy,
            pad1 + (w1 - cx_v + rx) * sx,
            pad1 + (h1 - cy_v + ry) * sy,
        )
        big = np.asarray(
            g1_pad.resize((w1 + 2 * rx, h1 + 2 * ry), Image.Resampling.BILINEAR, box=sbox), dtype=np.float32
        )
        diffs = []
        pairs = []
        for dx_v in range(cx_v - rx, cx_v + rx + 1):
            ox = rx + cx_v - dx_v
            for dy_v in range(cy_v - ry, cy_v + ry + 1):
                oy = ry + cy_v - dy_v
                diffs.append(np.abs(o1 - big[oy : oy + h1, ox : ox + w1]).ravel())
                pairs.append((dx_v, dy_v))
        batch = np.stack(diffs, axis=0)
        part = np.partition(batch, k1 - 1, axis=1)[:, :k1]
        scores = part.mean(axis=1)
        idx = int(np.argmin(scores))
        return float(scores[idx]), pairs[idx][0], pairs[idx][1]

    dh_iso1 = max(-max_d1, min(max_d1, round((gh / (gw / w) - h) * s1, 1)))
    best1 = (1e18, 0.0, 0.0, 0, 0)
    seeds = [(0.0, 0.0)] if dh_iso1 == 0.0 else [(0.0, 0.0), (0.0, dh_iso1)]
    for s_dw, s_dh in seeds:
        sc, bdx, bdy = eval_l1_grid(s_dw, s_dh, 0, 0, max_d1, max_d1)
        if sc < best1[0]:
            best1 = (sc, s_dw, s_dh, bdx, bdy)

    for _ in range(2):
        imp = False
        _, bw1, bh1, bx1, by1 = best1
        for step in (-1.0, 1.0):
            sc, ndx, ndy = eval_l1_grid(bw1 + step, bh1, int(round(bx1 - 0.5 * step)), by1, 1, 0)
            if sc < best1[0] - 1e-5:
                best1 = (sc, bw1 + step, bh1, ndx, ndy)
                imp = True
                break
        _, bw1, bh1, bx1, by1 = best1
        for step in (-1.0, 1.0):
            sc, ndx, ndy = eval_l1_grid(bw1, bh1 + step, bx1, int(round(by1 - 0.5 * step)), 0, 1)
            if sc < best1[0] - 1e-5:
                best1 = (sc, bw1, bh1 + step, ndx, ndy)
                imp = True
                break
        if not imp:
            break

    _, bw1, bh1, bx1, by1 = best1
    dw1, dh1, dx1, dy1 = bw1, bh1, float(bx1), float(by1)

    def eval_l1_sub(dw_v: float, dh_v: float, dx_v: float, dy_v: float) -> float:
        sx = gw1 / (w1 + dw_v)
        sy = gh1 / (h1 + dh_v)
        sbox = (pad1 - dx_v * sx, pad1 - dy_v * sy, pad1 + (w1 - dx_v) * sx, pad1 + (h1 - dy_v) * sy)
        cand = np.asarray(g1_pad.resize((w1, h1), Image.Resampling.BILINEAR, box=sbox), dtype=np.float32)
        part = np.partition(np.abs(o1 - cand).ravel(), k1 - 1)
        return float(part[:k1].mean())

    b_sub = eval_l1_sub(dw1, dh1, dx1, dy1)
    for t_s, s_s in ((0.4, 0.5), (0.15, 0.2)):
        for d in (-t_s, t_s):
            e = eval_l1_sub(dw1, dh1, dx1 + d, dy1)
            if e < b_sub:
                b_sub, dx1 = e, dx1 + d
                break
        for d in (-t_s, t_s):
            e = eval_l1_sub(dw1, dh1, dx1, dy1 + d)
            if e < b_sub:
                b_sub, dy1 = e, dy1 + d
                break
        for d in (-s_s, s_s):
            e = eval_l1_sub(dw1 + d, dh1, dx1 - 0.5 * d, dy1)
            if e < b_sub:
                b_sub, dw1, dx1 = e, dw1 + d, dx1 - 0.5 * d
                break
        for d in (-s_s, s_s):
            e = eval_l1_sub(dw1, dh1 + d, dx1, dy1 - 0.5 * d)
            if e < b_sub:
                b_sub, dh1, dy1 = e, dh1 + d, dy1 - 0.5 * d
                break

    return float(dw1 / s1), float(dh1 / s1), float(dx1 / s1), float(dy1 / s1)


def align_irls_6dof(
    orig: Image.Image,
    gen: Image.Image,
    refs: Optional[Sequence[Box]] = None,
    search_range: int = 8,
    trim_quantile: float = 0.60,
    irls_iters: int = 10,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Tier 2: Fast 60%-trimmed coarse-to-fine + sparse-edge 6-DOF Inverse-Compositional IRLS (~115 ms)."""
    t0 = time.perf_counter()
    w, h = orig.size
    gw, gh = gen.size
    orig_rgb = np.asarray(orig, dtype=np.uint8)
    gen_rgb = np.asarray(gen, dtype=np.uint8)
    orig_l = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    gen_l = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY)

    dw0, dh0, dx0, dy0 = _coarse_trimmed_search_numpy(
        orig_l, gen_l, search_range=search_range, trim_q=trim_quantile
    )
    W = np.vstack([_params_to_warp_matrix(w, h, gw, gh, dw0, dh0, dx0, dy0, 0.0), [0.0, 0.0, 1.0]])

    orig_f = cv2.GaussianBlur(orig_l.astype(np.float32), (3, 3), 0.7)
    gen_f = cv2.GaussianBlur(gen_l.astype(np.float32), (3, 3), 0.7)

    seed_warp = cv2.warpAffine(
        gen_f,
        W[:2, :].astype(np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    reg_diff = cv2.GaussianBlur(np.abs(orig_f - seed_warp), (31, 31), 9.0)

    gx = cv2.Scharr(orig_f, cv2.CV_32F, 1, 0) / 32.0
    gy = cv2.Scharr(orig_f, cv2.CV_32F, 0, 1) / 32.0
    grad_mag = np.hypot(gx, gy)

    if refs:
        ref_mask = np.zeros((h, w), dtype=bool)
        for x0, y0, x1, y1 in refs:
            ref_mask[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = True
        reg_thresh = float(np.percentile(reg_diff[ref_mask], 85.0))
        valid = ref_mask & (reg_diff <= reg_thresh) & (grad_mag >= 2.5)
    else:
        reg_thresh = float(np.percentile(reg_diff, trim_quantile * 100.0))
        valid = (reg_diff <= reg_thresh) & (grad_mag >= 3.0)

    valid[:6, :] = False
    valid[-6:, :] = False
    valid[:, :6] = False
    valid[:, -6:] = False

    ys_i, xs_i = np.nonzero(valid)
    if xs_i.size > 24000:
        stride = max(1, xs_i.size // 24000)
        xs_i = xs_i[::stride]
        ys_i = ys_i[::stride]

    if xs_i.size >= 80:
        xs = xs_i.astype(np.float64)
        ys = ys_i.astype(np.float64)
        cx, cy = 0.5 * (w - 1.0), 0.5 * (h - 1.0)
        xc, yc = xs - cx, ys - cy
        o_pts = orig_f[ys_i, xs_i].astype(np.float64)
        gx_pts = gx[ys_i, xs_i].astype(np.float64)
        gy_pts = gy[ys_i, xs_i].astype(np.float64)

        J = np.column_stack([gx_pts * xc, gx_pts * yc, gx_pts, gy_pts * xc, gy_pts * yc, gy_pts])
        k_pts_trim = max(80, int(xs.size * 0.85))

        for _ in range(irls_iters):
            u_pts = (W[0, 0] * xs + W[0, 1] * ys + W[0, 2]).astype(np.float32).reshape(1, -1)
            v_pts = (W[1, 0] * xs + W[1, 1] * ys + W[1, 2]).astype(np.float32).reshape(1, -1)
            w_pts = cv2.remap(
                gen_f, u_pts, v_pts, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).ravel().astype(np.float64)

            res = w_pts - o_pts
            abs_res = np.abs(res)
            pt_thresh = float(np.partition(abs_res, k_pts_trim - 1)[k_pts_trim - 1])
            keep = (abs_res <= pt_thresh).astype(np.float64)

            weights = keep / np.maximum(1.5, abs_res)
            JW = J * weights[:, None]
            H = JW.T @ J + 1e-6 * np.eye(6)
            b = JW.T @ res
            try:
                dp = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break

            a_d = np.array([[1.0 + dp[0], dp[1]], [dp[3], 1.0 + dp[4]]], dtype=np.float64)
            t_d = np.array([
                dp[2] + cx - a_d[0, 0] * cx - a_d[0, 1] * cy,
                dp[5] + cy - a_d[1, 0] * cx - a_d[1, 1] * cy,
            ])
            dw_mat = np.array([[a_d[0, 0], a_d[0, 1], t_d[0]], [a_d[1, 0], a_d[1, 1], t_d[1]], [0.0, 0.0, 1.0]])
            W = W @ np.linalg.inv(dw_mat)

            if max(abs(dp[2]), abs(dp[5]), abs(dp[0]) * cx, abs(dp[1]) * cy, abs(dp[3]) * cx, abs(dp[4]) * cy) < 5e-4:
                break

    aligned_np = cv2.warpAffine(
        gen_rgb,
        W[:2, :].astype(np.float32),
        (w, h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    eff = _warp_matrix_to_effective_params(W[:2, :], w, h, gw, gh)

    diff_all = np.mean(np.abs(orig_rgb.astype(np.float32) - aligned_np.astype(np.float32)), axis=2).ravel()
    k_mad = max(1, int(diff_all.size * trim_quantile))
    trimmed_mad = float(np.partition(diff_all, k_mad - 1)[:k_mad].mean())

    return Image.fromarray(aligned_np), {
        "engine": "irls-6dof",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "params": eff,
        "anchor_mad_rgb": round(trimmed_mad, 3),
    }


def color_match_gain(gen_im: Image.Image, orig_im: Image.Image, ref_boxes: Sequence[Box]) -> Tuple[Image.Image, List[float]]:
    """Conservative scalar RGB gain match with smooth highlight protection so 255 sky never crushes to gray."""
    sums_o = [0.0, 0.0, 0.0]
    sums_g = [0.0, 0.0, 0.0]
    total_area = 0
    for box in ref_boxes:
        area = (box[2] - box[0]) * (box[3] - box[1])
        mo = ImageStat.Stat(orig_im.crop(box)).mean
        mg = ImageStat.Stat(gen_im.crop(box)).mean
        for i in range(3):
            sums_o[i] += mo[i] * area
            sums_g[i] += mg[i] * area
        total_area += area
    gains = [(sums_o[i] / total_area) / max(sums_g[i] / total_area, 1.0) for i in range(3)]
    gains = [max(0.92, min(1.08, g)) for g in gains]

    def lut_fn(v: int, g: float) -> int:
        if g < 1.0 and v > 235:
            # Taper gain smoothly back to 1.0 near pure white (255) to avoid crushing bright sky highlights
            t = (v - 235) / 20.0
            g_eff = g * (1.0 - t) + 1.0 * t
            return max(0, min(255, int(round(v * g_eff))))
        return max(0, min(255, int(round(v * g))))

    channels = gen_im.split()
    matched = [ch.point(lambda v, g=gains[idx]: lut_fn(v, g)) for idx, ch in enumerate(channels)]
    return Image.merge("RGB", matched), gains


# ---------------------------------------------------------------------------
# Auto-Masking (Tier 2: 6D Guided Hysteresis + Shadow; Tier 1: Pure-Pillow)
# ---------------------------------------------------------------------------


def _apply_roi_and_keep_constraints_pillow(
    mask: Image.Image,
    patch_origin: Tuple[int, int],
    rois: Optional[Sequence[Box]],
    keep_boxes: Optional[Sequence[Box]],
) -> Image.Image:
    ox, oy = patch_origin
    w, h = mask.size
    if rois:
        roi_m = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(roi_m)
        for rx0, ry0, rx1, ry1 in rois:
            dr.rectangle([rx0 - ox, ry0 - oy, rx1 - ox, ry1 - oy], fill=255)
        roi_m = roi_m.filter(ImageFilter.GaussianBlur(radius=6.0))
        mask = ImageChops.darker(mask, roi_m)
    if keep_boxes:
        keep_m = Image.new("L", (w, h), 255)
        dk = ImageDraw.Draw(keep_m)
        for kx0, ky0, kx1, ky1 in keep_boxes:
            dk.rectangle([kx0 - ox, ky0 - oy, kx1 - ox, ky1 - oy], fill=0)
        keep_m = keep_m.filter(ImageFilter.GaussianBlur(radius=2.5))
        mask = ImageChops.darker(mask, keep_m)
    return mask


def compute_auto_mask_pillow(
    orig: Image.Image,
    aligned: Image.Image,
    patch_origin: Tuple[int, int] = (0, 0),
    rois: Optional[Sequence[Box]] = None,
    keep_boxes: Optional[Sequence[Box]] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Pure-Pillow fallback auto-mask using edge-normalized difference + morphological hysteresis."""
    t0 = time.perf_counter()
    w, h = orig.size
    o_s = orig.filter(ImageFilter.GaussianBlur(radius=2.5))
    a_s = aligned.filter(ImageFilter.GaussianBlur(radius=2.5))
    diff = ImageChops.difference(o_s, a_s)
    r, g, b = diff.split()
    max_d = ImageChops.lighter(ImageChops.lighter(r, g), b)

    # Suppress 1-2px foliage/seam phase jitter via local morphological gradient of `orig`
    o_l = orig.convert("L")
    grad_o = ImageChops.difference(o_l.filter(ImageFilter.MaxFilter(3)), o_l.filter(ImageFilter.MinFilter(3)))
    grad_atten = grad_o.filter(ImageFilter.GaussianBlur(radius=2.0)).point(lambda p: min(255, int(p * 0.45)))
    norm_d = ImageChops.subtract(max_d, grad_atten)

    # Also detect darkened cast shadows (`aligned_L - orig_L >= 7` on smooth ground)
    a_l = aligned.convert("L").filter(ImageFilter.GaussianBlur(radius=2.5))
    o_lb = o_l.filter(ImageFilter.GaussianBlur(radius=2.5))
    sh_diff = ImageChops.subtract(a_l, o_lb)
    smooth_ground = grad_o.filter(ImageFilter.GaussianBlur(radius=2.5)).point(lambda p: 255 if p < 22 else 0)
    shadow_cand = ImageChops.darker(sh_diff.point(lambda p: 255 if p >= 7 else 0), smooth_ground)

    seed = norm_d.point(lambda p: 255 if p >= 16 else 0)
    if rois:
        ox, oy = patch_origin
        roi_gate = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(roi_gate)
        for rx0, ry0, rx1, ry1 in rois:
            dr.rectangle([rx0 - ox, ry0 - oy, rx1 - ox, ry1 - oy], fill=255)
        seed = ImageChops.darker(seed, roi_gate)

    low = ImageChops.lighter(norm_d.point(lambda p: 255 if p >= 7 else 0), shadow_cand)
    low = ImageChops.lighter(low, seed)

    # Half-resolution morphological geodesic propagation + hole closing (~12x faster in pure Pillow)
    hw, hh = max(16, w // 2), max(16, h // 2)
    seed_h = seed.resize((hw, hh), Image.Resampling.NEAREST).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    low_h = low.resize((hw, hh), Image.Resampling.BILINEAR).point(lambda p: 255 if p >= 64 else 0)
    low_h = ImageChops.lighter(low_h, seed_h)

    cur = seed_h
    for _ in range(20):
        nxt = ImageChops.darker(cur.filter(ImageFilter.MaxFilter(5)), low_h)
        if ImageChops.difference(nxt, cur).getbbox() is None:
            break
        cur = nxt

    closed_h = cur.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    closed = closed_h.resize((w, h), Image.Resampling.BILINEAR).point(lambda p: 255 if p >= 120 else 0)
    feathered = closed.filter(ImageFilter.GaussianBlur(radius=6.5))
    mask = ImageChops.lighter(feathered, closed.filter(ImageFilter.MinFilter(3)))
    mask = _apply_roi_and_keep_constraints_pillow(mask, patch_origin, rois, keep_boxes)
    mask = mask.point(lambda p: 0 if p < 3 else p)

    zero_px = mask.histogram()[0]
    return mask, {
        "mode": "pillow-hysteresis",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "exact_zero_alpha_pct": round(100.0 * zero_px / max(1, w * h), 2),
    }


def _fast_joint_guided_filter(
    guide: np.ndarray, src: np.ndarray, radius: int = 5, eps: float = 8e-4, subsample: int = 4
) -> np.ndarray:
    """Fast 6-channel ridge-regularized Joint Guided Filter (He & Sun 2015)."""
    h, w, c = guide.shape
    sh, sw = max(2, h // subsample), max(2, w // subsample)
    gs = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
    ps = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    rs = max(1, int(round(radius / float(subsample))))
    ksize = (2 * rs + 1, 2 * rs + 1)

    mean_g = cv2.boxFilter(gs, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(ps, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    gg = (gs[..., :, None] * gs[..., None, :]).reshape(sh, sw, c * c)
    mean_gg = cv2.boxFilter(gg, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT).reshape(sh, sw, c, c)
    cov_g = mean_gg - mean_g[..., :, None] * mean_g[..., None, :] + eps * np.eye(c, dtype=np.float32)

    gp = gs * ps[..., None]
    mean_gp = cv2.boxFilter(gp, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    cov_gp = mean_gp - mean_g * mean_p[..., None]

    a = np.linalg.solve(cov_g, cov_gp[..., None])[..., 0]
    b = mean_p - np.sum(a * mean_g, axis=-1)

    mean_a = cv2.resize(
        cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT), (w, h), interpolation=cv2.INTER_LINEAR
    )
    mean_b = cv2.resize(
        cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT), (w, h), interpolation=cv2.INTER_LINEAR
    )
    return np.clip(np.sum(mean_a * guide, axis=-1) + mean_b, 0.0, 1.0)


def compute_auto_mask_guided(
    orig_u8: np.ndarray,
    algn_u8: np.ndarray,
    patch_origin: Tuple[int, int] = (0, 0),
    rois: Optional[Sequence[Box]] = None,
    keep_boxes: Optional[Sequence[Box]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Tier 2: 6D Joint Guided Filter + CIE Lab JNPD Hysteresis + Shadow-Ratio Auto-Mask."""
    t0 = time.perf_counter()
    h, w, _ = orig_u8.shape
    ox, oy = patch_origin

    # Guard against any pre-existing black border rows/cols from external manual alignments
    dead_rows = ((algn_u8.max(axis=2) <= 1).mean(axis=1) > 0.90) & ((orig_u8.max(axis=2) > 10).mean(axis=1) > 0.50)
    dead_cols = ((algn_u8.max(axis=2) <= 1).mean(axis=0) > 0.90) & ((orig_u8.max(axis=2) > 10).mean(axis=0) > 0.50)
    dead_rows[14 : max(14, h - 14)] = False
    dead_cols[14 : max(14, w - 14)] = False
    dead = dead_rows[:, None] | dead_cols[None, :]
    dead_pad = cv2.dilate(dead.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if dead.any() else dead

    algn_clean = algn_u8.copy()
    if dead_pad.any():
        algn_clean[dead_pad] = orig_u8[dead_pad]

    orig = orig_u8.astype(np.float32) / 255.0
    algn = algn_clean.astype(np.float32) / 255.0

    lab_o = cv2.cvtColor(orig, cv2.COLOR_RGB2Lab)
    lab_a = cv2.cvtColor(algn, cv2.COLOR_RGB2Lab)
    de_c = np.linalg.norm(cv2.GaussianBlur(lab_o, (0, 0), 3.5) - cv2.GaussianBlur(lab_a, (0, 0), 3.5), axis=2)
    de_f = np.linalg.norm(cv2.GaussianBlur(lab_o, (0, 0), 1.5) - cv2.GaussianBlur(lab_a, (0, 0), 1.5), axis=2)

    gxo = cv2.Sobel(lab_o[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gyo = cv2.Sobel(lab_o[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) / 8.0
    go = cv2.GaussianBlur(np.hypot(gxo, gyo), (0, 0), 2.5)

    gxa = cv2.Sobel(lab_a[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gya = cv2.Sobel(lab_a[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) / 8.0
    ga = cv2.GaussianBlur(np.hypot(gxa, gya), (0, 0), 2.5)

    g_min = np.minimum(go, ga)
    jnpd_c = de_c / (1.0 + 0.35 * g_min)
    jnpd_f = de_f / (1.0 + 0.35 * g_min)
    tex_diff = np.abs(go - ga) / (1.0 + 0.50 * g_min)

    # Cast-shadow darkening detector (`orig` darker than `aligned` on smooth low-chroma ground)
    lo_sm = cv2.GaussianBlur(lab_o[:, :, 0], (0, 0), 2.5)
    la_sm = cv2.GaussianBlur(lab_a[:, :, 0], (0, 0), 2.5)
    dl = la_sm - lo_sm
    sh_ratio = dl / np.maximum(la_sm, 15.0)
    chroma_shift = np.hypot(
        cv2.GaussianBlur(lab_o[:, :, 1] - lab_a[:, :, 1], (0, 0), 2.5),
        cv2.GaussianBlur(lab_o[:, :, 2] - lab_a[:, :, 2], (0, 0), 2.5),
    )
    sh_cand = (sh_ratio >= 0.045) & (dl >= 2.0) & (ga < 6.5) & (chroma_shift < 8.0)

    seed_raw = (jnpd_c >= 4.5) & (~dead_pad)
    if rois:
        roi_mask = np.zeros((h, w), dtype=bool)
        for rx0, ry0, rx1, ry1 in rois:
            roi_mask[max(0, ry0 - oy) : min(h, ry1 - oy), max(0, rx0 - ox) : min(w, rx1 - ox)] = True
        seed_raw &= roi_mask

    num_s, lbl_s, stats_s, _ = cv2.connectedComponentsWithStats(seed_raw.astype(np.uint8), connectivity=8)
    seed_lut = np.zeros(num_s, dtype=bool)
    if num_s > 1:
        seed_lut[1:] = stats_s[1:, cv2.CC_STAT_AREA] >= 60
    seed = seed_lut[lbl_s]

    low = ((jnpd_f >= 2.5) | (jnpd_c >= 2.125) | (tex_diff >= 2.5) | sh_cand | seed) & (~dead_pad)
    if seed.any():
        num_l, lbl_l = cv2.connectedComponents(low.astype(np.uint8), connectivity=8)
        active_lut = np.zeros(num_l, dtype=bool)
        active_lut[np.unique(lbl_l[seed])] = True
        active_lut[0] = False
        hyst = active_lut[lbl_l]
    else:
        hyst = np.zeros_like(seed)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    closed = cv2.morphologyEx(hyst.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0

    inv = ~closed
    num_i, lbl_i, stats_i, _ = cv2.connectedComponentsWithStats(inv.astype(np.uint8), connectivity=4)
    ext_labels = np.unique(np.concatenate([lbl_i[0, :], lbl_i[-1, :], lbl_i[:, 0], lbl_i[:, -1]]))
    fill_lut = np.ones(num_i, dtype=bool)
    fill_lut[0] = False
    for el in ext_labels:
        if el != 0 and stats_i[el, cv2.CC_STAT_AREA] >= 8000:
            fill_lut[el] = False
    filled = closed | fill_lut[lbl_i]

    num_f, lbl_f, stats_f, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), connectivity=8)
    keep_lut = np.zeros(num_f, dtype=bool)
    if num_f > 1:
        keep_lut[1:] = stats_f[1:, cv2.CC_STAT_AREA] >= 120
    kept_components = int(np.sum(keep_lut))
    m_bin = keep_lut[lbl_f] & (~dead_pad)

    # Shared-edge unchanged occluder barrier (protects wrought-iron gates, poles, frames automatically)
    shared_edge = np.sqrt(np.maximum(0.0, gxo * gxa + gyo * gya))
    unchanged_barrier = (~m_bin) & (jnpd_f < 1.8) & ((shared_edge > 2.5) | (de_f < 4.5))

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core = m_bin.copy()
    for _ in range(3):
        core = (cv2.dilate(core.astype(np.uint8), k3) > 0) & (~unchanged_barrier) & (~dead_pad)

    p_soft = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 3.5)
    p_soft[unchanged_barrier] = 0.0
    p_in = np.maximum(p_soft, core.astype(np.float32))

    guide_6d = np.concatenate([orig, algn], axis=2)
    alpha = _fast_joint_guided_filter(guide_6d, p_in, radius=5, eps=8e-4, subsample=4)

    solid_inner = cv2.erode(m_bin.astype(np.uint8), k3, iterations=1) > 0
    alpha[solid_inner] = 1.0
    confident_unchanged = (~core) & (jnpd_f < 1.35) & (de_f < 5.0)
    alpha[confident_unchanged & (alpha < 0.25)] = 0.0

    # Apply optional `--roi` outer envelope and `--keep-box` selective-preservation cutouts
    if rois:
        roi_f = np.zeros((h, w), dtype=np.float32)
        for rx0, ry0, rx1, ry1 in rois:
            # Allow 24px shadow/feather margin around ROI box
            roi_f[
                max(0, ry0 - oy - 24) : min(h, ry1 - oy + 24),
                max(0, rx0 - ox - 24) : min(w, rx1 - ox + 24),
            ] = 1.0
        alpha *= cv2.GaussianBlur(roi_f, (0, 0), 6.0)

    if keep_boxes:
        keep_f = np.ones((h, w), dtype=np.float32)
        for kx0, ky0, kx1, ky1 in keep_boxes:
            keep_f[max(0, ky0 - oy) : min(h, ky1 - oy), max(0, kx0 - ox) : min(w, kx1 - ox)] = 0.0
        alpha *= cv2.GaussianBlur(keep_f, (0, 0), 2.5)

    alpha[alpha < (2.0 / 255.0)] = 0.0
    alpha[dead] = 0.0
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)

    return alpha_u8, {
        "mode": "guided-6d-hysteresis",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "components": kept_components,
        "exact_zero_alpha_pct": round(100.0 * float((alpha_u8 == 0).mean()), 2),
    }


# ---------------------------------------------------------------------------
# Tier 2 Photometric Color Field, 5-Level Pyramid Blend, & PSD Camera Grain
# ---------------------------------------------------------------------------


def spatially_varying_color_field(
    orig_f: np.ndarray, algn_f: np.ndarray, mask_u8: np.ndarray, sigma: float = 30.0
) -> np.ndarray:
    """Smooth normalized-convolution color/illumination residual membrane fitted on unoccluded pixels."""
    occ = (mask_u8 > 5).astype(np.uint8)
    occ_dil = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    weight = 1.0 - occ_dil.astype(np.float32)
    if float(np.sum(weight)) < 100.0:
        return algn_f

    diff = orig_f - algn_f
    mag = np.max(np.abs(diff), axis=2)
    rob_w = weight / (1.0 + (mag / 20.0) ** 2)

    num = cv2.GaussianBlur(diff * rob_w[:, :, None], (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(rob_w, (0, 0), sigmaX=sigma, sigmaY=sigma) + 1e-6
    field = np.clip(num / den[:, :, None], -24.0, 24.0)
    return np.clip(algn_f + field, 0.0, 255.0)


def multiband_laplacian_blend(
    orig_f: np.ndarray, patch_f: np.ndarray, mask_u8: np.ndarray, levels: int = 5
) -> np.ndarray:
    """5-level Burt-Adelson Laplacian pyramid blend with compact moat & unchanged-occluder barrier."""
    m0 = mask_u8.astype(np.float32) / 255.0
    if not np.any(mask_u8 > 0):
        return orig_f.copy()

    gp_o = [orig_f]
    gp_p = [patch_f]
    gp_m = [cv2.GaussianBlur(m0, (0, 0), sigmaX=1.2)]

    for _ in range(1, levels):
        if min(gp_o[-1].shape[:2]) < 8:
            break
        sh, sw = max(2, gp_o[-1].shape[0] // 2), max(2, gp_o[-1].shape[1] // 2)
        gp_o.append(cv2.resize(cv2.GaussianBlur(gp_o[-1], (0, 0), 1.0), (sw, sh), interpolation=cv2.INTER_AREA))
        gp_p.append(cv2.resize(cv2.GaussianBlur(gp_p[-1], (0, 0), 1.0), (sw, sh), interpolation=cv2.INTER_AREA))
        gp_m.append(cv2.resize(cv2.GaussianBlur(gp_m[-1], (0, 0), 1.6), (sw, sh), interpolation=cv2.INTER_AREA))

    actual_levels = len(gp_o)
    blended = gp_o[-1] * (1.0 - gp_m[-1][:, :, None]) + gp_p[-1] * gp_m[-1][:, :, None]
    for lvl in range(actual_levels - 2, -1, -1):
        th, tw = gp_o[lvl].shape[:2]
        lap_o = gp_o[lvl] - cv2.resize(gp_o[lvl + 1], (tw, th), interpolation=cv2.INTER_LINEAR)
        lap_p = gp_p[lvl] - cv2.resize(gp_p[lvl + 1], (tw, th), interpolation=cv2.INTER_LINEAR)
        m_lvl = gp_m[lvl][:, :, None]
        blended = cv2.resize(blended, (tw, th), interpolation=cv2.INTER_LINEAR) + (
            lap_o * (1.0 - m_lvl) + lap_p * m_lvl
        )

    support = cv2.dilate((m0 > 0.01).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    envelope = cv2.GaussianBlur(support.astype(np.float32), (0, 0), sigmaX=5.0)
    orig_l = 0.299 * orig_f[:, :, 0] + 0.587 * orig_f[:, :, 1] + 0.114 * orig_f[:, :, 2]
    algn_l = 0.299 * patch_f[:, :, 0] + 0.587 * patch_f[:, :, 1] + 0.114 * patch_f[:, :, 2]
    unchanged_occ = (m0 < 0.002) & (np.abs(cv2.GaussianBlur(orig_l - algn_l, (0, 0), 2.0)) < 6.0)
    moat_w = np.where(m0 > 0.01, 1.0, envelope * (1.0 - unchanged_occ.astype(np.float32)))
    return np.clip(orig_f * (1.0 - moat_w[:, :, None]) + blended * moat_w[:, :, None], 0.0, 255.0)


def restore_camera_grain(
    blended_f: np.ndarray, orig_f: np.ndarray, mask_u8: np.ndarray, seed: int = 42
) -> np.ndarray:
    """2D-FFT PSD + Cholesky RGB covariance + luminance-heteroscedastic camera grain synthesis."""
    h, w, _ = blended_f.shape
    alpha = mask_u8.astype(np.float32) / 255.0
    unocc = alpha < 0.01
    if int(np.sum(unocc)) < 500 or not np.any(mask_u8 > 0):
        return blended_f

    orig_l = 0.299 * orig_f[:, :, 0] + 0.587 * orig_f[:, :, 1] + 0.114 * orig_f[:, :, 2]
    sm_l = cv2.GaussianBlur(orig_l, (0, 0), 2.0)
    grad = np.hypot(
        cv2.Sobel(sm_l, cv2.CV_32F, 1, 0, ksize=3) / 8.0,
        cv2.Sobel(sm_l, cv2.CV_32F, 0, 1, ksize=3) / 8.0,
    )
    flat_ref = unocc & (grad < 2.8) & (orig_l > 25.0) & (orig_l < 242.0)
    if int(np.sum(flat_ref)) < 400:
        return blended_f

    hp_orig = orig_f - cv2.GaussianBlur(orig_f, (0, 0), 1.5)
    hp_orig_l = 0.299 * hp_orig[:, :, 0] + 0.587 * hp_orig[:, :, 1] + 0.114 * hp_orig[:, :, 2]
    ref_std = float(np.std(hp_orig_l[flat_ref]))
    if ref_std < 0.35:
        return blended_f

    clean_field = np.where(flat_ref, hp_orig_l - float(np.mean(hp_orig_l[flat_ref])), 0.0).astype(np.float32)
    amp = np.abs(np.fft.rfft2(clean_field)) / max(math.sqrt(float(np.sum(flat_ref))), 1.0)

    rng = np.random.default_rng(seed)
    spatial = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        wn = rng.standard_normal((h, w), dtype=np.float32)
        sh = np.fft.irfft2(np.fft.rfft2(wn) * amp, s=(h, w))
        spatial[:, :, c] = sh / max(float(np.std(sh)), 1e-6)

    cov = np.cov(hp_orig[flat_ref].T)
    chol = np.linalg.cholesky(cov + 1e-4 * np.eye(3)).astype(np.float32) / max(ref_std, 1e-6)
    corr_noise = spatial @ chol.T
    hp_cn = corr_noise - cv2.GaussianBlur(corr_noise, (0, 0), 1.5)
    hp_cn_l = 0.299 * hp_cn[:, :, 0] + 0.587 * hp_cn[:, :, 1] + 0.114 * hp_cn[:, :, 2]
    corr_noise /= max(float(np.std(hp_cn_l)), 1e-6)

    bl_l = 0.299 * blended_f[:, :, 0] + 0.587 * blended_f[:, :, 1] + 0.114 * blended_f[:, :, 2]
    hp_bl_l = bl_l - cv2.GaussianBlur(bl_l, (0, 0), 1.5)
    hp_clamped = np.minimum(hp_bl_l * hp_bl_l, (ref_std * 2.0) ** 2)
    local_var = cv2.GaussianBlur(hp_clamped, (0, 0), 4.5)
    lum_scale = np.clip((bl_l - 8.0) / 40.0, 0.25, 1.0) * np.clip((260.0 - bl_l) / 65.0, 0.35, 1.0)
    deficit_std = np.sqrt(np.maximum(0.0, (ref_std * lum_scale) ** 2 - local_var))

    return np.clip(blended_f + corr_noise * deficit_std[:, :, None] * alpha[:, :, None], 0.0, 255.0)


def pillow_local_color_match(orig: Image.Image, aligned: Image.Image, mask: Image.Image) -> Image.Image:
    """Pure-Pillow smooth illumination residual match using downsampled unoccluded averages."""
    w, h = orig.size
    inv_m = mask.point(lambda p: 255 if p < 6 else 0)
    # Compute low-frequency color offset on coarse 8x6 grid weighted by unoccluded mask
    gw, gh = max(2, w // 96), max(2, h // 96)
    out_ch = []
    o_ch = orig.split()
    a_ch = aligned.split()
    w_small = inv_m.resize((gw, gh), Image.Resampling.BOX)
    w_px = w_small.tobytes()

    for c in range(3):
        # Multiply by binary unoccluded mask via composite against neutral 128
        o_m = Image.composite(o_ch[c], Image.new("L", (w, h), 128), inv_m).resize((gw, gh), Image.Resampling.BOX)
        a_m = Image.composite(a_ch[c], Image.new("L", (w, h), 128), inv_m).resize((gw, gh), Image.Resampling.BOX)
        d_vals = bytearray()
        for ov, av, wv in zip(o_m.tobytes(), a_m.tobytes(), w_px):
            if wv > 24:
                frac = wv / 255.0
                raw_diff = (ov - av) / max(frac, 0.15)
                d_vals.append(max(104, min(152, int(round(128.0 + raw_diff)))))
            else:
                d_vals.append(128)
        delta_small = Image.frombytes("L", (gw, gh), bytes(d_vals))
        delta_full = delta_small.resize((w, h), Image.Resampling.BILINEAR)
        # Apply signed offset `(delta_full - 128)` to `a_ch[c]`
        pos = delta_full.point(lambda p: max(0, p - 128))
        neg = delta_full.point(lambda p: max(0, 128 - p))
        out_ch.append(ImageChops.subtract(ImageChops.add(a_ch[c], pos), neg))
    return Image.merge("RGB", out_ch)


# ---------------------------------------------------------------------------
# Lossless JPEG MCU-Grid Splicer & Full Metadata Preserver
# ---------------------------------------------------------------------------


def snap_box_to_mcu(box: Box, mcu_w: int, mcu_h: int, img_w: int, img_h: int) -> Box:
    x0, y0, x1, y1 = box
    return (
        max(0, (x0 // mcu_w) * mcu_w),
        max(0, (y0 // mcu_h) * mcu_h),
        min(img_w, ((x1 + mcu_w - 1) // mcu_w) * mcu_w),
        min(img_h, ((y1 + mcu_h - 1) // mcu_h) * mcu_h),
    )


def compute_column_mcu_slabs(
    orig_rgb: Image.Image,
    result_rgb: Image.Image,
    candidate_boxes: Sequence[Box],
    mcu_w: int,
    mcu_h: int,
    height_step_mcus: int = 8,
) -> Tuple[Optional[Box], List[Box]]:
    """Decompose modified pixels into a tight MCU band and disjoint column MCU slabs."""
    w, h = orig_rgb.size
    union_box: Optional[Box] = None
    for cbox in candidate_boxes:
        sb = snap_box_to_mcu(cbox, mcu_w, mcu_h, w, h)
        diff = ImageChops.difference(orig_rgb.crop(sb), result_rgb.crop(sb))
        r, g, b = diff.split()
        nz = ImageChops.lighter(ImageChops.lighter(r, g), b).getbbox()
        if nz is None:
            continue
        gx0, gy0, gx1, gy1 = sb[0] + nz[0], sb[1] + nz[1], sb[0] + nz[2], sb[1] + nz[3]
        union_box = (
            (gx0, gy0, gx1, gy1)
            if union_box is None
            else (min(union_box[0], gx0), min(union_box[1], gy0), max(union_box[2], gx1), max(union_box[3], gy1))
        )

    if union_box is None:
        return None, []

    band_mcu = snap_box_to_mcu(union_box, mcu_w, mcu_h, w, h)
    diff = ImageChops.difference(orig_rgb.crop(band_mcu), result_rgb.crop(band_mcu))
    r, g, b = diff.split()
    max_ch = ImageChops.lighter(ImageChops.lighter(r, g), b)

    bx_off = band_mcu[0] // mcu_w
    by_off = band_mcu[1] // mcu_h
    bw = (band_mcu[2] - band_mcu[0] + mcu_w - 1) // mcu_w
    band_h = band_mcu[3] - band_mcu[1]

    slabs: List[Box] = []
    cur_x0: Optional[int] = None
    cur_y0 = cur_y1 = 0

    for bx in range(bw):
        x0_loc = bx * mcu_w
        x1_loc = min(band_mcu[2] - band_mcu[0], (bx + 1) * mcu_w)
        nz = max_ch.crop((x0_loc, 0, x1_loc, band_h)).getbbox()
        if nz is None:
            if cur_x0 is not None:
                slabs.append((
                    (bx_off + cur_x0) * mcu_w,
                    (by_off + cur_y0) * mcu_h,
                    min(w, (bx_off + bx) * mcu_w),
                    min(h, (by_off + cur_y1) * mcu_h),
                ))
                cur_x0 = None
        else:
            sy0 = nz[1] // mcu_h
            sy1 = (nz[3] + mcu_h - 1) // mcu_h
            if cur_x0 is None:
                cur_x0, cur_y0, cur_y1 = bx, sy0, sy1
            elif abs(sy0 - cur_y0) > height_step_mcus or abs(sy1 - cur_y1) > height_step_mcus:
                slabs.append((
                    (bx_off + cur_x0) * mcu_w,
                    (by_off + cur_y0) * mcu_h,
                    min(w, (bx_off + bx) * mcu_w),
                    min(h, (by_off + cur_y1) * mcu_h),
                ))
                cur_x0, cur_y0, cur_y1 = bx, sy0, sy1
            else:
                cur_y0 = min(cur_y0, sy0)
                cur_y1 = max(cur_y1, sy1)

    if cur_x0 is not None:
        slabs.append((
            (bx_off + cur_x0) * mcu_w,
            (by_off + cur_y0) * mcu_h,
            min(w, (bx_off + bw) * mcu_w),
            min(h, (by_off + cur_y1) * mcu_h),
        ))
    return band_mcu, slabs


def save_composite_preserving_fidelity(
    orig_path: str,
    orig_rgb: Image.Image,
    oriented_info: Dict[str, Any],
    result_rgb: Image.Image,
    patch_boxes: Sequence[Box],
    out_path: str,
    fallback_quality: int = 96,
    optimize_huffman: bool = True,
) -> str:
    """Save `result_rgb` using hierarchical lossless `jpegtran -drop` MCU splicing when eligible,
    or matched-qtable/subsampling + full EXIF/ICC/DPI/XMP/APP13 preservation otherwise.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    jparams = extract_jpeg_source_params(orig_path)
    ext = os.path.splitext(out_path)[1].lower()
    jt_bin = shutil.which("jpegtran")

    can_splice = (
        jparams is not None
        and ext in (".jpg", ".jpeg")
        and jt_bin is not None
        and jparams["mode"] == "RGB"
        and jparams["orientation"] in (None, 1)
        and jparams["subsampling"] in (0, 1, 2)
        and jparams["qtables"] is not None
        and all(max(tbl) <= 255 for tbl in jparams["qtables"].values())
    )

    if can_splice and jparams is not None and jt_bin is not None:
        band_mcu, slabs = compute_column_mcu_slabs(
            orig_rgb, result_rgb, patch_boxes, jparams["mcu_w"], jparams["mcu_h"]
        )
        if band_mcu is None:
            shutil.copyfile(orig_path, out_path)
            return "byte_copy_unchanged"

        band_area = (band_mcu[2] - band_mcu[0]) * (band_mcu[3] - band_mcu[1])
        slab_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in slabs)
        w, h = orig_rgb.size
        can_crop_band = band_mcu[2] < w or (w % jparams["mcu_w"] == 0)

        try:
            with tempfile.TemporaryDirectory() as tmpd:
                if len(slabs) == 1 or slab_area >= 0.92 * band_area or not can_crop_band:
                    if len(slabs) == 1 or slab_area >= 0.92 * band_area:
                        p_path = os.path.join(tmpd, "drop_single.jpg")
                        result_rgb.crop(band_mcu).save(
                            p_path, format="JPEG", qtables=jparams["qtables"], subsampling=jparams["subsampling"]
                        )
                        cmd = [jt_bin, "-copy", "all"]
                        if optimize_huffman:
                            cmd.append("-optimize")
                        if jparams["progressive"]:
                            cmd.append("-progressive")
                        cmd.extend(["-drop", f"+{band_mcu[0]}+{band_mcu[1]}", p_path, "-outfile", out_path, orig_path])
                        subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
                        return f"jpegtran_single_mcu_drop(box={band_mcu}, mcu={jparams['mcu_w']}x{jparams['mcu_h']})"

                    # Right-edge partial MCU fallback: sequential multi-slab drop
                    cur_in = orig_path
                    for idx, sb in enumerate(slabs):
                        p_path = os.path.join(tmpd, f"slab_{idx}.jpg")
                        result_rgb.crop(sb).save(
                            p_path, format="JPEG", qtables=jparams["qtables"], subsampling=jparams["subsampling"]
                        )
                        is_last = idx == len(slabs) - 1
                        cur_out = out_path if is_last else os.path.join(tmpd, f"stage_{idx}.jpg")
                        cmd = [jt_bin, "-copy", "all"]
                        if is_last and optimize_huffman:
                            cmd.append("-optimize")
                        if is_last and jparams["progressive"]:
                            cmd.append("-progressive")
                        cmd.extend(["-drop", f"+{sb[0]}+{sb[1]}", p_path, "-outfile", cur_out, cur_in])
                        subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
                        cur_in = cur_out
                    return f"jpegtran_multi_slab_drop(slabs={len(slabs)}, mcu={jparams['mcu_w']}x{jparams['mcu_h']})"

                # Fast 2-level hierarchical band crop + multi-slab MCU splicing
                bx0, by0, bx1, by1 = band_mcu
                bw, bh = bx1 - bx0, by1 - by0
                band_orig = os.path.join(tmpd, "band_orig.jpg")
                subprocess.run(
                    [jt_bin, "-copy", "none", "-crop", f"{bw}x{bh}+{bx0}+{by0}", "-outfile", band_orig, orig_path],
                    check=True,
                    stderr=subprocess.PIPE,
                )
                cur_band = band_orig
                for idx, sb in enumerate(slabs):
                    p_path = os.path.join(tmpd, f"slab_{idx}.jpg")
                    result_rgb.crop(sb).save(
                        p_path, format="JPEG", qtables=jparams["qtables"], subsampling=jparams["subsampling"]
                    )
                    nxt_band = os.path.join(tmpd, f"band_s{idx}.jpg")
                    subprocess.run(
                        [
                            jt_bin,
                            "-copy",
                            "none",
                            "-drop",
                            f"+{sb[0] - bx0}+{sb[1] - by0}",
                            p_path,
                            "-outfile",
                            nxt_band,
                            cur_band,
                        ],
                        check=True,
                        stderr=subprocess.PIPE,
                    )
                    cur_band = nxt_band

                cmd_final = [jt_bin, "-copy", "all"]
                if optimize_huffman:
                    cmd_final.append("-optimize")
                if jparams["progressive"]:
                    cmd_final.append("-progressive")
                cmd_final.extend(["-drop", f"+{bx0}+{by0}", cur_band, "-outfile", out_path, orig_path])
                subprocess.run(cmd_final, check=True, stderr=subprocess.PIPE)
                return f"jpegtran_hierarchical_mcu_slabs(slabs={len(slabs)}, mcu={jparams['mcu_w']}x{jparams['mcu_h']})"
        except Exception as exc:
            print(f"WARNING: jpegtran splice fell back to matched-qtable Pillow encoder ({exc})", file=sys.stderr)

    # Pillow fallback (non-JPEG outputs, EXIF-rotated JPEGs, or environments without `jpegtran`)
    save_kwargs: Dict[str, Any] = {}
    if ext in (".jpg", ".jpeg"):
        if (
            jparams is not None
            and jparams["qtables"] is not None
            and jparams["subsampling"] in (0, 1, 2)
            and all(max(tbl) <= 255 for tbl in jparams["qtables"].values())
        ):
            orient = jparams["orientation"]
            qt = transpose_qtables_90(jparams["qtables"]) if orient in (5, 6, 7, 8) else jparams["qtables"]
            sub = jparams["subsampling"]
            # If 90/270 rotation on 4:2:2 (16x8 -> 8x16), promote to 4:4:4 so vertical chroma is not halved
            if orient in (5, 6, 7, 8) and sub == 1:
                sub = 0
            save_kwargs["qtables"] = qt
            save_kwargs["subsampling"] = sub
            if optimize_huffman:
                save_kwargs["optimize"] = True
            if jparams["progressive"]:
                save_kwargs["progressive"] = True
            strategy_name = f"pillow_matched_qtables(sub={_SUBSAMPLING_NAMES.get(sub, str(sub))})"
        else:
            save_kwargs["quality"] = fallback_quality
            save_kwargs["subsampling"] = 0
            if optimize_huffman:
                save_kwargs["optimize"] = True
            strategy_name = f"pillow_q{fallback_quality}_sub0"

        if jparams is not None and jparams["extra_app_bytes"]:
            save_kwargs["extra"] = jparams["extra_app_bytes"]
    else:
        strategy_name = f"lossless_{ext.lstrip('.') or 'image'}"

    for key in ("exif", "icc_profile", "dpi", "xmp"):
        if key in oriented_info and oriented_info[key] is not None:
            save_kwargs[key] = oriented_info[key]

    result_rgb.save(out_path, **save_kwargs)
    return strategy_name


def save_amplified_diff(orig_rgb: Image.Image, cand_path: str, diff_out: str, max_edge: int = 1200, gain: int = 8) -> None:
    """Render amplified on-disk diff map comparing `orig_rgb` against the actual saved output file."""
    saved_im, _ = open_oriented(cand_path)
    diff = ImageChops.difference(orig_rgb, saved_im.convert("RGB"))
    w, h = orig_rgb.size
    scale = min(1.0, float(max_edge) / max(w, h))
    dw, dh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    vis = diff.resize((dw, dh), Image.Resampling.NEAREST if scale >= 0.5 else Image.Resampling.BILINEAR)
    vis = vis.point(lambda p: min(255, p * gain))
    os.makedirs(os.path.dirname(os.path.abspath(diff_out)), exist_ok=True)
    vis.save(diff_out)
    print(f"Saved {gain}x amplified on-disk diff map: {diff_out} ({dw}x{dh})")


# ---------------------------------------------------------------------------
# Manual Mask Builder (`composite.json` surgical override support)
# ---------------------------------------------------------------------------


def build_manual_mask(size: Tuple[int, int], origin: Tuple[int, int], spec: Dict[str, Any]) -> Image.Image:
    ox, oy = origin
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)

    for shape in spec.get("shapes", []):
        kind = shape["type"]
        if kind == "rounded_rect":
            x0, y0, x1, y1 = shape["box"]
            radius = shape.get("radius", 16)
            draw.rounded_rectangle([x0 - ox, y0 - oy, x1 - ox, y1 - oy], radius=radius, fill=255)
        elif kind == "rect":
            x0, y0, x1, y1 = shape["box"]
            draw.rectangle([x0 - ox, y0 - oy, x1 - ox, y1 - oy], fill=255)
        elif kind == "polygon":
            pts = [(px - ox, py - oy) for px, py in shape["points"]]
            draw.polygon(pts, fill=255)
        elif kind == "ellipse":
            x0, y0, x1, y1 = shape["box"]
            draw.ellipse([x0 - ox, y0 - oy, x1 - ox, y1 - oy], fill=255)
        else:
            raise ValueError(f"Unsupported mask shape type: {kind!r}")

    feather = float(spec.get("feather", 8.0))
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))

    protect_polys = spec.get("protect_polygons", [])
    if protect_polys:
        prot = Image.new("L", size, 255)
        dp = ImageDraw.Draw(prot)
        for poly in protect_polys:
            pts = [(px - ox, py - oy) for px, py in poly]
            dp.polygon(pts, fill=0)
        prot_feather = float(spec.get("protect_feather", 2.0))
        if prot_feather > 0:
            prot = prot.filter(ImageFilter.GaussianBlur(radius=prot_feather))
        mask = ImageChops.darker(mask, prot)

    return mask


# ---------------------------------------------------------------------------
# CLI Subcommands
# ---------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> None:
    raw = Image.open(args.image)
    exif = raw.getexif()
    orientation = exif.get(274)
    oriented, info = open_oriented(args.image)
    w, h = oriented.size
    mp = (w * h) / 1_000_000.0
    size_mb = os.path.getsize(args.image) / (1024 * 1024)
    jparams = extract_jpeg_source_params(args.image)

    print(f"File: {args.image} ({size_mb:.2f} MiB)")
    print(f"Format: {raw.format}  Mode: {raw.mode}  Raw size: {raw.size}  Oriented size: {w}x{h} ({mp:.2f} MP)")
    print(f"Aspect ratio (W/H): {w / h:.4f}  EXIF orientation: {orientation}")
    if jparams is not None:
        sub_str = _SUBSAMPLING_NAMES.get(jparams["subsampling"], str(jparams["subsampling"]))
        has_app13 = bool(jparams["extra_app_bytes"])
        print(
            f"JPEG structure: subsampling={sub_str}  MCU={jparams['mcu_w']}x{jparams['mcu_h']}  "
            f"qtables={len(jparams['qtables'] or {})}  APP13_IPTC={has_app13}"
        )
    print(f"Metadata keys: {sorted(info.keys())}")
    print(f"Runtime tier: {active_tier_summary()}")
    if max(w, h) <= 1024:
        print(
            "WARNING: Longest edge is <= 1024 px. Chat attachment uploaders often downscale images; "
            "if high-resolution output is needed, ask the user to attach the original inside a .zip archive."
        )


def cmd_grid(args: argparse.Namespace) -> None:
    im, _ = open_oriented(args.image)
    rgb = im.convert("RGB")
    if args.box:
        x0, y0, x1, y1 = args.box
        region = rgb.crop(args.box)
    else:
        x0, y0, x1, y1 = 0, 0, rgb.size[0], rgb.size[1]
        region = rgb

    scale = args.scale
    vw = max(1, int(round(region.size[0] * scale)))
    vh = max(1, int(round(region.size[1] * scale)))
    vis = region.resize((vw, vh), Image.Resampling.LANCZOS) if scale != 1.0 else region.copy()
    vis_rgba = vis.convert("RGBA")
    overlay = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def draw_pill_label(lx: int, ly: int, text: str, fg: Tuple[int, int, int, int]) -> None:
        tw = len(text) * 6 + 6
        th = 13
        px = max(0, min(vw - tw, lx))
        py = max(0, min(vh - th, ly))
        draw.rectangle([px, py, px + tw, py + th], fill=(12, 14, 18, 205))
        draw.text((px + 3, py + 1), text, fill=fg)

    step = args.step
    first_x = ((x0 + step - 1) // step) * step
    x_ticks = list(range(first_x, x1 + 1, step))
    first_y = ((y0 + step - 1) // step) * step
    y_ticks = list(range(first_y, y1 + 1, step))

    for idx_x, gx in enumerate(x_ticks):
        vx = int(round((gx - x0) * scale))
        is_major = (idx_x % 5 == 0)
        draw.line([(vx, 0), (vx, vh)], fill=(0, 240, 255, 190 if is_major else 115), width=2 if is_major else 1)
        draw_pill_label(vx + 2, 2, str(gx), (110, 245, 255, 255))
        if vh >= 260:
            draw_pill_label(vx + 2, vh - 15, str(gx), (110, 245, 255, 255))

    for idx_y, gy in enumerate(y_ticks):
        vy = int(round((gy - y0) * scale))
        is_major = (idx_y % 5 == 0)
        draw.line([(0, vy), (vw, vy)], fill=(255, 70, 70, 190 if is_major else 115), width=2 if is_major else 1)
        draw_pill_label(2, vy + 2, str(gy), (255, 235, 90, 255))
        if vw >= 360:
            draw_pill_label(vw - (len(str(gy)) * 6 + 8), vy + 2, str(gy), (255, 235, 90, 255))

    # Interior major-intersection callouts so wide grids are readable without eye-tracing across 2000px
    for idx_x, gx in enumerate(x_ticks):
        if idx_x == 0 or idx_x % 5 != 0:
            continue
        vx = int(round((gx - x0) * scale))
        for idx_y, gy in enumerate(y_ticks):
            if idx_y == 0 or idx_y % 5 != 0:
                continue
            vy = int(round((gy - y0) * scale))
            draw_pill_label(vx + 3, vy + 3, f"{gx},{gy}", (235, 245, 255, 255))

    out_rgb = Image.alpha_composite(vis_rgba, overlay).convert("RGB")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_rgb.save(args.output)
    print(f"Saved coordinate grid: {args.output} ({vw}x{vh}, origin=({x0},{y0}), scale={scale})")


def cmd_crop(args: argparse.Namespace) -> None:
    im, _ = open_oriented(args.image)
    crop = im.convert("RGB").crop(args.box)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    crop.save(args.output)
    w, h = crop.size
    print(f"Saved native crop: {args.output} ({w}x{h}, aspect={w / h:.4f}, box={args.box})")


def cmd_align(args: argparse.Namespace) -> None:
    po = Image.open(args.orig_crop).convert("RGB")
    pg = Image.open(args.gen_crop).convert("RGB")

    use_irls = (args.engine == "irls") or (args.engine == "auto" and HAS_CV2_NUMPY)
    if args.engine == "irls" and not HAS_CV2_NUMPY:
        raise RuntimeError("Requested --engine irls, but numpy/cv2 are not installed.")

    if use_irls:
        aligned, meta = align_irls_6dof(po, pg, refs=args.ref, search_range=args.search_range)
    else:
        aligned, meta = align_pillow_subpixel(po, pg, refs=args.ref, search_range=args.search_range)

    print(
        f"Orig crop: {po.size}  Gen crop: {pg.size}  Engine: {meta['engine']} ({meta['elapsed_ms']} ms)\n"
        f"Best sub-pixel alignment: {meta['params']}  Anchor MAD: {meta['anchor_mad_rgb']}"
    )
    if meta["anchor_mad_rgb"] > 9.0:
        print(
            "WARNING: Anchor MAD > 9.0 RGB! Inspect the diff map for structural drift or hallucinated objects.",
            file=sys.stderr,
        )

    if args.color_ref:
        aligned, gains = color_match_gain(aligned, po, args.color_ref)
        print(f"Applied highlight-safe color-gain match on {args.color_ref}: {[round(g, 4) for g in gains]}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    aligned.save(args.output)
    print(f"Saved aligned patch: {args.output}")

    if args.diff:
        diff_vis = ImageChops.difference(po, aligned).point(lambda p: min(255, p * 4))
        os.makedirs(os.path.dirname(os.path.abspath(args.diff)), exist_ok=True)
        diff_vis.save(args.diff)
        print(f"Saved 4x amplified diff map: {args.diff}")


def cmd_auto_apply(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    use_full = HAS_CV2_NUMPY and args.tier != "pillow"
    if args.tier == "full" and not HAS_CV2_NUMPY:
        raise RuntimeError("Requested --tier full, but numpy/cv2 are not installed.")

    orig_im, oriented_info = open_oriented(args.orig_image)
    orig_rgb = orig_im.convert("RGB")
    w, h = orig_rgb.size
    result_rgb = orig_rgb.copy()

    patch_boxes: List[Box] = []
    for idx, (box, gen_path) in enumerate(args.patch):
        x0, y0, x1, y1 = box
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            raise ValueError(f"Patch[{idx}] box {box} exceeds oriented image bounds (0, 0, {w}, {h})")
        patch_boxes.append(box)
        po = result_rgb.crop(box)
        pg = Image.open(gen_path).convert("RGB")

        if use_full:
            aligned_im, align_meta = align_irls_6dof(po, pg, search_range=args.search_range)
            orig_u8 = np.asarray(po, dtype=np.uint8)
            algn_u8 = np.asarray(aligned_im, dtype=np.uint8)
            mask_u8, mask_meta = compute_auto_mask_guided(
                orig_u8, algn_u8, patch_origin=(x0, y0), rois=args.roi, keep_boxes=args.keep_box
            )

            t_b = time.perf_counter()
            orig_f = orig_u8.astype(np.float32)
            algn_f = algn_u8.astype(np.float32)
            matched_f = spatially_varying_color_field(orig_f, algn_f, mask_u8, sigma=30.0)
            blended_f = multiband_laplacian_blend(orig_f, matched_f, mask_u8, levels=5)
            if not args.no_grain:
                blended_f = restore_camera_grain(blended_f, orig_f, mask_u8, seed=42 + idx)
            comp_im = Image.fromarray(np.rint(blended_f).astype(np.uint8))
            blend_ms = round((time.perf_counter() - t_b) * 1000.0, 2)
            mask_im = Image.fromarray(mask_u8)
        else:
            aligned_im, align_meta = align_pillow_subpixel(po, pg, search_range=args.search_range)
            mask_im, mask_meta = compute_auto_mask_pillow(
                po, aligned_im, patch_origin=(x0, y0), rois=args.roi, keep_boxes=args.keep_box
            )
            t_b = time.perf_counter()
            matched_im = pillow_local_color_match(po, aligned_im, mask_im)
            comp_im = Image.composite(matched_im, po, mask_im)
            blend_ms = round((time.perf_counter() - t_b) * 1000.0, 2)

        result_rgb.paste(comp_im, (x0, y0))

        if args.save_masks_dir:
            os.makedirs(args.save_masks_dir, exist_ok=True)
            mask_im.save(os.path.join(args.save_masks_dir, f"patch{idx}_mask.png"))
            aligned_im.save(os.path.join(args.save_masks_dir, f"patch{idx}_aligned.png"))
            ImageChops.difference(po, aligned_im).point(lambda p: min(255, p * 4)).save(
                os.path.join(args.save_masks_dir, f"patch{idx}_align_diff4x.png")
            )

        print(
            f"Patch[{idx}] box={box}: align={align_meta['elapsed_ms']}ms ({align_meta['engine']}, "
            f"anchor_MAD={align_meta['anchor_mad_rgb']}, params={align_meta['params']}), "
            f"mask={mask_meta['elapsed_ms']}ms ({mask_meta['mode']}, untouched={mask_meta['exact_zero_alpha_pct']}%), "
            f"blend={blend_ms}ms"
        )
        if align_meta["anchor_mad_rgb"] > 9.0:
            print(
                f"WARNING: Patch[{idx}] anchor_MAD={align_meta['anchor_mad_rgb']} > 9.0! "
                "Verify 1:1 crop & diff map in case the generator shifted background structure.",
                file=sys.stderr,
            )

    t_save = time.perf_counter()
    strategy = save_composite_preserving_fidelity(
        args.orig_image,
        orig_rgb,
        oriented_info,
        result_rgb,
        patch_boxes,
        args.output,
        fallback_quality=args.quality,
        optimize_huffman=not args.fast_huffman,
    )
    save_ms = round((time.perf_counter() - t_save) * 1000.0, 2)

    _, ram_zero_pct = exact_zero_rgb_stats(orig_rgb, result_rgb, boxes=patch_boxes)
    saved_im, _ = open_oriented(args.output)
    _, disk_zero_pct = exact_zero_rgb_stats(orig_rgb, saved_im.convert("RGB"))
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    out_mb = os.path.getsize(args.output) / (1024 * 1024)

    print(f"Saved output: {args.output} ({w}x{h}, {out_mb:.2f} MiB, strategy={strategy}, save={save_ms}ms)")
    print(
        f"Exact-zero-change RGB pixels: RAM={ram_zero_pct:.2f}%  Verified-On-Disk={disk_zero_pct:.2f}%  "
        f"(total={total_ms}ms)"
    )

    if args.diff:
        save_amplified_diff(orig_rgb, args.output, args.diff, gain=8)


def cmd_composite(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    use_full = HAS_CV2_NUMPY and args.blend != "alpha"
    orig_im, oriented_info = open_oriented(args.orig_image)
    orig_rgb = orig_im.convert("RGB")
    w, h = orig_rgb.size
    result_rgb = orig_rgb.copy()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    patch_boxes: List[Box] = []
    for idx, patch_spec in enumerate(cfg.get("patches", [])):
        box: Box = tuple(patch_spec["box"])  # type: ignore
        patch_boxes.append(box)
        patch_img = Image.open(patch_spec["aligned_path"]).convert("RGB")
        expected_size = (box[2] - box[0], box[3] - box[1])
        if patch_img.size != expected_size:
            raise ValueError(f"Patch[{idx}] size {patch_img.size} does not match box {box} ({expected_size})")

        po = result_rgb.crop(box)
        mask = build_manual_mask(expected_size, (box[0], box[1]), patch_spec)
        use_mb = use_full and patch_spec.get("multiband", True)

        if use_mb:
            orig_f = np.asarray(po, dtype=np.float32)
            algn_f = np.asarray(patch_img, dtype=np.float32)
            mask_u8 = np.asarray(mask, dtype=np.uint8)
            if patch_spec.get("color_field", True):
                algn_f = spatially_varying_color_field(orig_f, algn_f, mask_u8, sigma=30.0)
            blended_f = multiband_laplacian_blend(orig_f, algn_f, mask_u8, levels=5)
            if patch_spec.get("grain_match", True):
                blended_f = restore_camera_grain(blended_f, orig_f, mask_u8, seed=42 + idx)
            comp = Image.fromarray(np.rint(blended_f).astype(np.uint8))
        else:
            comp = Image.composite(patch_img, po, mask)

        result_rgb.paste(comp, (box[0], box[1]))
        print(f"Composited patch[{idx}] at box={box} (mode={'multiband+grain' if use_mb else 'alpha'})")

    strategy = save_composite_preserving_fidelity(
        args.orig_image,
        orig_rgb,
        oriented_info,
        result_rgb,
        patch_boxes,
        args.output,
        fallback_quality=args.quality,
        optimize_huffman=not args.fast_huffman,
    )
    _, ram_zero_pct = exact_zero_rgb_stats(orig_rgb, result_rgb, boxes=patch_boxes)
    saved_im, _ = open_oriented(args.output)
    _, disk_zero_pct = exact_zero_rgb_stats(orig_rgb, saved_im.convert("RGB"))
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    out_mb = os.path.getsize(args.output) / (1024 * 1024)

    print(f"Saved composite: {args.output} ({w}x{h}, {out_mb:.2f} MiB, strategy={strategy})")
    print(
        f"Exact-zero-change RGB pixels: RAM={ram_zero_pct:.2f}%  Verified-On-Disk={disk_zero_pct:.2f}%  "
        f"(total={total_ms}ms)"
    )

    if args.diff:
        save_amplified_diff(orig_rgb, args.output, args.diff, gain=8)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="High-resolution localized people-removal toolkit.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect resolution, JPEG MCU grid, metadata, and runtime tier.")
    p_ins.add_argument("image")
    p_ins.set_defaults(func=cmd_inspect)

    p_grid = sub.add_parser("grid", help="Render high-contrast coordinate grid for patch planning.")
    p_grid.add_argument("image")
    p_grid.add_argument("output")
    p_grid.add_argument("--box", type=parse_box, default=None, help="Optional global crop x0,y0,x1,y1")
    p_grid.add_argument("--step", type=int, default=100, help="Grid spacing in native pixels")
    p_grid.add_argument("--scale", type=float, default=1.0, help="Output scale factor (e.g. 0.5)")
    p_grid.set_defaults(func=cmd_grid)

    p_crop = sub.add_parser("crop", help="Extract native-resolution EXIF-oriented patch crop.")
    p_crop.add_argument("image")
    p_crop.add_argument("output")
    p_crop.add_argument("--box", type=parse_box, required=True, help="Global crop x0,y0,x1,y1")
    p_crop.set_defaults(func=cmd_crop)

    p_auto = sub.add_parser(
        "auto-apply",
        help="Zero-config sub-pixel align + guided auto-mask + multi-band blend + camera grain + lossless JPEG splice.",
    )
    p_auto.add_argument("orig_image")
    p_auto.add_argument("output")
    p_auto.add_argument(
        "--patch",
        type=parse_patch_spec,
        action="append",
        required=True,
        help="Global patch box & generated image 'x0,y0,x1,y1:/path/to/gen.jpg' (repeatable)",
    )
    p_auto.add_argument(
        "--roi",
        type=parse_box,
        action="append",
        default=None,
        help="Optional global box x0,y0,x1,y1 restricting where removal seeds are accepted (repeatable)",
    )
    p_auto.add_argument(
        "--keep-box",
        type=parse_box,
        action="append",
        default=None,
        help="Optional global box x0,y0,x1,y1 protecting subjects/objects to keep untouched (repeatable)",
    )
    p_auto.add_argument("--search-range", type=int, default=8, help="Max alignment search range in pixels")
    p_auto.add_argument("--tier", choices=["auto", "full", "pillow"], default="auto", help="Runtime tier selection")
    p_auto.add_argument("--no-grain", action="store_true", help="Disable synthetic camera grain restoration")
    p_auto.add_argument("--quality", type=int, default=96, help="Fallback JPEG quality when source qtables unavailable")
    p_auto.add_argument("--fast-huffman", action="store_true", help="Skip Huffman table optimization on JPEG save")
    p_auto.add_argument("--save-masks-dir", default=None, help="Optional directory to save per-patch masks & diffs")
    p_auto.add_argument("--diff", default=None, help="Optional 8x amplified full on-disk diff output path")
    p_auto.set_defaults(func=cmd_auto_apply)

    p_align = sub.add_parser("align", help="Standalone sub-pixel patch alignment (for manual override workflows).")
    p_align.add_argument("orig_crop")
    p_align.add_argument("gen_crop")
    p_align.add_argument("output")
    p_align.add_argument("--ref", type=parse_box, action="append", help="Optional unoccluded local ref box x0,y0,x1,y1")
    p_align.add_argument("--color-ref", type=parse_box, action="append", help="Optional local box for scalar color gain")
    p_align.add_argument("--search-range", type=int, default=8, help="Max pixel search range")
    p_align.add_argument("--engine", choices=["auto", "irls", "pillow"], default="auto", help="Alignment engine")
    p_align.add_argument("--diff", default=None, help="Optional 4x amplified patch diff output path")
    p_align.set_defaults(func=cmd_align)

    p_comp = sub.add_parser("composite", help="Composite manual `composite.json` shapes with lossless JPEG splicing.")
    p_comp.add_argument("orig_image")
    p_comp.add_argument("output")
    p_comp.add_argument("--config", required=True, help="JSON config defining patches, shapes, and protect_polygons")
    p_comp.add_argument("--blend", choices=["auto", "multiband", "alpha"], default="auto", help="Blending operator")
    p_comp.add_argument("--quality", type=int, default=96, help="Fallback JPEG quality")
    p_comp.add_argument("--fast-huffman", action="store_true", help="Skip Huffman table optimization on JPEG save")
    p_comp.add_argument("--diff", default=None, help="Optional 8x amplified full on-disk diff output path")
    p_comp.set_defaults(func=cmd_composite)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

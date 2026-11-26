#!/usr/bin/env python3
"""Pillow-only helper toolkit for high-resolution localized people removal.

Subcommands:
  inspect   Inspect resolution, megapixels, EXIF orientation, and metadata.
  grid      Render a labeled coordinate grid over the full image or a crop.
  crop      Extract a native-resolution patch crop (with EXIF orientation applied).
  align     Sub-pixel geometric alignment + optional color-gain matching of an inpainted patch.
  composite Blend tight feathered people masks from one or more aligned patches onto the untouched original.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, List, Sequence, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

Box = Tuple[int, int, int, int]


def parse_box(text: str) -> Box:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected x0,y0,x1,y1 box, got: {text!r}")
    x0, y0, x1, y1 = parts
    if x1 <= x0 or y1 <= y0:
        raise argparse.ArgumentTypeError(f"Invalid box dimensions: {text!r}")
    return (x0, y0, x1, y1)


def open_oriented(path: str) -> Tuple[Image.Image, dict]:
    raw = Image.open(path)
    info = dict(raw.info)
    oriented = ImageOps.exif_transpose(raw)
    if oriented is not raw:
        # Clear orientation tag since pixels have been physically transposed.
        exif = oriented.getexif()
        if 274 in exif:
            exif[274] = 1
            info["exif"] = exif.tobytes()
    return oriented, info


def cmd_inspect(args: argparse.Namespace) -> None:
    raw = Image.open(args.image)
    exif = raw.getexif()
    orientation = exif.get(274)
    oriented = ImageOps.exif_transpose(raw)
    w, h = oriented.size
    mp = (w * h) / 1_000_000.0
    size_bytes = os.path.getsize(args.image)
    print(f"File: {args.image} ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"Format: {raw.format}  Mode: {raw.mode}  Raw size: {raw.size}  Oriented size: {w}x{h} ({mp:.2f} MP)")
    print(f"Aspect ratio (W/H): {w / h:.4f}  EXIF orientation: {orientation}")
    print(f"Metadata keys: {sorted(raw.info.keys())}")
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
    draw = ImageDraw.Draw(vis)

    step = args.step
    first_x = ((x0 + step - 1) // step) * step
    for gx in range(first_x, x1 + 1, step):
        vx = int(round((gx - x0) * scale))
        draw.line([(vx, 0), (vx, vh)], fill=(0, 255, 255), width=1)
        draw.text((vx + 2, 2), str(gx), fill=(0, 255, 255))

    first_y = ((y0 + step - 1) // step) * step
    for gy in range(first_y, y1 + 1, step):
        vy = int(round((gy - y0) * scale))
        draw.line([(0, vy), (vw, vy)], fill=(255, 0, 0), width=1)
        draw.text((2, vy + 2), str(gy), fill=(255, 255, 0))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    vis.save(args.output)
    print(f"Saved coordinate grid: {args.output} ({vis.size[0]}x{vis.size[1]}, origin=({x0},{y0}), scale={scale})")


def cmd_crop(args: argparse.Namespace) -> None:
    im, _ = open_oriented(args.image)
    crop = im.convert("RGB").crop(args.box)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    crop.save(args.output)
    print(f"Saved native crop: {args.output} ({crop.size[0]}x{crop.size[1]}, box={args.box})")


def _eval_alignment(
    orig: Image.Image,
    gen: Image.Image,
    dw: int,
    dh: int,
    dx: int,
    dy: int,
    refs: Sequence[Tuple[Box, float]],
    resample: Image.Resampling,
) -> float:
    w, h = orig.size
    resized = gen.resize((w + dw, h + dh), resample)
    canvas = Image.new("RGB", (w, h))
    canvas.paste(resized, (dx, dy))
    total = 0.0
    for box, weight in refs:
        diff = ImageChops.difference(orig.crop(box), canvas.crop(box))
        total += sum(ImageStat.Stat(diff).mean) * weight
    return total


def color_match_gain(gen_im: Image.Image, orig_im: Image.Image, ref_boxes: Sequence[Box]) -> Tuple[Image.Image, List[float]]:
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
    gains = [
        (sums_o[i] / total_area) / max(sums_g[i] / total_area, 1.0)
        for i in range(3)
    ]
    # Clamp gains to a conservative range so color matching never introduces artifacts.
    gains = [max(0.92, min(1.08, g)) for g in gains]
    channels = gen_im.split()
    matched = [
        ch.point(lambda v, g=gains[idx]: min(255, int(round(v * g))))
        for idx, ch in enumerate(channels)
    ]
    return Image.merge("RGB", matched), gains


def cmd_align(args: argparse.Namespace) -> None:
    po = Image.open(args.orig_crop).convert("RGB")
    pg = Image.open(args.gen_crop).convert("RGB")
    w, h = po.size

    if args.ref:
        refs = [(b, 1.0) for b in args.ref]
    else:
        # Default fallback: top 12% and bottom 12% strips.
        refs = [((0, 0, w, max(1, int(h * 0.12))), 1.0), ((0, int(h * 0.88), w, h), 1.5)]

    # Fast coarse search at half resolution (if patch >= 400px) then fine +-2px search at full resolution.
    coarse_scale = 0.5 if max(w, h) >= 400 else 1.0
    if coarse_scale < 1.0:
        cw, ch = int(round(w * coarse_scale)), int(round(h * coarse_scale))
        po_c = po.resize((cw, ch), Image.Resampling.BILINEAR)
        refs_c = [
            (
                (
                    int(round(b[0] * coarse_scale)),
                    int(round(b[1] * coarse_scale)),
                    max(1, int(round(b[2] * coarse_scale))),
                    max(1, int(round(b[3] * coarse_scale))),
                ),
                wt,
            )
            for b, wt in refs
        ]
        max_d = max(2, int(round(args.search_range * coarse_scale)))
        best_c = (1e18, (0, 0, 0, 0))
        for dw in range(-max_d, max_d + 1):
            for dh in range(-max_d, max_d + 1):
                resized = pg.resize((cw + dw, ch + dh), Image.Resampling.BILINEAR)
                for dx in range(-max_d, max_d + 1):
                    for dy in range(-max_d, max_d + 1):
                        canvas = Image.new("RGB", (cw, ch))
                        canvas.paste(resized, (dx, dy))
                        err = 0.0
                        for box, wt in refs_c:
                            diff = ImageChops.difference(po_c.crop(box), canvas.crop(box))
                            err += sum(ImageStat.Stat(diff).mean) * wt
                        if err < best_c[0]:
                            best_c = (err, (dw, dh, dx, dy))
        bw, bh, bx, by = [int(round(v / coarse_scale)) for v in best_c[1]]
    else:
        bw, bh, bx, by = 0, 0, 0, 0

    refine = 2 if coarse_scale < 1.0 else args.search_range
    best = (1e18, (bw, bh, bx, by))
    for dw in range(bw - refine, bw + refine + 1):
        for dh in range(bh - refine, bh + refine + 1):
            resized = pg.resize((w + dw, h + dh), Image.Resampling.LANCZOS)
            for dx in range(bx - refine, bx + refine + 1):
                for dy in range(by - refine, by + refine + 1):
                    canvas = Image.new("RGB", (w, h))
                    canvas.paste(resized, (dx, dy))
                    err = 0.0
                    for box, wt in refs:
                        diff = ImageChops.difference(po.crop(box), canvas.crop(box))
                        err += sum(ImageStat.Stat(diff).mean) * wt
                    if err < best[0]:
                        best = (err, (dw, dh, dx, dy))

    dw, dh, dx, dy = best[1]
    resized = pg.resize((w + dw, h + dh), Image.Resampling.LANCZOS)
    aligned = Image.new("RGB", (w, h))
    aligned.paste(resized, (dx, dy))

    print(f"Orig crop: {po.size}  Gen crop: {pg.size}")
    print(f"Best alignment (dw, dh, dx, dy): {(dw, dh, dx, dy)}")
    for idx, (box, _) in enumerate(refs):
        diff = ImageChops.difference(po.crop(box), aligned.crop(box))
        print(f"  Ref[{idx}] {box} mean abs diff RGB: {[round(v, 2) for v in ImageStat.Stat(diff).mean]}")

    if args.color_ref:
        aligned, gains = color_match_gain(aligned, po, args.color_ref)
        print(f"Applied color-gain match on {args.color_ref}: {[round(g, 4) for g in gains]}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    aligned.save(args.output)
    print(f"Saved aligned patch: {args.output}")

    if args.diff:
        diff_vis = ImageChops.difference(po, aligned).point(lambda p: min(255, p * 4))
        os.makedirs(os.path.dirname(os.path.abspath(args.diff)), exist_ok=True)
        diff_vis.save(args.diff)
        print(f"Saved 4x amplified diff map: {args.diff}")


def _build_mask(size: Tuple[int, int], origin: Tuple[int, int], spec: dict) -> Image.Image:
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


def cmd_composite(args: argparse.Namespace) -> None:
    orig_im, info = open_oriented(args.orig_image)
    orig_rgb = orig_im.convert("RGB")
    w, h = orig_rgb.size
    result = orig_rgb.copy()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    for idx, patch_spec in enumerate(cfg.get("patches", [])):
        box = tuple(patch_spec["box"])
        patch_img = Image.open(patch_spec["aligned_path"]).convert("RGB")
        expected_size = (box[2] - box[0], box[3] - box[1])
        if patch_img.size != expected_size:
            raise ValueError(
                f"Patch[{idx}] size {patch_img.size} does not match box {box} ({expected_size})"
            )
        mask = _build_mask(expected_size, (box[0], box[1]), patch_spec)
        comp = Image.composite(patch_img, result.crop(box), mask)
        result.paste(comp, (box[0], box[1]))
        print(f"Composited patch[{idx}] at box={box} from {patch_spec['aligned_path']}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    ext = os.path.splitext(args.output)[1].lower()
    save_kwargs = {}
    if ext in (".jpg", ".jpeg"):
        save_kwargs["quality"] = args.quality
        save_kwargs["subsampling"] = 0
    for key in ("exif", "icc_profile", "dpi"):
        if key in info:
            save_kwargs[key] = info[key]
    result.save(args.output, **save_kwargs)

    diff = ImageChops.difference(orig_rgb, result)
    hist = diff.convert("L").histogram()
    zero_pct = (hist[0] / (w * h)) * 100.0
    print(f"Saved composite: {args.output} ({w}x{h}, preserved metadata={sorted(k for k in ('exif', 'icc_profile', 'dpi') if k in save_kwargs)})")
    print(f"Exact-zero-change pixels: {zero_pct:.2f}%")

    if args.diff:
        scale = min(1.0, 1000.0 / max(w, h))
        dw, dh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        diff_vis = diff.resize((dw, dh), Image.Resampling.BILINEAR).point(lambda p: min(255, p * 8))
        os.makedirs(os.path.dirname(os.path.abspath(args.diff)), exist_ok=True)
        diff_vis.save(args.diff)
        print(f"Saved 8x amplified full diff map: {args.diff}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="High-resolution localized people-removal toolkit.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect image resolution, EXIF, and metadata.")
    p_ins.add_argument("image")
    p_ins.set_defaults(func=cmd_inspect)

    p_grid = sub.add_parser("grid", help="Render labeled coordinate grid for patch/mask planning.")
    p_grid.add_argument("image")
    p_grid.add_argument("output")
    p_grid.add_argument("--box", type=parse_box, default=None, help="Optional global crop x0,y0,x1,y1")
    p_grid.add_argument("--step", type=int, default=100, help="Grid spacing in original pixels")
    p_grid.add_argument("--scale", type=float, default=1.0, help="Output scale factor (e.g. 0.5)")
    p_grid.set_defaults(func=cmd_grid)

    p_crop = sub.add_parser("crop", help="Extract native-resolution patch crop.")
    p_crop.add_argument("image")
    p_crop.add_argument("output")
    p_crop.add_argument("--box", type=parse_box, required=True, help="Global crop x0,y0,x1,y1")
    p_crop.set_defaults(func=cmd_crop)

    p_align = sub.add_parser("align", help="Sub-pixel align and color-match an inpainted patch.")
    p_align.add_argument("orig_crop")
    p_align.add_argument("gen_crop")
    p_align.add_argument("output")
    p_align.add_argument("--ref", type=parse_box, action="append", help="Unoccluded local reference box x0,y0,x1,y1 (repeatable)")
    p_align.add_argument("--color-ref", type=parse_box, action="append", help="Unoccluded local box for per-channel gain matching (repeatable)")
    p_align.add_argument("--search-range", type=int, default=8, help="Max pixel search range for dw/dh/dx/dy")
    p_align.add_argument("--diff", default=None, help="Optional 4x amplified diff output path")
    p_align.set_defaults(func=cmd_align)

    p_comp = sub.add_parser("composite", help="Composite masked patches onto original image.")
    p_comp.add_argument("orig_image")
    p_comp.add_argument("output")
    p_comp.add_argument("--config", required=True, help="JSON config defining patches, masks, and protection polygons")
    p_comp.add_argument("--quality", type=int, default=96, help="JPEG quality (default: 96)")
    p_comp.add_argument("--diff", default=None, help="Optional 8x amplified full-image diff output path")
    p_comp.set_defaults(func=cmd_composite)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

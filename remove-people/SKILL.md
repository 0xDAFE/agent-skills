---
name: remove-people
description: Removes foreground and background people (and their cast shadows/belongings) from photographs while preserving maximum native resolution, sharpness, camera grain, color grading, full metadata (EXIF/ICC/XMP/IPTC), and bit-exact original JPEG blocks outside edited regions using localized native-density patch inpainting, sub-pixel registration, edge-guided auto-masking, multi-band pyramid blending, and lossless MCU splicing.
---

# High-Resolution People Removal (`remove-people`)

Use this skill whenever a user asks to remove people (or similar unwanted subjects) from a photograph without altering anything else—especially on high/native-resolution camera exports (`12–60+ MP`), where original framing, sharpness, photographic grain, metadata (`EXIF`/`ICC`/`XMP`/`IPTC`), and bit-exact untouched pixels must be preserved.

> **Core principle:** Never pass a full high-resolution photograph directly through a `~1 MP` image generator and return that output, and never re-encode an entire JPEG at generic quality settings after editing a small region. Instead:
> 1. Extract localized native-resolution crops (`>= 1.0×` pixel density, using `16:9` / `9:16` / `3:2` / `4:3` / `1:1` to minimize API calls).
> 2. Inpaint only those crops in parallel with strict structural and landmark constraints.
> 3. Run `patch_toolkit.py auto-apply` to perform continuous sub-pixel registration, edge-guided human + shadow auto-masking, spatially-varying color matching, multi-band pyramid blending, camera grain restoration, and **lossless `jpegtran -drop` MCU bitstream splicing** onto the untouched original.

---

## Bundled Adaptive Helper Script

Retrieve `scripts/patch_toolkit.py` using `get_skill_resources` (or run it directly from the skill directory). It uses an **adaptive dual-tier design**:

- **Full Tier (automatic when `numpy` + `cv2` are installed):** Automatic ICC color-space normalization (`sRGB` generator output -> `Adobe RGB` / `Display P3` source gamut), 6-DOF outlier-trimmed sub-pixel IRLS alignment (`~110 ms`, no `--ref` needed), 6D Joint Guided-Filter + drift-calibrated CIE Lab hysteresis + shadow-ratio auto-masking, prior-regularized spatially-varying illumination/color matching (`sigma=64 px`), simultaneous interior-margin-weighted multi-patch overlap fusion, 3-level core-clamped Burt-Adelson Laplacian pyramid blending (zero narrow-shadow ghosting), and `16×16` lowest-decile block-MAD camera sensor grain synthesis.
- **Pure-Pillow Fallback Tier (automatic when only `PIL` is installed):** Automatic ICC gamut normalization + continuous sub-pixel Lanczos coordinate-descent alignment (`~100 ms`, `60×` faster than brute force, zero black borders) + drift-calibrated morphological hysteresis auto-masking + simultaneous multi-patch overlap cross-fading.
- **Lossless JPEG & Metadata Layer (both tiers):** Uses hierarchical MCU-snapped `jpegtran -copy all -drop` splicing when `jpegtran` (`libjpeg-turbo-progs`) is on `PATH`—preserving **100% bit-exact original DCT blocks (`99.99 dB`)** outside tight person masks and **100% of `EXIF`, `ICC`, `XMP` (Lightroom/Capture One), and `APP13` (`IPTC`) tags** with zero file-size bloat. Falls back cleanly to matched source quantization tables + `XMP`/`APP13` forwarding when `jpegtran` is absent.
- *Tip:* `inspect` prints the active tier. If `numpy`/`opencv-python-headless` or `jpegtran` are missing and environment setup is permitted, installing them unlocks the full tier, though pure `Pillow` works out of the box.

### Subcommands

- `inspect <image>` — reports dimensions, megapixels, EXIF orientation, JPEG subsampling & MCU grid (`8×8`, `16×8`, `16×16`), metadata blocks, active runtime tier, and downscaling warnings (`<= 1024 px`).
- `grid <image> <out.png> [--box x0,y0,x1,y1] [--step 100] [--scale 0.5]` — renders a high-contrast coordinate grid with dark-pill edge and interior labels.
- `crop <image> <out.png> --box x0,y0,x1,y1` — extracts a native-resolution, EXIF-oriented patch crop.
- `auto-apply <orig_image> <out_image> --patch x0,y0,x1,y1:<gen_patch> [...] [--roi ...] [--keep-box ...] [--diff out_diff.png] [--save-masks-dir dir]` — **primary zero-config post-generation pipeline**.
- `align <orig_crop> <gen_crop> <out_aligned.png> [--ref ...] [--color-ref ...] [--diff out_diff.png]` — standalone sub-pixel alignment for manual inspection or surgical override workflows.
- `composite <orig_image> <out_image> --config composite.json [--blend {auto,multiband,alpha}] [--diff out_diff.png]` — surgical manual mask override (`rounded_rect`, `rect`, `ellipse`, `polygon`, `protect_polygons`) with multi-band blending and lossless JPEG splicing.

---

## Step-by-Step Workflow

### Step 1: Inspect the Source File & Catch Uploader Downscaling

1. View the image with `view_file` and run:
   ```bash
   python3 patch_toolkit.py inspect <input_image>
   ```
2. **Check for attachment downscaling:** Chat uploaders frequently downscale raw image attachments to `<= 1024 px` and strip metadata.
   - If high-resolution output is expected and the staged image is `<= 1024 px`, tell the user immediately and ask them to attach the original inside a **`.zip` archive**.
   - If the input is a `.zip`, extract it, clean up `__MACOSX` artifacts if present, and run `inspect` on the extracted photo.

### Step 2: Map Subjects, Shadows, Landmarks, & Clean Corridors

1. Render a high-contrast coordinate grid over the affected band (or full image if people are scattered):
   ```bash
   python3 patch_toolkit.py grid <input_image> scratch/grid.png --box x0,y0,x1,y1 --step 100 --scale 0.5
   ```
2. View `scratch/grid.png` and inventory:
   - **All target people** (foreground pedestrians, distant tiny figures, partial limbs/shoes peeking behind objects) and any **people to keep** if the user requested selective removal.
   - **Cast shadows** on pavement/tiles/walls and personal belongings (bags, strollers).
   - **Foreground occluders & rigid landmarks** adjacent to or partially behind people (wrought-iron gates, railings, street signs, hydrants, poles).
   - **Empty vertical/horizontal corridors** (tree trunks, pillars, open pavement gaps) where adjacent patches can split cleanly without clipping any limb or shadow.

### Step 3: Plan Native-Density (`>= 1.0×`), Non-Splitting Patches

Choose crop boxes matching supported `generate_image` `AspectRatio` values so generated outputs (`~1024–1408 px` long edge) stay **`>= 1.0×`–`1.3×` oversampled** relative to native pixels:

| `AspectRatio` | Typical Gen Size | Recommended Native Crop Size | Best Use Case |
| :--- | :--- | :--- | :--- |
| `16:9` / `9:16` | `~1376×768` / `768×1376` | `<= 1220×686` / `686×1220` | Wide horizontal street/plaza bands or tall standing figures (cuts patch count by ~33%) |
| `3:2` / `2:3` | `~1264×848` / `848×1264` | `<= 1120×746` / `746×1120` | Medium pedestrian clusters with ground shadow margin |
| `4:3` / `3:4` | `~1200×896` / `896×1200` | `<= 1040×780` / `780×1040` | Compact groups near architectural frames |
| `1:1` | `~1024×1024` | `<= 900×900` | Isolated single subject + cast shadow |

Follow these verified patch-planning rules:
1. **Never split a person or shadow across two patch borders:** Terminate multi-patch splits down empty corridors (e.g., a bare tree trunk or clean pavement strip) with `30–60 px` overlap on clean background.
2. **Leave `>= 10–20%` unoccluded geometric anchors** (tile joints, curbs, horizons, frames, bark) around the subjects so the generator preserves exact perspective and `auto-apply` has rich registration features.
3. **Avoid two proven anti-patterns:**
   - *Do not* use a single undersampled `< 0.9×` wide crop across a `2000+ px` crowd band (causes `16–19%` immediate Nyquist micro-texture loss on stone/foliage).
   - *Do not* stack multiple strips into a single `4:3` / `1:1` sprite-sheet mosaic unless each strip (subject + anchor margins) is `<= 350 px` tall; taller pedestrians get clipped or vertically undersampled.
4. Extract each crop:
   ```bash
   python3 patch_toolkit.py crop <input_image> scratch/patch1_orig.png --box x0,y0,x1,y1
   ```

### Step 4: Inpaint Patches in Parallel with Strict Fidelity Constraints

Invoke `generate_image` in parallel across patches with `ImagePaths: [".../scratch/patchN_orig.png"]` and the exact matching `AspectRatio`.

Include these explicit instructions in every prompt:
- Enumerate the specific people, distant background figures, belongings, and cast shadows to remove in **that** crop (and explicitly state any people that must remain untouched if doing selective removal).
- Specify the exact natural background to continue behind them (perspective mortar/tile lines, curb height, fallen leaves, tree trunks, brickwork).
- **Partially occluded landmarks:** If a person partially overlaps a rigid non-person landmark (e.g., a circular street sign, bench, railing, hydrant), instruct the model to reconstruct only the occluded portion in place **without** moving, resizing, or deleting the landmark.
- Forbid cropping, shifting, recoloring, relighting, denoising/smoothing, or inventing new objects.

### Step 5: Run Zero-Config `auto-apply` (or Surgical Manual Override)

1. **Standard & Selective Removal (`auto-apply` — Primary Path):**
   Pass all `x0,y0,x1,y1:<gen_patch_path>` pairs in a single call:
   ```bash
   python3 patch_toolkit.py auto-apply <input_image> <output_image> \
     --patch 528,3716,1744,4400:/abs/path/gen_patch1.jpg \
     --patch 1690,3730,2810,4360:/abs/path/gen_patch2.jpg \
     --save-masks-dir scratch/masks \
     --diff scratch/final_diff.png
   ```
   - **Selective removal / ROI control:**
     - Add `--keep-box x0,y0,x1,y1` (repeatable, global coordinates) to lock specific people or delicate landmarks at `100%` original pixels.
     - Add `--roi x0,y0,x1,y1` (repeatable, global coordinates) to restrict auto-mask seed detection to target subject zones if the generator subtly altered distant background areas.
   - Check the printed `anchor_MAD` (`<= 6–8` indicates crisp sub-pixel lock; if `> 9.0` or structural lines shifted in `scratch/masks/patchN_align_diff4x.png`, regenerate that patch before delivering).

2. **Surgical Manual Override (`align` + `composite` — Fallback Path):**
   Use manual `composite.json` shapes only when custom hand-crafted polygon boundaries are needed (e.g., intertwined crowds or unusual foreground matting):
   ```bash
   python3 patch_toolkit.py align scratch/patch1_orig.png <gen_patch1.jpg> scratch/patch1_aligned.png --diff scratch/patch1_diff.png
   python3 patch_toolkit.py composite <input_image> <output_image> --config scratch/composite.json --diff scratch/final_diff.png
   ```
   `composite.json` format (global image coordinates; `multiband`, `color_field`, and `grain_match` default to `true` when Full Tier is active):
   ```json
   {
     "patches": [
       {
         "box": [528, 3716, 1744, 4400],
         "aligned_path": "/abs/path/scratch/patch1_aligned.png",
         "feather": 8,
         "protect_feather": 2.0,
         "shapes": [
           {"type": "rounded_rect", "box": [648, 3835, 845, 4345], "radius": 20}
         ],
         "protect_polygons": [
           [[528, 3716], [648, 3716], [642, 4400], [528, 4400]]
         ]
       }
     ]
   }
   ```
   Supported shape types: `rounded_rect`, `rect`, `ellipse`, `polygon`.

### Step 6: `1:1` Native Zoom & Verified On-Disk QA Before Delivery

Always verify **before** delivering to the user:
1. Extract `1:1` native-resolution QA crops (`~600–900 px` wide via `crop`) over every edited zone and inspect them with `view_file` for:
   - Any missed distant person, shoe, bag, or faint cast shadow tail.
   - Zero double-edges on straight structural lines (paver joints, curbs, railings) or partially occluded signs.
   - Zero bleed across adjacent foreground occluders (iron gates, poles, frames) and natural grain continuity across flat stone/wall/sky surfaces.
2. Inspect `scratch/final_diff.png` (`8×` amplified **on-disk** diff) and verify that **`Verified-On-Disk` `Exact-zero-change RGB pixels`** is high (`typically > 90–98%`), confirming bit-exact preservation outside the removed subjects.
3. Save the final full-resolution file alongside the original (e.g., `<stem>_no_people.<ext>`), copy any preview/comparison visuals to the artifact directory if presenting an artifact, and concisely report output dimensions, file size, preserved metadata, and verified on-disk untouched-pixel percentage.

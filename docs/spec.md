# oniazusa Spec

## Command

```bash
oniazusa INPUT [OPTIONS]
```

`INPUT` may be a file or a directory.

Supported extensions in directory mode:

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`
- `.webp`

## Output behavior

- single file mode (`kizuato`): defaults to `<stem>_kizuato<suffix>`
- single file mode (`three-tone`): defaults to `<stem>_three_tone<suffix>`
- directory mode: defaults to `<input>/oniazusa_out/`

## Options

### `--tint`

Preset tint palette.

Current choices:

- `green`
- `yellow`
- `blue`
- `purple`

### `--levels`

Controls the quantization granularity used during ordered dithering.

- lower values increase posterization
- higher values preserve more tonal variation

### `--pre-blur`

Gaussian blur sigma applied to the grayscale working image before ordered dithering.

This exists because raw gradients usually look harsh when sent directly into a visible grid.

### `--working-width`

Normalise the input to the PC-98 reference resolution before dithering.

- type: integer, default: `640`
- inputs wider than this are resized down to this width (aspect ratio preserved) before any other processing; the Bayer downscale factor is then applied to the working size, and the result is upscaled back to the original input size
- inputs at or below this width are processed as they are (never upscaled)
- because the working width is fixed, the number of dither cells across the image — and therefore the grain — no longer depends on the input resolution: a 1280px-wide photo gets the same grain structure as a 640px-wide one instead of giant dots
- via the Python API, `working_width=None` disables normalisation (CLI always passes an integer)

### `--glow`

Glow-like blend ratio applied after pre-blur and before dithering.

This helps create smoother large-scale tonal flow before the Bayer pattern becomes visible.

### `--mode`

Processing mode. Controls which rendering pipeline is used.

- `kizuato` (default): general multi-level Bayer dithering mapped to a tinted palette
- `three-tone`: intentional 3-level palette with bright / dark / outline tones

The `--levels` option applies only to `kizuato` mode. In `three-tone` mode it is ignored.

## Processing pipeline

### kizuato (default)

0. normalise inputs wider than `--working-width` (default 640) down to that width
1. preprocessing (see Preprocess modes; `none` applies no filtering)
2. grayscale blur plus Canny edge extraction
3. soft edge darkening overlay
4. slight blur to blend preprocessed image
5. downscale to a low-resolution working canvas (scale relative to the working size)
6. convert to grayscale
7. smooth tonal gradients with Gaussian blur and glow-like blending
8. ordered Bayer dithering with highlight-sensitive strength
9. map grayscale to a tinted palette
10. nearest-neighbor upscale to restore visible pixel structure

### three-tone

0. normalise inputs wider than `--working-width` (default 640) down to that width
1. preprocessing (see Preprocess modes; `none` applies no filtering)
2. grayscale blur plus Canny edge extraction
3. soft edge darkening overlay
4. slight blur to blend preprocessed image
5. downscale to a fixed low-resolution working canvas (scale=0.12 of the working size)
6. convert to grayscale
7. smooth tonal gradients with Gaussian blur and glow-like blending
8. 3-level quantization at thresholds t1=0.45, t2=0.72 (bright / dark / outline)
9. ordered Bayer dithering applied only within ±0.12 transition bands around each threshold
10. map each level to preset BGR colors (bright_bgr / dark_bgr / outline_bgr)
11. nearest-neighbor upscale to restore visible pixel structure

## Failure behavior

- directory mode with no supported files exits with status 1
- unreadable input raises an error

## Outline strategies

Available via `--outline-strategy` (kizuato mode only). Controls how edges are rendered.

| Strategy | Description |
|---|---|
| `edge-overlay` | (default) Canny edges darkened 50% and overlaid on the full-resolution image before downscaling. Explicit edge layer. |
| `edge-bias` | After downscaling, the edge proximity map is subtracted from the grayscale channel (bias −0.2). No separate edge layer. |
| `dither-density` | Edge proximity amplifies dither strength (+0.6), increasing dot density near edges without changing tone. |
| `threshold-shift` | Grayscale is shifted darker near edges (−0.15) before quantization, pulling edge-adjacent pixels toward darker tones. |

### `--compare`

Run all 4 strategies in one pass and save both individual images and a side-by-side collage:

```bash
oniazusa photo.jpg --compare
# outputs: photo_compare_edge-overlay.png, photo_compare_edge-bias.png,
#          photo_compare_dither-density.png, photo_compare_threshold-shift.png,
#          photo_compare.png  (horizontal collage, max 4000px wide)
```

Works in both single-file and directory (batch) modes. When `--compare` and `--outline-strategy` are both specified, `--compare` takes precedence.

## Preprocess modes

Available via `--preprocess` (kizuato and three-tone modes). Applied before the main pipeline.

| Mode | Description |
|---|---|
| `none` | (default) No filtering at all; the input is passed through unchanged so fine detail is preserved. |
| `denoise` | `fastNlMeansDenoisingColored` then bilateral x1. Reduces noise before flattening. |
| `flatten` | Stronger bilateral (sigmaColor=150) x2 for texture suppression. |
| `illustration` | Bilateral x1 then CLAHE on LAB-L channel for contrast enhancement. |

### `--compare-preprocess`

Run all 4 preprocess modes in one pass and save both individual images and a side-by-side collage.
Always uses kizuato mode with edge-overlay outline strategy.

```bash
oniazusa photo.jpg --compare-preprocess
# outputs: photo_preprocess_none.png, photo_preprocess_denoise.png,
#          photo_preprocess_flatten.png, photo_preprocess_illustration.png,
#          photo_preprocess_compare.png  (horizontal collage, max 4000px wide)
```

When `--compare-preprocess` is specified, it takes precedence over `--preprocess` and `--compare`.

### `--strategy`

Select which three-tone strategy candidate to use when `--mode three-tone` is active.

Choices: `A` (default), `B`, `C`, `D`, `E`.

Ignored when `--mode kizuato` is used.

| Strategy | Description |
|---|---|
| `A` | (default) edge-overlay on full-res, then smooth → quantize → dither in transition bands |
| `B` | A + force outline_bgr on Canny-edge pixels after quantization |
| `C` | A + darken grayscale field near edges before quantization (natural edge darkening) |
| `D` | A + amplify dither band near edges (screen-tone density suggests edges) |
| `E` | A + locally shift t1/t2 thresholds near edges (bias toward darker tone near edges) |

### `--compare-strategy`

Run all 5 three-tone strategy candidates (A–E) in one pass and save individual images plus a side-by-side collage.
Only meaningful with `--mode three-tone`; ignored in kizuato mode.

```bash
oniazusa photo.jpg --mode three-tone --compare-strategy
# outputs: photo_strategy_A.png, photo_strategy_B.png, photo_strategy_C.png,
#          photo_strategy_D.png, photo_strategy_E.png,
#          {stem}_strategy_compare.png  (horizontal collage, max 4000px wide)
```

Works in both single-file and directory (batch) modes.

<!-- Update this section with the chosen strategy after visual review. -->

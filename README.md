# oniazusa

[![CI](https://github.com/kako-jun/oniazusa/actions/workflows/ci.yml/badge.svg)](https://github.com/kako-jun/oniazusa/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/oniazusa.svg)](https://pypi.org/project/oniazusa/) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p>
  <a href="https://nostalgic.llll-ll.com"><img src="https://api.nostalgic.llll-ll.com/visit?action=increment&id=github-1429021c&format=image&theme=github" alt="Visitors" align="middle"></a>
  <a href="https://nostalgic.llll-ll.com/yokoso"><img src="https://api.nostalgic.llll-ll.com/yokoso?action=get&id=github-1429021c&format=image" alt="Welcome" align="middle"></a>
</p>

<p>
  <a href="https://idle-agent-hub.llll-ll.com/"><img src="https://idle-agent-hub.llll-ll.com/badge/navy.webp" width="160" alt="Spare tokens? (idle-agent-hub)"></a>
</p>

Transform photos into visual-novel backgrounds inspired by Leaf's *Kizuato* (`痕`) style.

`oniazusa` is a standalone CLI for testing the mood, tint, pixel structure, and screen-tone
feel of low-resolution, memory-like backgrounds before they are folded into `skirts-colour`.
It is also expected to act as reusable image-processing infrastructure for other tools.

## Why oniazusa?

The target is not "anime filter" in the broad web sense. The tool is trying to capture a
specific late-90s visual-novel background feeling: reduced detail, tinted paper-like light,
and dithered depth instead of photographic realism.

That means the output style matters, but interface stability matters too, because this tool is
meant to be called from `name-name`-based workflows and other repos.

## Install

```bash
uv tool install oniazusa
```

Or from source:

```bash
git clone https://github.com/kako-jun/oniazusa.git
cd oniazusa
uv sync --group dev
uv run oniazusa --help
```

## Usage

### Single image

```bash
oniazusa photo.jpg -o background.png
```

### Batch processing

```bash
oniazusa ./photos/ -o ./backgrounds/
```

### Change tint and dithering levels

```bash
oniazusa photo.jpg --tint green --levels 24 -o background.png
```

### Shape the gradient before the visible grid

```bash
oniazusa photo.jpg --pre-blur 1.8 --glow 0.24 -o background.png
```

### Keep the dither grain at the PC-98 reference size

Inputs wider than `--working-width` (default 640) are normalised down to that
width before dithering, so high-resolution photos get the same grain as
640px-wide ones instead of giant dots:

```bash
oniazusa photo.jpg --working-width 640 -o background.png
```

## Current behavior

- optional preprocessing to flatten texture while preserving edges (`--preprocess none`, the default, applies no filtering)
- normalisation to the PC-98 reference width (`--working-width`, default 640) before dithering, so the grain does not depend on the input resolution
- soft edge overlay from Canny outlines
- Gaussian blur plus glow-like smoothing before ordered grid dithering
- heavy downscale then ordered Bayer dithering
- tint mapping through a limited preset palette
- nearest-neighbor upscale for visible dot structure

The CLI is only the first surface. The underlying behavior should remain stable enough for
other tools to depend on it.

## Limitations

- foreground and background are processed uniformly
- tint presets are still rough and not yet matched against real reference scenes
- `--preprocess` supports `none` (default), `denoise`, `flatten`, `illustration` modes; use `--compare-preprocess` to compare all modes side by side

## Development

```bash
uv sync --group dev
uv run ruff check .
uv run pytest
```

## Documentation

- [docs/overview.md](docs/overview.md) — artistic target and scope
- [docs/spec.md](docs/spec.md) — CLI and filter steps
- [docs/roadmap.md](docs/roadmap.md) — quality gaps and next work
- [CLAUDE.md](CLAUDE.md) — AI-facing internal guide

## Contributing

Issues and pull requests are welcome. Contributions are under the MIT License.

## Author

kako-jun

- https://llll-ll.com
- https://github.com/kako-jun

## License

[MIT](LICENSE)

Third-party materials (code, fonts, images, data) remain under their own licenses.

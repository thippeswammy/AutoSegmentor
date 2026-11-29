# Changelog

All notable changes to **AutoSegmentor** are tracked here and in [`CHANGELOG.md`](https://github.com/thippeswammy/AutoSegmentor/blob/master/CHANGELOG.md).

---

## v3.0.1 — PyPI Distribution & Modern Studio Refresh

### Highlights
- **PyPI release**: `pip install autosegmentor` works standalone without cloning the repository, bundling `sam2`, `sam2_configs`, and `cotracker` via `setup.py` `package_dir` mappings.
- **Cross-platform package structure**: Normalized the package directory casing (`autosegmentor/`) so Linux, Windows, and macOS imports, `pytest`, and packaging work identically out of the box.
- **Midnight Slate Studio UI**: Upgraded `autosegmentor/ui/UITheme.py`, `SetupDialog`, `AnnotationWindow`, and `ExportDialog` with a cohesive Midnight Slate + Indigo/Cyan palette, custom checkboxes/radios/sliders, and cross-platform font stacks.
- **Unified checkpoint management**: Added `autosegmentor.models.model_info.checkpoints_dir()` (via `platformdirs`) and consolidated CoTracker checkpoint resolution into `CoTrackerPredictor.resolve_cotracker_checkpoint()`.
- **Documentation & GitHub Pages**: Redesigned the `thippeswammy.github.io/AutoSegmentor/` site with studio-framed LFS demo video showcases, a dedicated User Guide & verified Shortcuts page, and matching GitHub Wiki source pages (`wiki/`).

### Fixed
- Guarded optional Windows-only `pygetwindow` import and CUDA device print in `AutoSegmentorEngine.py` so CPU-only environments and CI test suites import cleanly.
- Removed unconditional `flash-attn` install from `requirements-core.txt` (available via `python install.py --cuda` or the `[cuda]` extra).
- Pinned CUDA-compatible PyTorch builds (`+cu118`) in `requirements-core.txt`.
- Replaced hardcoded Windows `F:/` paths in `DatasetManager/SyntheticEngine/config/default_config.yaml` with portable relative paths.

---

## v3.0.0 — Full Ecosystem Packaging & Bundled Demos

### Added
- Single-source versioning in `autosegmentor/_version.py` (`python run_main.py --version`).
- Dynamic multi-demo registry (`autosegmentor/tools/demo_registry.py`) with bundled `cat` (SAM2 + CoTracker3) and `road` (SAM2-only) demos plus `python run_main.py --demo list`.
- Full-HD showcase recordings in `assets/` via Git LFS (`AutoSegmenterCat.mp4`, `AutoSegmenterRoad.mp4`).
- `pyproject.toml`, `setup.py`, `requirements-core.txt`, and PyInstaller specs (`packaging/`) for Windows & Linux builds.
- One-shot cross-platform setup script (`install.py`).

---

## v2.0.0 — SAM2 + CoTracker3 Foundation

- Integrated Meta AI's SAM2 mask propagation with CoTracker3 learned keypoint tracking (plus Lucas-Kanade optical-flow fallback).
- Added Scalable Model Routing, dockable PyQt5 annotation UI, YOLO 3-in-1 dataset export, and the offline Synthetic Engine.

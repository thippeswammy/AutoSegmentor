# Changelog and Releases

Full Keep-a-Changelog history is also tracked in [`CHANGELOG.md`](https://github.com/thippeswammy/AutoSegmentor/blob/master/CHANGELOG.md).

---

## v3.0.1 — PyPI Distribution, Midnight Slate Studio & Showcase Split

### Added
- **Standalone PyPI package (`pip install autosegmentor`)**: Bundles `sam2`, `sam2_configs`, and `cotracker` via `setup.py` `package_dir` mappings with platform-appropriate cache checkpoint downloads (`platformdirs`).
- **Midnight Slate PyQt5 Studio Theme**: Upgraded `autosegmentor/ui/UITheme.py`, `SetupDialog`, `AnnotationWindow`, and `ExportDialog` with modern layered dark surfaces, Indigo/Cyan accents, custom checkboxes/radios/sliders, and cross-platform fonts.
- **Dedicated Live Showcase vs Documentation Hub**:
  - `thippeswammy.github.io/AutoSegmentor/` redesigned as a bespoke interactive product showcase with same-origin 1080p HTML5 video theater, clickable chapter markers, and searchable keyboard shortcuts explorer.
  - GitHub Wiki established as the single authoritative hub for installation, user guides, architecture, dataset management, and troubleshooting.
  - Animated WebP previews (`assets/cat_preview.webp`, `assets/road_preview.webp`) so demo previews animate natively inside GitHub README and Wiki.

### Fixed
- Renamed package directory from `AutoSegmentor/` to `autosegmentor/` so Linux, macOS, and Windows imports, packaging, and `pytest` work consistently.
- Guarded optional Windows-only `pygetwindow` import and import-time CUDA device query in `AutoSegmentorEngine.py`.
- Removed unconditional `flash-attn` from `requirements-core.txt` (now opt-in via `python install.py --cuda` or `[cuda]` extra) and pinned CUDA PyTorch builds.
- Consolidated CoTracker checkpoint resolution into `CoTrackerPredictor.resolve_cotracker_checkpoint()`.
- Replaced hardcoded Windows `F:/` paths in `DatasetManager/SyntheticEngine/config/default_config.yaml` with portable relative paths.

---

## v3.0.0 — Full Packaging & Bundled Demos

- Single-source versioning in `autosegmentor/_version.py` (`python run_main.py --version`).
- Dynamic multi-demo registry (`autosegmentor/tools/demo_registry.py`) with bundled `cat` and `road` demos (`--demo list`).
- One-shot cross-platform `install.py`, `pyproject.toml`, `setup.py`, and PyInstaller specs (`packaging/`).
- Full-HD demo recordings in `assets/` via Git LFS.

---

## v2.0.0 — SAM2 + CoTracker3 Foundation

- Integrated SAM2 mask propagation with CoTracker3 keypoint tracking (plus Lucas-Kanade fallback), Scalable Model Routing, dockable PyQt5 studio, YOLO 3-in-1 export, and offline Synthetic Engine.

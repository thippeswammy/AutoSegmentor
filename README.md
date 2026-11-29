<div align="center">

<img src="docs/assets/logo.svg" alt="AutoSegmentor Logo" width="76" height="76" />

# AutoSegmentor

**Turn raw video into YOLO-ready detection, segmentation, and pose datasets — with a handful of clicks.**

[![GitHub Stars](https://img.shields.io/github/stars/thippeswammy/AutoSegmentor?style=for-the-badge&logo=github&color=6366f1)](https://github.com/thippeswammy/AutoSegmentor)
[![PyPI](https://img.shields.io/pypi/v/autosegmentor?style=for-the-badge&logo=pypi&logoColor=white&color=38bdf8)](https://pypi.org/project/autosegmentor/)
[![Docs Site](https://img.shields.io/badge/Docs-github.io-0ea5e9?style=for-the-badge&logo=materialformkdocs&logoColor=white)](https://thippeswammy.github.io/AutoSegmentor/)
[![Wiki](https://img.shields.io/badge/GitHub-Wiki-8b5cf6?style=for-the-badge&logo=github&logoColor=white)](https://github.com/thippeswammy/AutoSegmentor/wiki)
[![Python](https://img.shields.io/badge/Python-3.10%2B-34d399?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-fbbf24?style=for-the-badge)](https://github.com/thippeswammy/AutoSegmentor)

[Documentation](https://thippeswammy.github.io/AutoSegmentor/) &bull;
[Demos](https://thippeswammy.github.io/AutoSegmentor/demos/) &bull;
[User Guide](https://thippeswammy.github.io/AutoSegmentor/user-guide/) &bull;
[Architecture](https://thippeswammy.github.io/AutoSegmentor/architecture/) &bull;
[Dataset Manager](https://thippeswammy.github.io/AutoSegmentor/dataset-manager/)

</div>

---

<div align="center">
<video controls preload="metadata" width="800" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/cat_poster.jpg">
  <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterCat.mp4" type="video/mp4">
</video>
<p><em>Full unedited session on <code>--demo cat</code>: SAM2 mask propagation + CoTracker3 5-point pose tracking + 3-in-1 YOLO export.</em></p>
</div>

**AutoSegmentor** is an end-to-end auto-labeling ecosystem that bridges raw video footage and structured computer vision datasets. By pairing Meta AI's **[Segment Anything Model 2 (SAM2)](https://github.com/facebookresearch/segment-anything-2)** with **[CoTracker3](https://github.com/facebookresearch/co-tracker)** inside a dockable **Midnight Slate PyQt5 Studio**, you click a few points on frame 0, propagate masks and pose skeletons across long videos in GPU-friendly batches, refine any drift interactively, and export detection, instance segmentation, and pose datasets in a single keystroke.

---

## ✨ Key Capabilities

| Capability | Description |
| :--- | :--- |
| **Midnight Slate Desktop Studio** | Modern PyQt5 UI with dockable/floatable panels (**Annotation**, **Processing**, **Log**), corner zoom magnifier, live mask opacity slider, and undo/redo history. |
| **SAM2 Temporal Masking** | Propagate pixel-accurate multi-class masks across batches with bounding-box auto-refinement and debounced live single-frame previews. |
| **CoTracker3 Pose Tracking** | High-precision learned keypoint tracking with occlusion visibility flags and a Lucas-Kanade optical-flow fallback. |
| **Scalable Model Routing** | Route individual clicks to SAM2, CoTracker3, or both (`Shift+S` / `Shift+P` / `Ctrl+Shift+Click`), with optional Auto-Shift Instance progression. |
| **Async GPU Engine** | Background `QThread` execution (`PreviewThread` + `BatchProcessorThread`) with per-stage checklists and rolling ETA keeps the UI responsive. |
| **3-in-1 YOLO Export + Synthesis** | Press `Ctrl+E` to export **detection (bbox)**, **instance segmentation (polygon)**, and **pose (keypoints)** together — plus an offline **Synthetic Engine** for copy-paste and occlusion augmentation. |

---

## 🚀 Quickstart

Tested on **Windows 11** and **Ubuntu 22.04 / 24.04**. See the full **[Installation Guide →](https://thippeswammy.github.io/AutoSegmentor/installation/)** for prerequisites, manual steps, and troubleshooting.

### Option 1 — Full Repository (Recommended — includes Demos & Dataset Manager)

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
python install.py
python run_main.py --demo cat
```

`install.py` handles Python verification, git submodules, dependencies, SAM2 + CoTracker3 checkpoint downloads, and a GPU/CUDA diagnostic in one cross-platform command (run `python install.py --help` for step flags).

### Option 2 — Standalone PyPI Package (Annotation Engine)

```bash
pip install autosegmentor
```

Bundles both **SAM2** and **CoTracker3** packages directly without cloning the repo. Download model checkpoints to your user cache with `python install.py --checkpoints-only`. *(Bundled demos and `DatasetManager/` remain git-clone-only for now.)*

---

## 🎬 Bundled Demos

```bash
python run_main.py --demo list           # cat, road
python run_main.py --demo cat            # SAM2 masks + CoTracker3 5-keypoint pose + YOLO export
python run_main.py --demo road           # SAM2 multi-object segmentation (mask-only)
```

The **`road`** demo (dashcam SAM2 segmentation without pose tracking):

<div align="center">
<video controls preload="metadata" width="800" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/road_poster.jpg">
  <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterRoad.mp4" type="video/mp4">
</video>
</div>

**Using your own video?** Drop it into `workspace/VideoInputs/` and run `python run_main.py` (without `--demo`). The **Setup Launchpad** opens so you can select videos, configure SAM2/CoTracker3, tune batch size, and define custom pose keypoints. See **[Demos & Video Showcase →](https://thippeswammy.github.io/AutoSegmentor/demos/)**.

---

## ⌨️ Annotation Controls

Press **`H`** inside the studio at any time for the built-in interactive shortcut overlay. Full reference in the **[User Guide →](https://thippeswammy.github.io/AutoSegmentor/user-guide/)**.

| Action | Control |
| :--- | :--- |
| **Add Foreground / Background Point** | `Ctrl + Left Click` / `Ctrl + Right Click` |
| **Mask-Only Point (Skip Pose Skeleton)** | `Ctrl + Shift + Left Click` / `Ctrl + Shift + Right Click` |
| **Move Point / Fix Drifted Keypoint** | `Shift + Left Click` drag |
| **Delete Point / Toggle Visibility** | `Right Click` on point → context menu |
| **Pan / Zoom Canvas** | `Left Click` or `Middle Click` drag / `+`, `-`, Scroll |
| **Navigate Frames (Hold to Scroll)** | `A` / `D` or `←` / `→` |
| **Batch Navigation** | `[` / `]` |
| **Switch Class (1–9) / Instance** | Keys `1`–`9` / `Tab` (Next), `Shift + Tab` (Prev) |
| **Model Routing (SAM / Pose / All / None)** | `Shift + S` / `Shift + P` / `Shift + A` / `Shift + N` |
| **Toggle Mask / Crosshair / Grid / Zoom** | `M` / `C` / `G` / `Z` |
| **Undo / Redo / Reset Frame** | `Ctrl + Z` (or `U`) / `Ctrl + Y` / `R` |
| **Process Current Batch** | `Enter` |
| **Save Progress / Export YOLO Dataset** | `Ctrl + S` / `Ctrl + E` |

---

## 🏗️ Project Structure

Full call flow, Mermaid system diagram, and threading breakdown in the **[Architecture Guide →](https://thippeswammy.github.io/AutoSegmentor/architecture/)**.

```text
AutoSegmentor/
├── run_main.py                  # Main CLI & GUI launcher (--demo, --version)
├── install.py                   # One-shot cross-platform setup & GPU diagnostic
├── autosegmentor/               # Core Python package
│   ├── core/                    # AutoSegmentorEngine orchestrator
│   ├── ui/                      # PyQt5 Midnight Slate studio (MainWindow, SetupDialog, SidePanel, UITheme)
│   ├── models/                  # SAM2 & CoTracker3 / LK wrappers + checkpoint resolver
│   ├── file_management/         # Frame extraction, mask processing, overlays, PoseExporter, VideoCreator
│   ├── tools/                   # Bootstrap, demo_registry, pose visualizers & exporters
│   └── tests/                   # Unit, integration, and PyQt5 UI test suites (pytest)
├── DatasetManager/              # Decoupled YOLO 3-in-1 exporter & offline Synthetic Engine
├── workspace/                   # User workspace (VideoInputs, configs, working_dir, outputs)
├── external/                    # Vendored SAM2 + CoTracker3 submodule
├── demo/                        # Bundled demo videos & dynamic *_session_state.json configs
├── assets/                      # Showcase recordings (Git LFS) & poster thumbnails
├── docs/                        # Source for https://thippeswammy.github.io/AutoSegmentor/
└── wiki/                        # Source pages for the GitHub Wiki
```

---

## Acknowledgements

- [Meta AI's Segment Anything Model 2 (SAM2)](https://github.com/facebookresearch/segment-anything-2)
- [CoTracker3](https://github.com/facebookresearch/co-tracker)
- The PyTorch, PyQt5, OpenCV, Ultralytics, and Albumentations open-source communities.

---

<div align="center">
  <strong>Built with ❤️ for the Computer Vision community.</strong>
</div>

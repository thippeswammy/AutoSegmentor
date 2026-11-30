<div align="center">

<img src="docs/assets/logo.svg" alt="AutoSegmentor Logo" width="76" height="76" />

# AutoSegmentor

**Turn raw video into YOLO-ready detection, instance segmentation, and pose datasets — with a handful of clicks.**

[![GitHub Stars](https://img.shields.io/github/stars/thippeswammy/AutoSegmentor?style=for-the-badge&logo=github&color=6366f1)](https://github.com/thippeswammy/AutoSegmentor)
[![PyPI](https://img.shields.io/pypi/v/autosegmentor?style=for-the-badge&logo=pypi&logoColor=white&color=38bdf8)](https://pypi.org/project/autosegmentor/)
[![Live Demos](https://img.shields.io/badge/Live_Showcase-github.io-0ea5e9?style=for-the-badge&logo=googlechrome&logoColor=white)](https://thippeswammy.github.io/AutoSegmentor/)
[![Documentation Wiki](https://img.shields.io/badge/Docs-GitHub_Wiki-8b5cf6?style=for-the-badge&logo=github&logoColor=white)](https://github.com/thippeswammy/AutoSegmentor/wiki)
[![Python](https://img.shields.io/badge/Python-3.10%2B-34d399?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-fbbf24?style=for-the-badge)](https://github.com/thippeswammy/AutoSegmentor)

**[▶ Live Demos & Interactive Showcase (github.io)](https://thippeswammy.github.io/AutoSegmentor/)** &nbsp;&bull;&nbsp;
**[📖 Full Documentation & Install Guide (Wiki)](https://github.com/thippeswammy/AutoSegmentor/wiki)**

</div>

---

<div align="center">

[![AutoSegmentor Cat Demo — SAM2 + CoTracker3 + YOLO Export (Click for full 1080p interactive video)](https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/cat_preview.webp)](https://thippeswammy.github.io/AutoSegmentor/#cat-demo)

*Animated timelapse of `python run_main.py --demo cat` (SAM2 mask propagation + CoTracker3 5-point pose + YOLO export).*<br/>
**[▶ Watch the full 1080p video with chapter markers on github.io →](https://thippeswammy.github.io/AutoSegmentor/#cat-demo)**

</div>

**AutoSegmentor** pairs Meta AI's **[Segment Anything Model 2 (SAM2)](https://github.com/facebookresearch/segment-anything-2)** with **[CoTracker3](https://github.com/facebookresearch/co-tracker)** inside a dockable **Midnight Slate PyQt5 Studio**. Click a few points on frame 0, propagate pixel-accurate masks and pose skeletons across long videos in GPU-friendly batches, fix any drift interactively, and export **detection (bbox)**, **instance segmentation (polygon)**, and **pose (keypoints)** datasets in one keystroke.

> **Where to find what:**
> - **Live 1080p Demos, UI Tour & Interactive Shortcuts:** **[thippeswammy.github.io/AutoSegmentor](https://thippeswammy.github.io/AutoSegmentor/)**
> - **Installation, User Guide, Architecture, Dataset Manager & Troubleshooting:** **[GitHub Wiki](https://github.com/thippeswammy/AutoSegmentor/wiki)**

---

## ✨ Highlights

| Capability | Description |
| :--- | :--- |
| **Midnight Slate Desktop Studio** | Modern PyQt5 UI with dockable/floatable **Annotation**, **Processing**, and **Log** panels, corner zoom magnifier, live Mask α opacity slider, and undo/redo history. |
| **SAM2 Temporal Masking** | Propagate multi-class masks across batches with bounding-box auto-refinement and 500 ms debounced single-frame previews. |
| **CoTracker3 Pose Tracking** | High-precision learned keypoint tracking with occlusion visibility flags and a Lucas-Kanade optical-flow fallback. |
| **Scalable Model Routing** | Route individual clicks to SAM2, CoTracker3, or both (`Shift+S` / `Shift+P` / `Ctrl+Shift+Click`) with optional Auto-Shift Instance progression. |
| **Async GPU Engine** | Background `QThread` execution (`PreviewThread` + `BatchProcessorThread`) with live per-stage checklists and rolling ETA keeps the UI responsive. |
| **3-in-1 YOLO Export + Synthesis** | Press `Ctrl+E` to export detection, segmentation, and pose together — plus an offline **Synthetic Engine** for copy-paste, lighting, and occlusion augmentation. |

---

## 🚀 Quickstart

Tested on **Windows 11** and **Ubuntu 22.04 / 24.04**. Full prerequisites, manual setup, and troubleshooting live in the **[Installation & Setup Wiki →](https://github.com/thippeswammy/AutoSegmentor/wiki/Installation-and-Setup)**.

### Option 1 — Full Repository *(Recommended — includes Demos, Dataset Manager & Synthetic Engine)*

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
python install.py
python run_main.py --demo cat
```

### Option 2 — Standalone PyPI Package *(Annotation Engine)*

```bash
pip install autosegmentor
python install.py --checkpoints-only
autosegmentor
```

---

## 🎬 Bundled Demos

```bash
python run_main.py --demo list           # cat, road
python run_main.py --demo cat            # Full SAM2 + CoTracker3 5-keypoint pose + YOLO export
python run_main.py --demo road           # SAM2 multi-object segmentation (mask-only)
```

<div align="center">

[![AutoSegmentor Road Demo — SAM2 Multi-Object Segmentation (Click for full 1080p interactive video)](https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/road_preview.webp)](https://thippeswammy.github.io/AutoSegmentor/#road-demo)

*Animated timelapse of `python run_main.py --demo road` (SAM2 multi-object dashcam segmentation).*<br/>
**[▶ Watch both full 1080p demos with chapter markers on github.io →](https://thippeswammy.github.io/AutoSegmentor/#demos)**

</div>

**Using your own video?** Drop your `.mp4` into `workspace/VideoInputs/` and run `python run_main.py` (no `--demo`) to open the **Setup Launchpad**. See **[Demos & Custom Workflows Wiki →](https://github.com/thippeswammy/AutoSegmentor/wiki/Demos-and-Custom-Workflows)**.

---

## ⌨️ Core Controls

Press **`H`** inside AutoSegmentor anytime for the built-in shortcut overlay, or browse the searchable reference on **[github.io/#shortcuts](https://thippeswammy.github.io/AutoSegmentor/#shortcuts)** and the **[User Guide Wiki](https://github.com/thippeswammy/AutoSegmentor/wiki/User-Guide-and-Shortcuts)**.

| Action | Control |
| :--- | :--- |
| **Add Foreground / Background Point** | `Ctrl + LClick` / `Ctrl + RClick` |
| **Mask-Only Point (Skip Pose Skeleton)** | `Ctrl + Shift + LClick` / `Ctrl + Shift + RClick` |
| **Move Point / Fix Drifted Keypoint** | `Shift + LClick` drag |
| **Delete Point / Toggle Visibility** | `RClick` on point → context menu |
| **Pan / Zoom Canvas** | `LClick` or `MClick` drag / `+`, `-`, Scroll |
| **Navigate Frames / Batches** | `A` / `D` (`←` / `→`) &nbsp;&bull;&nbsp; `[` / `]` |
| **Class (1–9) / Instance** | `1`–`9` &nbsp;&bull;&nbsp; `Tab` / `Shift + Tab` |
| **Model Routing (SAM / Pose / All / None)** | `Shift + S` / `Shift + P` / `Shift + A` / `Shift + N` |
| **Toggle Mask / Crosshair / Grid / Zoom** | `M` / `C` / `G` / `Z` |
| **Undo / Redo / Reset Frame** | `Ctrl + Z` (or `U`) / `Ctrl + Y` / `R` |
| **Process Batch / Save / Export YOLO** | `Enter` / `Ctrl + S` / `Ctrl + E` |

---

## 🏗️ Project Structure

Deep architecture diagram, async threading model, and workspace specs in the **[Architecture & Pipeline Wiki →](https://github.com/thippeswammy/AutoSegmentor/wiki/Architecture-and-Pipeline)**.

```text
AutoSegmentor/
├── run_main.py                  # Main CLI & GUI entry point (--demo, --version)
├── install.py                   # One-shot cross-platform setup & GPU diagnostic
├── autosegmentor/               # Core Python package (core, ui, models, file_management, tools, tests)
├── DatasetManager/              # Decoupled YOLO 3-in-1 exporter & offline Synthetic Engine
├── workspace/                   # User workspace (VideoInputs, configs, working_dir, outputs)
├── external/                    # Vendored SAM2 + CoTracker3 submodule
├── demo/                        # Bundled demo videos & dynamic *_session_state.json configs
├── assets/                      # Full 1080p showcase videos (Git LFS), posters & animated WebP previews
├── docs/                        # Live Showcase & Demo Site (https://thippeswammy.github.io/AutoSegmentor/)
└── wiki/                        # Authoritative Documentation Source (mirrored to GitHub Wiki)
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

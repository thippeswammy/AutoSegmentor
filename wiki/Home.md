# AutoSegmentor Documentation Wiki

Welcome to the official documentation hub for **AutoSegmentor** — the end-to-end auto-labeling ecosystem that turns raw video footage into YOLO-ready **detection**, **instance segmentation**, and **pose estimation** datasets using **SAM2 + CoTracker3**.

> **Live 1080p Demos & Interactive Showcase:** **[thippeswammy.github.io/AutoSegmentor](https://thippeswammy.github.io/AutoSegmentor/)**
> **PyPI Package:** [`autosegmentor`](https://pypi.org/project/autosegmentor/) &nbsp;|&nbsp; **Source Code:** [thippeswammy/AutoSegmentor](https://github.com/thippeswammy/AutoSegmentor)

[![AutoSegmentor Cat Demo Preview — Click to watch full 1080p interactive demo](https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/cat_preview.webp)](https://thippeswammy.github.io/AutoSegmentor/#cat-demo)

*Animated preview of `--demo cat` (SAM2 mask propagation + CoTracker3 5-keypoint pose tracking + YOLO export). **[▶ Watch the full 1080p video with chapters on github.io →](https://thippeswammy.github.io/AutoSegmentor/#cat-demo)***

---

## Documentation Map

| Guide | What you'll find |
| :--- | :--- |
| **[Installation & Setup](Installation-and-Setup)** | Prerequisites, Windows 11 & Ubuntu 22.04/24.04 installation, PyPI vs full repo, `install.py` flags, manual checkpoint paths, and running on your own video. |
| **[User Guide & Shortcuts](User-Guide-and-Shortcuts)** | Complete walkthrough of the 3-page Setup Launchpad, dockable Midnight Slate PyQt5 Studio, Scalable Model Routing, Live Config, and every keyboard/mouse shortcut. |
| **[Architecture & Pipeline](Architecture-and-Pipeline)** | End-to-end call flow, Mermaid architecture diagram, `PreviewThread` / `BatchProcessorThread` threading model, package structure, and workspace output hierarchy. |
| **[Dataset Manager & Synthetic Engine](Dataset-Manager-and-Synthetic-Engine)** | One-keystroke 3-in-1 YOLO export (`Ctrl+E`), Albumentations pipeline, and offline copy-paste / lighting / occlusion synthesis. |
| **[Demos & Custom Workflows](Demos-and-Custom-Workflows)** | Bundled `cat` and `road` demos, dynamic `demo_registry.py` discovery, creating reusable named demos, and industrial/warehouse automation workflows. |
| **[Troubleshooting & FAQ](Troubleshooting-and-FAQ)** | Fixes for Linux Qt `xcb` plugins, GPU VRAM out-of-memory errors, CUDA wheels, and Git LFS media pointers. |
| **[Changelog & Releases](Changelog-and-Releases)** | Full release notes from v2.0.0 through v3.0.1. |

---

## Quickstart

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
python install.py
python run_main.py --demo cat
```

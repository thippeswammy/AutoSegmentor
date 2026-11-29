# AutoSegmentor Wiki

Welcome to the **AutoSegmentor** wiki — the end-to-end auto-labeling ecosystem that turns raw video into YOLO-ready **detection**, **instance segmentation**, and **pose estimation** datasets using **SAM2 + CoTracker3**.

> **Full Docs Site:** [thippeswammy.github.io/AutoSegmentor](https://thippeswammy.github.io/AutoSegmentor/) &nbsp;|&nbsp; **PyPI:** [`autosegmentor`](https://pypi.org/project/autosegmentor/)

---

## Wiki Pages

- **[Installation and Setup](Installation-and-Setup)** — Windows 11 & Ubuntu 22.04/24.04 setup, PyPI vs git clone, checkpoints, and troubleshooting.
- **[Demos and Showcase](Demos-and-Showcase)** — Watch the full `cat` (SAM2 + CoTracker3) and `road` (SAM2 mask-only) demo runs, plus how to add custom demos.
- **[User Guide and Shortcuts](User-Guide-and-Shortcuts)** — Setup Launchpad, Midnight Slate PyQt5 Studio, dockable panels, Scalable Model Routing, and complete keyboard/mouse controls.
- **[Architecture and Pipeline](Architecture-and-Pipeline)** — End-to-end call flow, Mermaid system diagram, async `QThread` model, package layout, and output specifications.
- **[Dataset Manager and Synthetic Engine](Dataset-Manager-and-Synthetic-Engine)** — One-keystroke YOLO export (`Ctrl+E`) and offline copy-paste/occlusion dataset synthesis.

## Quickstart

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
python install.py
python run_main.py --demo cat
```

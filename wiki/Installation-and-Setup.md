# Installation and Setup

Tested on **Windows 11** and **Ubuntu 22.04 / 24.04**.

## Prerequisites

| Requirement | Recommended |
| :--- | :--- |
| Python | 3.10 – 3.12 |
| GPU | NVIDIA GPU with CUDA 12.x |
| RAM | 16 GB+ |
| Disk | ~20 GB (checkpoints + working directories) |
| Git LFS | Required only if pulling/adding bundled `.mp4` media |

## Option A: Full Repository (Recommended)

Includes bundled demos, `DatasetManager/`, and `SyntheticEngine/`.

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python install.py
python run_main.py --version     # AutoSegmentor 3.0.1
python run_main.py --demo list   # cat, road
```

Useful `install.py` flags:

```bash
python install.py --cuda                        # also build optional flash-attn speedup
python install.py --checkpoints-only            # download missing SAM2 & CoTracker3 checkpoints
python install.py --checkpoints-only --check    # verify checkpoints exist
python install.py --gpu-check-only              # run GPU/CUDA diagnostic
```

## Option B: PyPI Package

```bash
pip install autosegmentor
python install.py --checkpoints-only
autosegmentor
```

## Running on Your Own Video

1. Copy your video(s) into `workspace/VideoInputs/`.
2. Run `python run_main.py` (without `--demo`).
3. Configure video range, SAM2 / CoTracker3 toggles, batch size, and pose keypoints in the **Setup Launchpad**, then click **Launch Pipeline**.

## Troubleshooting

- **Linux Qt `xcb` error**: `sudo apt-get install libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0`
- **GPU OOM**: Reduce `batch_size` to `8` or `16` in Setup Launchpad → **Settings** (or `workspace/inputs/config/default_config.yaml`).
- **Slow inference**: Verify `CUDA available: True` via `python install.py --gpu-check-only`.

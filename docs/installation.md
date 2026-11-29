# Installation

Tested on **Windows 11** and **Ubuntu 22.04 / 24.04**.

## Prerequisites

| Requirement | Recommended Specification |
| :--- | :--- |
| **Python** | 3.10 – 3.12 |
| **GPU** | NVIDIA GPU with CUDA 12.x *(CPU-only inference works, but is far too slow for real video)* |
| **RAM** | 16 GB+ |
| **Disk Space** | ~20 GB *(model checkpoints + extracted working frames)* |
| **Git LFS** | [git-lfs.com](https://git-lfs.com/) — only needed if pulling or contributing bundled `.mp4` media |

---

## Quick Install from PyPI

Want just the annotation engine (**SAM2** mask propagation + **CoTracker3** pose tracking) without cloning the repository?

```bash
pip install autosegmentor
```

Both `sam2` and `cotracker` are bundled inside the PyPI distribution — no `external/` checkout is required. Model checkpoints are downloaded separately into a platform-appropriate user cache directory:

```bash
python install.py --checkpoints-only
```

!!! note "When to clone the full repo instead"
    Use the full git clone workflow below if you want the bundled `cat` / `road` demos, the **YOLO Dataset Manager**, the **Synthetic Engine**, or if you plan to contribute code.

---

## Full Repository Setup (Recommended)

### 1. Clone the repository

Cloning with `--recursive` pulls the vendored `co-tracker` git submodule (SAM2 is vendored directly in the repo):

```bash
git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
cd AutoSegmentor
```

Forgot `--recursive`? Initialize the submodule afterward:

```bash
git submodule update --init --recursive
```

### 2. Create a virtual environment

=== "Windows (PowerShell)"

    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```

=== "Ubuntu / Linux"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

### 3. Run the one-shot installer

```bash
python install.py
```

`install.py` handles the entire cross-platform setup in one pass:

1. Verifies your Python version.
2. Initializes git submodules (`external/co-tracker`).
3. Installs dependencies from `requirements-core.txt`.
4. Downloads the SAM2 (`sam2_hiera_large.pt`) and CoTracker3 (`scaled_offline.pth`) checkpoints.
5. Runs a GPU / CUDA diagnostic so you know immediately whether GPU acceleration is active.

Pass `--cuda` to also build the optional `flash-attn` speedup (requires a matching CUDA build toolchain). Every phase can also run standalone:

```bash
python install.py --checkpoints-only            # download missing checkpoints
python install.py --checkpoints-only --check    # verify checkpoints exist
python install.py --gpu-check-only              # run GPU/CUDA diagnostic only
```

### 4. Verify your installation

```bash
python run_main.py --version     # AutoSegmentor 3.0.1
python run_main.py --demo list   # cat, road
```

If both commands succeed, jump straight into **[Demos](demos.md)** or the **[User Guide](user-guide.md)**.

---

## Running on Your Own Video (not a demo)

1. Drop your video file(s) into `workspace/VideoInputs/`.
2. Launch without `--demo`:

```bash
python run_main.py
```

This opens the **Setup Launchpad** (`SetupDialog`), where you choose the video template and range, toggle SAM2 and CoTracker3, configure batch size and FPS, and define custom pose keypoint classes. Confirming opens the Annotation Studio — see the **[User Guide](user-guide.md)** for full controls and shortcuts.

!!! tip "Scriptable config"
    The Setup Launchpad reads and writes `workspace/inputs/config/default_config.yaml` and `workspace/inputs/config/session_state.json`, so you can also edit those files directly for repeatable batch runs.

---

## Manual Setup (Step by Step)

If you prefer full manual control instead of `python install.py`:

```bash
python -m pip install --upgrade pip
pip install -r requirements-core.txt
```

Download the two model checkpoints manually:

| Model | Filename | Source |
| :--- | :--- | :--- |
| **SAM2** | `sam2_hiera_large.pt` | [facebookresearch/segment-anything-2](https://github.com/facebookresearch/segment-anything-2) |
| **CoTracker3** | `scaled_offline.pth` | [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker) |

Place them in:

```text
external/segment_anything_2/checkpoints/sam2_hiera_large.pt
external/co-tracker/checkpoints/scaled_offline.pth
```

Optionally install in editable mode to expose the `autosegmentor` and `autosegmentor-demo` console commands:

```bash
pip install -e .
```

---

## Troubleshooting

??? warning "Linux: `could not load the Qt platform plugin "xcb"`"
    Minimal Ubuntu installations are missing PyQt5's XCB system libraries. Install them with:

    ```bash
    sudo apt-get install libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0
    ```

??? warning "GPU VRAM out of memory (OOM)"
    Lower `batch_size` in the Setup Launchpad (**Settings → Batch Size**) or `default_config.yaml` — try `8` or `16` frames per batch on 6–8 GB GPUs.

??? warning "Everything runs, but inference is very slow"
    Run `python install.py --gpu-check-only` and verify `CUDA available: True`. If PyTorch installed a CPU wheel, reinstall the CUDA wheel listed in `requirements-core.txt`.

# Dataset Manager

Once annotations are verified in the main studio, `DatasetManager/` turns them into production-ready YOLOv8 / YOLOv11 training datasets. It is intentionally decoupled from the main annotation pipeline and consists of two complementary tools.

```mermaid
flowchart LR
    A["Annotate & Verify\n(AutoSegmentor Studio)"] --> B["Ctrl+E / ExportDialog\nYOLO Dataset Manager"]
    B --> C["train / valid / test\n+ data.yaml\n(Detect + Seg + Pose)"]
    C -.->|"Optional scale-up"| D["Synthetic Engine\n(Copy-Paste + Occlusion)"]
    D -.-> E["Multiplied YOLO Dataset"]
```

---

## 1. YOLO Dataset Manager

Converts verified frames, color masks, and tracked pose coordinates into a structured YOLO dataset. Launch it from inside the studio via ++ctrl+e++ (`ExportDialog`) or run `DatasetManager/YolovDatasetManager/DatasetCreator.py` directly.

<div class="grid cards" markdown>

-   :material-layers-triple: **3 Label Formats Simultaneously**

    ---

    Generates **Object Detection** (bounding boxes), **Instance Segmentation** (normalized polygon contours), and **Pose Estimation** (keypoints + visibility flags) in a single export pass.

-   :material-chart-pie: **Auto-Balanced Splits**

    ---

    Interactive `Train / Validation / Test` percentage split controls that auto-balance to 100%, plus an option to keep Validation & Test sets completely unaugmented.

-   :material-auto-fix: **Built-In Augmentations**

    ---

    Configurable **Color Jitter**, **Gaussian Blur**, **Average Blur**, **Gaussian Noise**, and **Salt & Pepper Noise** powered by Albumentations.

-   :material-speedometer: **Multithreaded Pipeline**

    ---

    Parallelized export with automatic `data.yaml` generation ready to pass straight into `ultralytics`.

</div>

See the [YOLO Dataset Manager README](https://github.com/thippeswammy/AutoSegmentor/blob/master/DatasetManager/YolovDatasetManager/README.md) for standalone CLI configuration.

---

## 2. Synthetic Engine (Offline Data Multiplication)

Need thousands of varied training images from just a small set of verified video frames? `DatasetManager/SyntheticEngine/` is an offline synthesis engine with its own `run.py` and `debug_sweep.py` entry points (configured via `DatasetManager/SyntheticEngine/config/default_config.yaml`).

- **Copy-Paste Compositing**: Extracts segmented objects using your verified SAM2 masks and blends them onto new backgrounds with alpha edge softening and histogram lighting matching.
- **Synchronized Transforms**: Applies rotation, scaling, flips, shear, and perspective transforms identically across the RGB image, segmentation mask, and pose keypoints so labels stay pixel-aligned.
- **Environmental Simulation**: Simulates real-world shadows, glare, brightness/contrast shifts, blur, noise, and JPEG compression artifacts.
- **Visibility-Aware Occlusion**: Places synthetic occluders over objects and automatically updates affected keypoint visibility flags so occluded landmarks are labeled accurately.

```bash
python DatasetManager/SyntheticEngine/run.py
```

!!! tip "Shared environment"
    Synthetic Engine uses the exact same project virtual environment as AutoSegmentor — no separate dependency install is required. Check [`DatasetManager/SyntheticEngine/README.md`](https://github.com/thippeswammy/AutoSegmentor/blob/master/DatasetManager/SyntheticEngine/README.md) for the complete YAML reference.

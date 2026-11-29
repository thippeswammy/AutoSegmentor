# Dataset Manager and Synthetic Engine

`DatasetManager/` converts verified annotations into YOLOv8 / YOLOv11 training datasets. It is decoupled from `autosegmentor/pipeline.py` and consists of two tools:

## 1. YOLO Dataset Manager (`Ctrl+E`)

Triggered inside the studio via `Ctrl+E` (opens `ExportDialog`) or run standalone via `DatasetManager/YolovDatasetManager/DatasetCreator.py`:

- **3-in-1 Output**: Generates **Detection** (bounding boxes), **Instance Segmentation** (normalized polygons), and **Pose** (keypoints + visibility) labels simultaneously.
- **Auto-Balanced Splits**: Configure `Train / Validation / Test` percentages (auto-balanced to 100%) and optionally keep Validation/Test sets unaugmented.
- **Albumentations Pipeline**: Color jitter, Gaussian blur, average blur, Gaussian noise, and salt & pepper noise with multithreaded export and automatic `data.yaml`.

## 2. Synthetic Engine (Offline Data Multiplication)

Runs independently offline after export (`DatasetManager/SyntheticEngine/run.py`) using `DatasetManager/SyntheticEngine/config/default_config.yaml`:

- **Copy-Paste Compositing**: Extracts segmented objects onto varied backgrounds with alpha edge softening and histogram lighting matching.
- **Synchronized Transforms**: Keeps RGB images, segmentation masks, and pose keypoints aligned across rotation, scale, shear, flips, and perspective warps.
- **Lighting & Visibility-Aware Occlusion**: Simulates shadows/glare and automatically updates keypoint visibility flags when synthetic occluders cover landmarks.

```bash
python DatasetManager/SyntheticEngine/run.py
```

See the [Dataset Manager docs](https://thippeswammy.github.io/AutoSegmentor/dataset-manager/) for more details.

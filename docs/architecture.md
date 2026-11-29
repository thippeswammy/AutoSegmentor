# Architecture

AutoSegmentor is a modular desktop application: a PyQt5 annotation studio drives an asynchronous background engine wrapping **[SAM2](https://github.com/facebookresearch/segment-anything-2)** (temporal mask propagation) and **[CoTracker3](https://github.com/facebookresearch/co-tracker)** (learned keypoint tracking), while a decoupled downstream toolchain (`DatasetManager/`) converts verified outputs into YOLO-ready training datasets. This page documents the end-to-end architecture as of **v3.0.1**.

---

## End-to-End Call Flow

```text
run_main.py
  → autosegmentor/tools/main_app.py :: start_application()
      → (interactive)   ui/SetupDialog.py :: SetupDialog           — user picks video + config
      → (--demo <name>) tools/demo_registry.py :: resolve_demo()   — loads demo/*_session_state.json
    for each video:
      → autosegmentor/pipeline.py :: run_pipeline()
          → core/AutoSegmentorEngine.py :: AutoSegmentorEngine(...)
              builds AppConfig, runs FrameExtractor (video → JPEGs), constructs
              AnnotationManager / MaskProcessor / UserInteractionHandler
          → engine.run()
              → ui/UserInteraction.py :: UserInteractionHandler.start_ui_loop()
                  lazily imports and opens the real PyQt5 UI:
                  → ui/MainWindow.py :: AnnotationWindow  (modal QDialog hosting QMainWindow docks)
                      user places SAM2/pose prompts, presses "Process Batch" (Enter)
                      → BatchProcessorThread (background QThread)
                          → FrameHandler.move_and_copy_frames()   — stage batch frames
                          → MaskProcessor.generate_mask()         — SAM2 mask propagation
                          → AutoSegmentorEngine._track_batch_inline()
                              → models/Tracking/CoTrackerPredictor.py — CoTracker3 tracking
                          → AnnotationManager.save_tracked_batch() — continuous JSON persistence
          → (if pose enabled) file_management/PoseExporter.py :: process_masks()
          → ImageOverlayProcessor / ImageCopier / VideoCreator    — QC overlays, verified copies, .mp4 outputs
      → (user presses Ctrl+E, decoupled from pipeline) ui/ExportDialog.py
          → DatasetManager/YolovDatasetManager/DatasetCreator.py :: YoloProcessor
              — exports YOLO detection + instance segmentation + pose dataset
```

!!! info "Two key architectural boundaries"
    1. **Lazy UI launch**: `run_main.py` and `pipeline.py` never import PyQt5 directly. `UserInteractionHandler.start_ui_loop()` (`autosegmentor/ui/UserInteraction.py`) lazily imports `AnnotationWindow` and runs it modally.
    2. **Decoupled YOLO export**: `pipeline.py` never imports `DatasetManager/`. Export only runs when the user triggers `Ctrl+E` (or the sidebar Export button), which opens `ExportDialog` and dynamically loads `DatasetManager/YolovDatasetManager/DatasetCreator.py::YoloProcessor`.

### Master System Architecture

```mermaid
flowchart TD
    subgraph "User / HITL Studio"
        U["User / Annotator"]:::external
        UI["AnnotationWindow (PyQt5 Docks)\n(autosegmentor/ui/MainWindow.py)"]:::ui
        AM["AnnotationManager\nsave/load prompts & keypoints"]:::ui
        JP[("User Prompts JSON\npoints_labels_*.json")]:::store
    end

    subgraph "Orchestration"
        DRIVER["run_main.py"]:::orch
        MAINAPP["main_app.py :: start_application"]:::orch
        SETUP["SetupDialog.py (Launchpad)"]:::ui
        REG["demo_registry.py\n--demo CLI"]:::orch
        PIPE["pipeline.py :: run_pipeline"]:::orch
        ENGINE["AutoSegmentorEngine\n(core/AutoSegmentorEngine.py)"]:::orch
        UIH["UserInteractionHandler\n(ui/UserInteraction.py)"]:::orch
        CFG["default_config.yaml /\ndemo/*_session_state.json"]:::doc
        S2CFG["AppConfig\n(models/SAM/AppConfig.py)"]:::ml
    end

    subgraph "FileManagement (ETL)"
        FE["FrameExtractor\nvideo -> frames"]:::fm
        MP["MaskProcessor\nSAM2 propagation & color masks"]:::fm
        OVL["ImageOverlayProcessor"]:::fm
        CP["ImageCopier"]:::fm
        VC["VideoCreator"]:::fm
        PTRACK["PoseExporter"]:::fm
    end

    subgraph "Model Runtime"
        PVT["PreviewThread\n500ms debounce, single-frame SAM2"]:::ml
        BPT["BatchProcessorThread\nper-stage plan + ETA QThread"]:::ml
        S2LIB["SAM2 (vendored)\nexternal/segment_anything_2/"]:::ml
        CT["CoTrackerPredictor.py"]:::ml
        CTLIB["CoTracker3 (git submodule)\nexternal/co-tracker/"]:::ml
        GPU{{"PyTorch + CUDA"}}:::gpu
    end

    subgraph "Downstream Export (User-Triggered)"
        EXPD["ExportDialog.py\nCtrl+E"]:::ds
        YDC["YoloProcessor\n(DatasetManager/YolovDatasetManager/DatasetCreator.py)"]:::ds
        YOLO[("YOLO Dataset\ntrain/valid/test + data.yaml")]:::store
    end

    U --> UI
    UI -->|"save/load"| AM --> JP
    DRIVER --> MAINAPP
    MAINAPP -->|interactive| SETUP
    MAINAPP -->|"--demo name"| REG
    SETUP --> CFG
    REG --> CFG
    CFG --> PIPE
    MAINAPP --> PIPE
    PIPE --> ENGINE
    ENGINE -->|"builds"| S2CFG
    ENGINE --> FE
    ENGINE --> UIH
    UIH -->|"opens"| UI
    UI -->|"debounced edit"| PVT
    UI -->|"Process Batch"| BPT
    PVT -->|"single-frame preview"| MP
    BPT --> MP
    BPT --> CT
    MP -->|"inference"| S2LIB
    CT -->|"inference"| CTLIB
    MP -->|"gpu"| GPU
    CT -->|"gpu"| GPU
    JP -->|"prompts"| MP
    PIPE -->|"pose enabled"| PTRACK
    PIPE --> OVL --> CP --> VC
    UI -->|"Ctrl+E"| EXPD --> YDC --> YOLO

    classDef orch fill:#4f46e5,stroke:#312e81,color:#ffffff,stroke-width:1px
    classDef ui fill:#059669,stroke:#064e3b,color:#ffffff,stroke-width:1px
    classDef ml fill:#d97706,stroke:#78350f,color:#ffffff,stroke-width:1px
    classDef fm fill:#0891b2,stroke:#164e63,color:#ffffff,stroke-width:1px
    classDef ds fill:#7c3aed,stroke:#4c1d95,color:#ffffff,stroke-width:1px
    classDef store fill:#475569,stroke:#1e293b,color:#ffffff,stroke-width:1px
    classDef doc fill:#334155,stroke:#0f172a,color:#ffffff,stroke-width:1px
    classDef gpu fill:#b91c1c,stroke:#7f1d1d,color:#ffffff,stroke-width:1px
    classDef external fill:#1e293b,stroke:#38bdf8,color:#ffffff,stroke-width:2px
```

---

## 1. Repository & Package Structure

| Directory | Role |
| :--- | :--- |
| `autosegmentor/core/` | `AutoSegmentorEngine.py` — central orchestrator subclassing `SAM2Model`; builds `AppConfig`, extracts frames, and coordinates `MaskProcessor`, `AnnotationManager`, and `UserInteractionHandler`. |
| `autosegmentor/ui/` | PyQt5 Midnight Slate studio: `MainWindow.py` (`AnnotationWindow`), `AnnotationCanvas.py` (zoom/pan + corner magnifier), `SidePanel.py` (`SidePanel`, `ProcessingStagePanel`, `LogPanel`, `ModelRoutingPanel`, `LiveConfigPanel`), `NavigationManager.py` (undo/redo commands), `SetupDialog.py`, `ExportDialog.py`, `AnnotationManager.py`, `UserInteraction.py`, and `UITheme.py`. |
| `autosegmentor/models/` | ML wrappers: `SAM/SAM2Model.py` + `AppConfig.py`, `Tracking/CoTrackerPredictor.py` (unified checkpoint resolution via `resolve_cotracker_checkpoint()`) + `LKKeypointTracker.py` (optical-flow fallback), and `model_info.py` (checkpoint URLs and `platformdirs` cache resolver). |
| `autosegmentor/file_management/` | ETL helpers: `FrameExtractor.py`, `FrameHandler.py`, `MaskProcessor.py`, `ImageOverlayProcessor.py`, `ImageCopier.py`, `VideoCreator.py`, `PoseExporter.py`, `FileManager.py`. |
| `autosegmentor/tools/` | `main_app.py` (bootstrap), `demo_registry.py` (`--demo` discovery), `export_yolo_pose.py`, `visualize_pose_images.py`, `visualize_pose_video.py`. |
| `autosegmentor/pipeline.py` | Module-level `run_pipeline()` orchestrating engine → pose export → overlays → verified copy → video assembly per video. |
| `autosegmentor/tests/` | Automated unit, integration, and PyQt5 UI test suites (`pytest`). |
| `DatasetManager/` | Downstream YOLO export (`YolovDatasetManager/`), offline augmentation (`SyntheticEngine/`), and standalone video utilities (`DatasetHandler/`). |
| `external/` | Vendored `segment_anything_2` (tracked directly) and `co-tracker` (git submodule). |
| `demo/` | Bundled demo videos (`demo/videos/`) + dynamic `*_session_state.json` definitions. |
| `docs/` & `wiki/` | Source for the MkDocs Material GitHub Pages site (`docs/`) and GitHub Wiki pages (`wiki/`). |

---

## 2. Async Threading & Live Progress Model

Heavy GPU inference and I/O never block the PyQt5 event loop (`autosegmentor/ui/MainWindow.py`):

### `PreviewThread`
- **Trigger**: 500 ms debounce timer (`_preview_debounce_timer`) after frame navigation stops or points are edited, preventing inference spam during fast `A`/`D` scrolling.
- **Behavior**: Executes single-frame SAM2 preview (`handler.user_prompt_adder_pyqt()`) on a worker thread and emits `preview_ready`. If another edit arrives mid-run, `_preview_pending` queues exactly one fresh run so the canvas always converges to the latest clicks.

### `BatchProcessorThread`
- **Trigger**: Clicking **▶ Process Batch** or pressing `Enter`.
- **Execution Plan & ETA**: Computes an explicit stage plan (`copy` → `sam2` → `cotracker` → `save`) tailored to the current batch (full batch, SAM-only, CoTracker-only, or mid-batch forward/backward refinement) and emits `plan_ready`, `stage_started`, `frame_progress`, and `stage_finished` to drive `ProcessingStagePanel`'s rolling per-stage ETA display.

---

## 3. Scalable Model Routing

Per-point routing lets annotators decide whether clicks drive **SAM2**, **CoTracker3**, or **both**:

- **UI**: `ModelRoutingPanel` in `autosegmentor/ui/SidePanel.py` + shortcuts `Shift+S` (SAM), `Shift+P` (Pose), `Shift+A` (All), `Shift+N` (None), and `Ctrl+Shift+LClick/RClick` for one-off mask-only clicks.
- **Auto-Shift**: When enabled, automatically increments the active instance ID once all configured pose keypoints for the current object are placed.

---

## 4. Downstream Export & Synthetic Engine

1. Press `Ctrl+E` (or click **Export Dataset** in the Annotation dock) → `ExportDialog` dynamically loads `DatasetManager/YolovDatasetManager/DatasetCreator.py::YoloProcessor`.
2. `YoloProcessor` converts verified color masks and pose coordinates into normalized YOLO labels across **detection (bbox)**, **instance segmentation (polygon)**, and **pose (keypoints + visibility)** with configurable train/val/test splits and Albumentations augmentation.
3. **`DatasetManager/SyntheticEngine/`** runs independently offline (`run.py`) after export to synthesize large-scale training sets with copy-paste compositing, photometric shifts, lighting, and visibility-aware occlusions. See [Dataset Manager](dataset-manager.md).

---

## 5. Output Specifications & Directory Layout

- **Frames**: `.jpeg` named `{prefix}{video_number}_{frame_index:05d}.jpeg` (`FrameExtractor`).
- **Masks**: Color-mapped PNGs supporting up to 10 distinct class/instance colors (`MaskProcessor.binary_mask_2_color_mask`).
- **Videos**: `.mp4` (`mp4v` codec via `VideoCreator`).

```text
workspace/
├── VideoInputs/                         # Drop custom input videos here
├── inputs/
│   ├── config/
│   │   ├── default_config.yaml          # Persistent defaults
│   │   └── session_state.json           # Last Launchpad session
│   └── UserPrompts/                     # Saved point/keypoint JSONs
├── working_dir/<video>/
│   ├── images/                          # Extracted video frames
│   ├── render/                          # Generated color segmentation masks
│   ├── overlap/                         # Visual QC mask overlays
│   ├── temp/                            # Active batch staging
│   └── verified/
│       ├── images/                      # Verified frames for export
│       └── mask/                        # Verified masks for export
└── outputs/                             # Reconstructed OrgVideo / MaskVideo / OverlappedVideo .mp4
```

---

## 6. Key Technical Mechanisms

- **Bounding-Box Auto-Refinement**: Feeds the previous SAM2 mask's bounding box forward as an automatic prompt across batches for stronger temporal stability.
- **Batch-Aware VRAM Management**: Processes long videos in configurable frame windows (default `30`, tunable down to `8–16` for 6–8 GB GPUs).
- **Keypoint Visibility & Occlusion Tracking**: CoTracker3 outputs per-keypoint `pred_visibility` booleans natively; occluded points remain editable in the UI and can be manually toggled in `KeypointProgressPanel` before `PoseExporter` writes final visibility flags.
- **Single-Source Versioning**: `autosegmentor/_version.py` defines `__version__`, exposed via `autosegmentor.__version__` and `python run_main.py --version`.

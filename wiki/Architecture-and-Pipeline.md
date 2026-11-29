# Architecture and Pipeline

AutoSegmentor separates its interactive PyQt5 annotation studio, async GPU inference engine (SAM2 + CoTracker3), and downstream YOLO dataset toolchain (`DatasetManager/`).

## System Overview

```mermaid
flowchart TD
    U[User / Annotator] --> UI[AnnotationWindow - PyQt5 Docks]
    DRIVER[run_main.py] --> MAINAPP[main_app.py]
    MAINAPP -->|interactive| SETUP[SetupDialog]
    MAINAPP -->|--demo| REG[demo_registry.py]
    MAINAPP --> PIPE[autosegmentor/pipeline.py]
    PIPE --> ENGINE[AutoSegmentorEngine]
    ENGINE --> FE[FrameExtractor]
    ENGINE --> UIH[UserInteractionHandler] --> UI
    UI -->|500ms debounce| PVT[PreviewThread -> SAM2]
    UI -->|Process Batch| BPT[BatchProcessorThread -> SAM2 + CoTracker3]
    PIPE --> POST[PoseExporter -> Overlays -> VideoCreator]
    UI -->|Ctrl+E| EXPD[ExportDialog] --> YDC[YoloProcessor] --> YOLO[(YOLO Dataset)]
```

## Package Layout

| Directory | Responsibility |
| :--- | :--- |
| `autosegmentor/core/` | `AutoSegmentorEngine.py` — main orchestrator subclassing `SAM2Model`. |
| `autosegmentor/ui/` | PyQt5 Midnight Slate studio (`MainWindow.py`, `AnnotationCanvas.py`, `SidePanel.py`, `SetupDialog.py`, `ExportDialog.py`, `NavigationManager.py`, `AnnotationManager.py`, `UserInteraction.py`, `UITheme.py`). |
| `autosegmentor/models/` | SAM2 (`SAM2Model.py`, `AppConfig.py`), CoTracker3 (`CoTrackerPredictor.py`), optical-flow fallback (`LKKeypointTracker.py`), and checkpoint resolver (`model_info.py`). |
| `autosegmentor/file_management/` | `FrameExtractor`, `FrameHandler`, `MaskProcessor`, `ImageOverlayProcessor`, `ImageCopier`, `PoseExporter`, `VideoCreator`, `FileManager`. |
| `autosegmentor/tools/` | `main_app.py`, `demo_registry.py`, pose exporters & visualizers. |
| `autosegmentor/tests/` | Unit, integration, and PyQt5 UI tests (`pytest`). |
| `DatasetManager/` | Standalone YOLO 3-in-1 exporter (`YolovDatasetManager/`) and offline `SyntheticEngine/`. |

## Async Threading Model

- **`PreviewThread`**: Fires after a 500 ms debounce timer when navigation pauses or points change, keeping rapid `A`/`D` scrubbing smooth.
- **`BatchProcessorThread`**: Builds an explicit per-batch stage plan (`copy` → `sam2` → `cotracker` → `save`) and emits per-frame progress and rolling ETA updates to the **Processing** dock.

For full details, see the [Architecture Guide on github.io](https://thippeswammy.github.io/AutoSegmentor/architecture/).

# Demos and Showcase

AutoSegmentor includes two zero-config bundled demos:

```bash
python run_main.py --demo list           # cat, road
python run_main.py --demo cat            # Full SAM2 + CoTracker3 pose pipeline
python run_main.py --demo road           # SAM2 segmentation-only dashcam demo
```

## 1. Cat Demo (SAM2 + CoTracker3 + YOLO Export)

<video controls preload="metadata" width="760" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/cat_poster.jpg">
  <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterCat.mp4" type="video/mp4">
</video>

1. Launch `python run_main.py --demo cat`.
2. Place 5 foreground (`Ctrl+LClick`) and 2 background (`Ctrl+RClick`) clicks on frame 0.
3. Press `Enter` to propagate the SAM2 mask and CoTracker3 5-point skeleton across the batch.
4. Scrub forward (`D`/`→`), drag any drifted keypoint (`Shift+LClick`), and continue batch propagation.
5. Press `Ctrl+S` to save and `Ctrl+E` to export detection, instance segmentation, and pose YOLO datasets.

## 2. Road Demo (SAM2 Mask-Only)

<video controls preload="metadata" width="760" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/road_poster.jpg">
  <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterRoad.mp4" type="video/mp4">
</video>

Demonstrates multi-object SAM2 segmentation across dashcam footage without CoTracker pose tracking.

## Adding a Custom Named Demo

Demos are discovered dynamically from `demo/*_session_state.json` via `autosegmentor/tools/demo_registry.py`:

1. Place your `.mp4` clip in `demo/videos/`.
2. Copy `demo/demo_session_state.json` to `demo/<name>_session_state.json`.
3. Update `video_inputs.template`, `models.pose.classes`, and `demo.name`.
4. Launch with `python run_main.py --demo <name>`.

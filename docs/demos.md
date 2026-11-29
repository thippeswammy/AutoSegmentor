# Demos & Video Showcase

AutoSegmentor ships with two bundled demos that run end to end with zero configuration:

- **`cat` (default)** — Full v3 pipeline: SAM2 mask propagation + CoTracker3 5-keypoint pose tracking + YOLO export.
- **`road`** — Dashcam segmentation showcase using SAM2 mask propagation only (no pose tracking).

```bash
python run_main.py --demo list           # cat, road
python run_main.py --demo                # launches default demo (cat)
python run_main.py --demo cat
python run_main.py --demo road
```

---

## 1. Cat Demo — Full SAM2 + CoTracker3 Pipeline

<div class="as-video-frame">
  <div class="as-video-chrome">
    <span class="as-video-dots"><span></span><span></span><span></span></span>
    <span class="as-video-title">python run_main.py --demo cat</span>
    <span class="as-video-badge">SAM2 + CoTracker3 + YOLO Export</span>
  </div>
  <video controls preload="metadata" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/cat_poster.jpg">
    <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterCat.mp4" type="video/mp4">
  </video>
  <div class="as-video-caption">
    Full-HD (1920&times;1080, 30fps) unedited recording of a real annotation session from first click to YOLO dataset export.
  </div>
</div>

### Step-by-step session walkthrough

<div class="as-steps">
  <div class="as-step">
    <div class="as-step-num">1</div>
    <h4>Launch &amp; Prompt</h4>
    <p>Start <code>--demo cat</code> and click 5 foreground + 2 background points on the subject in frame 0 only.</p>
  </div>
  <div class="as-step">
    <div class="as-step-num">2</div>
    <h4>Propagate Batch 1</h4>
    <p>Press <code>Enter</code> — SAM2 generates masks while CoTracker3 tracks all 5 pose keypoints across the batch.</p>
  </div>
  <div class="as-step">
    <div class="as-step-num">3</div>
    <h4>Scrub &amp; Refine</h4>
    <p>Navigate forward with <code>D</code>/<code>&rarr;</code>. Drag any drifted keypoint with <code>Shift+LClick</code>; process subsequent batches without re-annotating.</p>
  </div>
  <div class="as-step">
    <div class="as-step-num">4</div>
    <h4>Save &amp; Export</h4>
    <p>Press <code>Ctrl+S</code> to save and <code>Ctrl+E</code> to export <code>train/valid/test</code> + <code>data.yaml</code> for detection, segmentation, and pose.</p>
  </div>
</div>

---

## 2. Road Demo — SAM2 Multi-Object Segmentation

<div class="as-video-frame">
  <div class="as-video-chrome">
    <span class="as-video-dots"><span></span><span></span><span></span></span>
    <span class="as-video-title">python run_main.py --demo road</span>
    <span class="as-video-badge as-video-badge--amber">SAM2 Mask-Only</span>
  </div>
  <video controls preload="metadata" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/road_poster.jpg">
    <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterRoad.mp4" type="video/mp4">
  </video>
  <div class="as-video-caption">
    Dashcam road footage demonstrating SAM2-only multi-object mask propagation without CoTracker pose tracking.
  </div>
</div>

---

## Bundled Demo Comparison

| Demo | Footage | SAM2 Masks | CoTracker3 Pose | Highlights |
| :--- | :--- | :---: | :---: | :--- |
| `cat` *(default)* | Full-HD cat clip | :white_check_mark: | :white_check_mark: (5 keypoints) | Full end-to-end v3 pipeline: annotation, tracking, drift correction, 3-in-1 YOLO export |
| `road` | Dashcam recording | :white_check_mark: | :x: | Lightweight SAM2 segmentation-only mode carried over from v1/v2 |

!!! tip "Dynamic demo discovery"
    Each demo is defined by a `demo/*_session_state.json` config file. `autosegmentor/tools/demo_registry.py` scans `demo/` automatically — no hardcoded list needs updating when you add a new demo.

---

## Running on Your Own Video

For everyday labeling on your own footage, skip `--demo` altogether:

1. Place your video(s) into `workspace/VideoInputs/`.
2. Launch `python run_main.py` — the **Setup Launchpad** opens so you can pick the video range, configure SAM2 / CoTracker3, set batch size, and define custom pose keypoints.
3. See [Running on your own video](installation.md#running-on-your-own-video-not-a-demo) for full details.

### Creating a Reusable Named Demo

To register your own footage as a repeatable `--demo <name>` showcase:

1. Copy your video into `demo/videos/`.
2. Duplicate `demo/demo_session_state.json` (e.g. `demo/warehouse_demo_session_state.json`) and point `video_inputs.template` at your video.
3. Update `models.pose.classes` with your domain keypoints (e.g., pallet corners, forklift forks, robotic arm joints, or person landmarks).
4. Set a unique `demo.name` and launch:

```bash
python run_main.py --demo <your_name>
```

!!! info "Industrial & warehouse automation"
    Beyond the bundled clips, AutoSegmentor is designed for high-value robotics and warehouse datasets — pallets, forklifts, totes, and industrial equipment — turning a handful of manual clicks into thousands of labeled frames for custom YOLOv8/v11 pose and segmentation models.

## Footage Licensing

Both bundled demo clips are original project assets. See [`demo/videos/README.md`](https://github.com/thippeswammy/AutoSegmentor/blob/master/demo/videos/README.md) and [`assets/README.md`](https://github.com/thippeswammy/AutoSegmentor/blob/master/assets/README.md) for media guidelines and Git LFS embedding notes.

---
hide:
  - navigation
  - toc
---

<div class="as-hero" markdown>
  <div class="as-eyebrow">v3.0.1 &bull; SAM2 + CoTracker3 Studio</div>
  <h1>Turn raw video into <span class="as-gradient-text">YOLO-ready datasets</span> in clicks</h1>
  <p class="as-hero-lead">
    AutoSegmentor pairs Meta AI's <strong>Segment Anything Model 2 (SAM2)</strong> with
    <strong>CoTracker3</strong> inside a modern PyQt5 desktop studio — propagate pixel-accurate
    masks and pose skeletons across long footage, fix drift on the fly, and export detection,
    instance segmentation, and pose datasets in one keystroke.
  </p>
  <div class="as-hero-actions">
    <a class="as-btn as-btn-primary" href="installation/">Get Started &rarr;</a>
    <a class="as-btn as-btn-secondary" href="demos/">Watch Full Demos</a>
    <a class="as-btn as-btn-secondary" href="https://github.com/thippeswammy/AutoSegmentor">GitHub Repo</a>
  </div>
  <div class="as-pill-row">
    <span class="as-pill">pip install autosegmentor</span>
    <span class="as-pill">python run_main.py --demo cat</span>
    <span class="as-pill">Windows 11 &bull; Ubuntu 22.04 / 24.04</span>
  </div>
</div>

<div class="as-video-frame">
  <div class="as-video-chrome">
    <span class="as-video-dots"><span></span><span></span><span></span></span>
    <span class="as-video-title">AutoSegmentor &mdash; cat demo (SAM2 + CoTracker3)</span>
    <span class="as-video-badge">1080p &bull; Full Unedited Run</span>
  </div>
  <video controls preload="metadata" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/cat_poster.jpg">
    <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterCat.mp4" type="video/mp4">
  </video>
  <div class="as-video-caption">
    A handful of clicks on frame 0 propagates both the SAM2 segmentation mask and 5-keypoint CoTracker3 pose skeleton across batches — ending in a complete YOLO dataset export.
  </div>
</div>

<div class="as-stats">
  <div class="as-stat-card">
    <div class="as-stat-value">SAM2 + CoTracker3</div>
    <div class="as-stat-label">Mask propagation &amp; learned keypoint tracking</div>
  </div>
  <div class="as-stat-card">
    <div class="as-stat-value">3-in-1 Export</div>
    <div class="as-stat-label">Detection, Segmentation &amp; Pose together</div>
  </div>
  <div class="as-stat-card">
    <div class="as-stat-value">Dockable Studio</div>
    <div class="as-stat-label">PyQt5 Midnight Slate UI with async GPU threads</div>
  </div>
  <div class="as-stat-card">
    <div class="as-stat-value">Batch VRAM Safe</div>
    <div class="as-stat-label">Processes long footage on consumer GPUs</div>
  </div>
</div>

## How it works

<div class="as-steps">
  <div class="as-step">
    <div class="as-step-num">1</div>
    <h4>Prompt Frame 0</h4>
    <p>Place a few foreground (<code>Ctrl+LClick</code>) and background (<code>Ctrl+RClick</code>) clicks, or route individual points to SAM2 and CoTracker3.</p>
  </div>
  <div class="as-step">
    <div class="as-step-num">2</div>
    <h4>Propagate Batches</h4>
    <p>Press <code>Enter</code> to run SAM2 mask propagation and CoTracker3 pose tracking off the UI thread with live per-stage progress &amp; ETA.</p>
  </div>
  <div class="as-step">
    <div class="as-step-num">3</div>
    <h4>Review &amp; Correct Drift</h4>
    <p>Scrub smoothly with <code>A</code>/<code>D</code>, drag any drifted keypoint (<code>Shift+LClick</code>), and re-run mid-batch refinement when needed.</p>
  </div>
  <div class="as-step">
    <div class="as-step-num">4</div>
    <h4>Export YOLO Dataset</h4>
    <p>Press <code>Ctrl+E</code> to generate <code>train/valid/test</code> splits + <code>data.yaml</code> for detection, segmentation, and pose simultaneously.</p>
  </div>
</div>

## Quickstart

=== "Full repo (recommended — includes demos & DatasetManager)"

    ```bash
    git clone --recursive https://github.com/thippeswammy/AutoSegmentor.git
    cd AutoSegmentor
    python -m venv .venv && source .venv/bin/activate   # or .\.venv\Scripts\Activate.ps1 on Windows
    python install.py
    python run_main.py --demo cat
    ```

=== "PyPI package (annotation engine only)"

    ```bash
    pip install autosegmentor
    python install.py --checkpoints-only
    autosegmentor
    ```

## Core capabilities

<div class="grid cards" markdown>

-   :material-monitor-dashboard: **Modern PyQt5 Studio UI**

    ---

    Midnight Slate dark theme, dockable/floatable panels (Annotation, Processing, Log), corner magnifier, live mask opacity slider, and undo/redo history.

    [:octicons-arrow-right-24: User Guide &amp; Shortcuts](user-guide.md)

-   :material-vector-polygon: **SAM2 + CoTracker3 Fusion**

    ---

    Combine SAM2 temporal mask memory with CoTracker3 learned keypoint tracking (plus Lucas-Kanade optical-flow fallback) and per-point Scalable Model Routing.

    [:octicons-arrow-right-24: System Architecture](architecture.md)

-   :material-movie-open-play: **Zero-Config Bundled Demos**

    ---

    Run `cat` (full SAM2 + CoTracker3 pose pipeline) or `road` (dashcam SAM2 segmentation) immediately, or drop your own video into `workspace/VideoInputs/`.

    [:octicons-arrow-right-24: Watch All Demos](demos.md)

-   :material-database-export: **YOLO Export &amp; Synthetic Engine**

    ---

    Generate detection, instance segmentation, and pose datasets in one pass — then optionally multiply samples via copy-paste, lighting, and occlusion synthesis.

    [:octicons-arrow-right-24: Dataset Manager](dataset-manager.md)

</div>

## Road demo preview

<div class="as-video-frame">
  <div class="as-video-chrome">
    <span class="as-video-dots"><span></span><span></span><span></span></span>
    <span class="as-video-title">AutoSegmentor &mdash; road demo (SAM2 segmentation)</span>
    <span class="as-video-badge as-video-badge--amber">SAM2 Mask-Only Mode</span>
  </div>
  <video controls preload="metadata" poster="https://raw.githubusercontent.com/thippeswammy/AutoSegmentor/master/assets/road_poster.jpg">
    <source src="https://media.githubusercontent.com/media/thippeswammy/AutoSegmentor/master/assets/AutoSegmenterRoad.mp4" type="video/mp4">
  </video>
  <div class="as-video-caption">
    Multi-object dashcam road segmentation powered by SAM2 temporal mask propagation — launch directly via <code>python run_main.py --demo road</code>.
  </div>
</div>

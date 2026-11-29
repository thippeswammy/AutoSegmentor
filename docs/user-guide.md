# User Guide & Shortcuts

AutoSegmentor provides a full **Midnight Slate** PyQt5 desktop studio built around two primary windows: the **Setup Launchpad** (`SetupDialog`) and the dockable **Annotation Studio** (`AnnotationWindow`).

---

## 1. Setup Launchpad (`python run_main.py`)

Running `python run_main.py` without `--demo` opens the three-page Setup Launchpad:

<div class="grid cards" markdown>

-   :material-video-outline: **Videos**

    ---

    Configure your video path template (e.g. `./workspace/VideoInputs/Video{}.mp4`), start/count video range, maximum frame cap, output root, working directory, and post-run cleanup toggle.

-   :material-brain: **Models**

    ---

    Toggle **SAM2** mask generation and auto-prompt encoding, enable **CoTracker3** (learned) or **Lucas-Kanade** (optical flow) pose tracking, choose checkpoint paths, and define custom per-class keypoint lists.

-   :material-cog-outline: **Settings**

    ---

    Tune filename prefix, GPU **Batch Size** (lower to 8–16 on smaller GPUs), output FPS, pipeline mode (`all`, `mask_only`, `pose_only`), and Review Mode.

</div>

Clicking **Save Defaults** persists your choices into `workspace/inputs/config/default_config.yaml`, while **Launch Pipeline** saves the active `session_state.json` and launches the Annotation Studio.

---

## 2. Annotation Studio Layout

The main annotation window hosts a flexible, dockable workspace (`QMainWindow` embedded inside `AnnotationWindow`) whose layout is remembered automatically between sessions via `QSettings`:

- **Top Toolbar**: Shortcuts cheatsheet (++h++), batch/frame navigation, Reset (++r++), Toggle Mask (++m++), Class selector, Instance counter, Frame Jump box, and the primary **Process Batch** (++enter++) action.
- **Central Canvas**: Hardware-friendly pan/zoom canvas with complementary high-contrast point/skeleton colors (automatically contrasted against each class's mask color), optional crosshair (++c++), grid (++g++), and an interactive corner magnifier (++z++).
- **Annotation Dock (Right)**:
  - **Navigation**: Current batch/frame index, zoom percentage, and batch progress bar.
  - **Current Tool**: Active mode (`Segment` / `Pose`), class color indicator, and instance ID.
  - **Annotations**: Live list of placed foreground (`+`) and background (`−`) coordinates.
  - **Keypoints** *(pose mode)*: Per-keypoint completion checklist with manual visibility (`Vis`) override checkboxes.
  - **Model Routing**: Per-click routing checkboxes for **Mask (SAM)** and **Pose (CoTracker)** plus **Auto-Shift Instance**.
  - **Live Config**: Real-time **Mask α** opacity slider (0–100%), **Pt Size** spinner (2–20 px), and **Propagate Backward** toggle for mid-batch refinements.
  - **Export Dataset**: Opens the YOLO Export Dialog (++ctrl+e++).
- **Processing Dock (Left)**: Displays the exact per-batch execution plan (`Copy frames`, `SAM2 mask generation`, `CoTracker point tracking`, `Save tracked keypoints`) with live per-frame progress and rolling ETA estimates.
- **Log Dock (Bottom)**: Timestamped VS Code–style output console recording batch progress and warnings.

!!! tip "Customizing panels"
    Drag any dock panel to snap it to another edge, float it onto a second monitor, or close it. Re-open closed panels anytime via **View → Panels**.

---

## 3. Scalable Model Routing

Not every click needs to go to both models. Use **Model Routing** (in the right sidebar or via shortcuts) to direct clicks per point:

| Shortcut | Action |
| :--- | :--- |
| ++shift+s++ | Toggle routing to **SAM2** (segmentation mask) |
| ++shift+p++ | Toggle routing to **CoTracker3** (pose keypoints) |
| ++shift+a++ | Route to **all** models |
| ++shift+n++ | Route to **none** |
| ++ctrl+shift+"LClick"++ / ++ctrl+shift+"RClick"++ | Quick one-off **mask-only** foreground/background point (bypasses pose skeleton) |

---

## 4. Complete Keyboard & Mouse Shortcuts

Press ++h++ inside the app at any time to open the built-in shortcut cheatsheet.

### Navigation

| Action | Control |
| :--- | :--- |
| Previous frame *(hold to scroll)* | ++a++ or ++arrow-left++ |
| Next frame *(hold to scroll)* | ++d++ or ++arrow-right++ |
| Previous batch | ++bracket-left++ |
| Next batch | ++bracket-right++ |
| Jump to specific frame | Type frame number in **Jump** box + ++enter++ |

### Annotation & Editing

| Action | Control |
| :--- | :--- |
| Add foreground (positive) point | ++ctrl+"LClick"++ |
| Add background (negative) point | ++ctrl+"RClick"++ |
| Add mask-only foreground / background point | ++ctrl+shift+"LClick"++ / ++ctrl+shift+"RClick"++ |
| Move existing point / correct drifted keypoint | ++shift+"LClick"++ drag |
| Delete point or toggle keypoint visibility | Right-click on point → context menu |
| Undo | ++ctrl+z++ or ++u++ |
| Redo | ++ctrl+y++ |
| Reset all points on current frame | ++r++ |
| Skip current pose keypoint | ++space++ |
| Switch class (1–9) | ++1++ – ++9++ |
| Next / Previous instance | ++tab++ / ++shift+tab++ |

### Processing & Export

| Action | Control |
| :--- | :--- |
| Process current batch (SAM2 + CoTracker3) | ++enter++ |
| Save progress | ++ctrl+s++ |
| Open YOLO Dataset Export dialog | ++ctrl+e++ |
| Save and finish manual annotation phase | ++ctrl+enter++ |
| Close window | ++ctrl+w++ |
| Quit without saving | ++ctrl+q++ |

### View Controls

| Action | Control |
| :--- | :--- |
| Toggle mask overlay | ++m++ |
| Toggle crosshair | ++c++ |
| Toggle alignment grid | ++g++ |
| Toggle corner zoom magnifier | ++z++ |
| Zoom in / Zoom out | ++plus++ / ++minus++ or Mouse Wheel |
| Pan canvas | Left-click drag or Middle-click drag |
| Show shortcuts overlay | ++h++ |

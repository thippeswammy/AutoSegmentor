# User Guide and Shortcuts

AutoSegmentor's desktop interface uses a **Midnight Slate** PyQt5 theme (`autosegmentor/ui/UITheme.py`) across two main windows:

1. **Setup Launchpad (`SetupDialog`)** — Sidebar navigation across **Videos**, **Models**, and **Settings** to configure inputs, SAM2/CoTracker3 parameters, and pose keypoints before launch.
2. **Annotation Studio (`AnnotationWindow`)** — Dockable workspace with **Annotation** (right), **Processing** (left), and **Log** (bottom) docks. Layout persists automatically via `QSettings`; reopen closed panels from **View → Panels**.

## Scalable Model Routing

Route individual clicks to **SAM2**, **CoTracker3**, or **both** from the **Model Routing** panel or via shortcuts:

| Shortcut | Effect |
| :--- | :--- |
| `Shift + S` | Toggle SAM2 mask routing |
| `Shift + P` | Toggle CoTracker3 pose routing |
| `Shift + A` | Route to all models |
| `Shift + N` | Route to no models |
| `Ctrl + Shift + LClick/RClick` | One-off mask-only foreground/background click (skips pose skeleton) |

## Complete Keyboard & Mouse Shortcuts

Press **`H`** inside the studio to view the built-in shortcut cheatsheet at any time.

### Navigation
| Action | Control |
| :--- | :--- |
| Previous / Next frame *(hold to scroll)* | `A` / `D` or `←` / `→` |
| Previous / Next batch | `[` / `]` |
| Jump to frame | Enter frame # in Jump box + `Enter` |

### Annotation & Editing
| Action | Control |
| :--- | :--- |
| Foreground / Background point | `Ctrl + LClick` / `Ctrl + RClick` |
| Mask-only point (skip pose) | `Ctrl + Shift + LClick` / `Ctrl + Shift + RClick` |
| Move point / correct drifted keypoint | `Shift + LClick` drag |
| Delete point / toggle keypoint visibility | `RClick` on point → context menu |
| Undo / Redo / Reset frame | `Ctrl + Z` (or `U`) / `Ctrl + Y` / `R` |
| Skip pose keypoint | `Space` |
| Switch class (1–9) | `1` – `9` |
| Next / Previous instance | `Tab` / `Shift + Tab` |

### Processing & View
| Action | Control |
| :--- | :--- |
| Process current batch | `Enter` |
| Save progress / Export YOLO dataset | `Ctrl + S` / `Ctrl + E` |
| Save & finish manual annotation | `Ctrl + Return` |
| Toggle Mask / Crosshair / Grid / Corner Zoom | `M` / `C` / `G` / `Z` |
| Zoom in / out & Pan canvas | `+` / `-` / Scroll & `LClick`/`MClick` drag |
| Show shortcuts / Close / Quit without saving | `H` / `Ctrl + W` / `Ctrl + Q` |

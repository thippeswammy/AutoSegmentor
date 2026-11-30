# Assets

Media used by the top-level [`README.md`](../README.md), the **GitHub Wiki** (`wiki/`), and the **Live Showcase site** (`docs/` → `https://thippeswammy.github.io/AutoSegmentor/`). Demo *input* footage processed by the pipeline lives in [`demo/videos/`](../demo/videos/README.md).

## Contents

| File | Storage | Used in | Description |
| :--- | :--- | :--- | :--- |
| `AutoSegmenterCat.mp4` | Git LFS (~58 MB) | `github.io` live showcase | Full 1080p (51s) unedited recording of `--demo cat` (SAM2 + CoTracker3 + YOLO export). |
| `AutoSegmenterRoad.mp4` | Git LFS (~88 MB) | `github.io` live showcase | Full 1080p (37s) recording of `--demo road` (SAM2 multi-object segmentation). |
| `cat_preview.webp` | Plain Git (~1.6 MB) | `README.md`, GitHub Wiki | Animated 760px WebP timelapse of the Cat demo — plays inline natively on GitHub.com. |
| `road_preview.webp` | Plain Git (~2.9 MB) | `README.md`, GitHub Wiki | Animated 760px WebP timelapse of the Road demo — plays inline natively on GitHub.com. |
| `cat_poster.jpg` | Plain Git (~77 KB) | `github.io` video poster & UI spotlight | Representative frame of the Annotation Studio mid-session. |
| `road_poster.jpg` | Plain Git (~111 KB) | `github.io` video poster | Representative frame of the multi-class dashcam masks. |

## Why Two Media Formats?

1. **GitHub `README.md` & GitHub Wiki** strip raw HTML `<video>` tags in Markdown. Animated `.webp` files (`cat_preview.webp`, `road_preview.webp`, kept under GitHub Camo's 5 MB proxy limit) autoplay natively inline and link directly to the full 1080p interactive players on `github.io`.
2. **GitHub Pages (`thippeswammy.github.io/AutoSegmentor/`)** pulls the Git LFS `.mp4` files during CI (`.github/workflows/deploy-docs.yml`), remuxes them losslessly with `ffmpeg -c copy -movflags +faststart`, and serves them from the same origin (`media/*.mp4`) with the proper `video/mp4` MIME type and instant scrubbing — avoiding `media.githubusercontent.com`'s `application/octet-stream` header and GitHub LFS's 1 GB/month free bandwidth cap.

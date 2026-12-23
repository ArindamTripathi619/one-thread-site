# AGENTS.md

## Project shape
- Static single-page app (no package manager/build system/CI): `index.html` holds UI + Fourier-wheel drawing logic; `trace.js` is the browser photo-trace module; `trace.py` is a Playwright automation script.
- Runtime assets are local and referenced by relative path: `vendor/` (MediaPipe vision bundle + WASM) and `models/` (`face_landmarker.task`, `selfie_multiclass_256x256.tflite`). Keep the repo-root layout intact.

## How it works
- `index.html` loads `trace.js` as an ES module and expects `window.tracePhoto(img)` to return traced stroke sets (`null` on no face / unsupported image).
- `trace.js` uses MediaPipe `FaceLandmarker` + `ImageSegmenter` from `./vendor/...` and `./models/...` to build contour/stroke paths used by the wheel renderer.
- `trace.py` serves the repo over a temporary local HTTP server, opens the page with Playwright Chromium, drives the UI (`#lamp` -> `#file` -> `#ok`), then writes `wheels.json` and `preview.png` in the current working directory.

## Commands / verification
- Run locally (needed for ES module/WASM/model fetches): `python3 -m http.server 8000` then open `http://127.0.0.1:8000/`.
- Automated trace export (from repo root): `python3 trace.py photo.jpg` (requires `pip install playwright` and `playwright install chromium`). Produces `wheels.json` and `preview.png`.
- No lint/typecheck/test suite is configured in this repo; verify changes by loading the page and exercising the photo -> fix -> play flow (or by running `trace.py` on a sample image).

## Gotchas
- `trace.py` launches Chromium with `--enable-unsafe-swiftshader`; if Playwright/browser deps are missing it fails before tracing.
- `trace.js` returns `null` when no face landmarks are detected (UI shows the "handsome sandwich" message); face-photo input is assumed.
- `trace.py` uses the page's own UI contract (`#lamp`, `#file`, `#ok`, `#s`, `#note`, `#fix`); UI ID/flow changes must be reflected there.

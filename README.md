# Smart Colour-Based Object Detection & Tracking System
### using Classical Digital Image Processing and Deep Learning

[![CI](https://github.com/sananmalik/colour-based-object-detection-tracking-system/actions/workflows/ci.yml/badge.svg)](https://github.com/sananmalik/colour-based-object-detection-tracking-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![YOLO11](https://img.shields.io/badge/YOLO11n-Ultralytics-purple)
![CPU only](https://img.shields.io/badge/GPU-not%20needed-lightgrey)

**Course:** Digital Image Processing · **Class:** CS 5A · **Instructor:** Sir Sehryar Ahmad Khan

**Team:** Naveed Ahmed, M Zeeshan, Sanan Malik

This project detects, labels, counts and tracks objects by their **colour** in two ways and compares them:

1. **Classical DIP:** colour-space conversion, HSV thresholding (with optional adaptive thresholds), morphology, contours, moments, a clutter filter and a Kalman-filter tracker. Every step is written and explained by us.
2. **Deep learning:** **YOLO11n**, both the pre-trained COCO model and a copy we fine-tuned on our shapes. Each object's dominant colour is found with **K-Means** (written in NumPy) and named in HSV or CIELAB, giving labels like "Blue Bus". Tracking uses ByteTrack or our Kalman tracker.

A Part 1 module demonstrates the colour image processing syllabus: colour spaces, histograms, equalization, enhancement, filtering and pseudo-colouring. It includes operations **implemented from scratch** and compared with OpenCV. Everything runs on a **normal laptop CPU** (no GPU needed) and can be used through a **Streamlit GUI**.

![GUI: colour detection page](docs/screenshots/gui_colour_detection.png)

## Contents
- [Highlights](#highlights)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Key results](#key-results)
- [The five most advanced parts](#the-five-most-advanced-parts)
- [Screenshots](#screenshots)
- [Project structure](#project-structure)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Concepts covered](#concepts-covered)
- [Documentation and viva preparation](#documentation-and-viva-preparation)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

---

## Highlights
- **Two complete pipelines, one comparison:** classical HSV detection and YOLO11n + K-Means, tested on the same scenes in 7 lighting and background conditions.
- **Measured, not claimed:** F1 over 3 independent runs, confusion matrices, an ablation study, tracking MOTA and ID switches, speed per stage, and real-photo IoU.
- **Beyond the syllabus:** a Kalman tracker with Hungarian assignment, adaptive thresholds (Otsu + percentile), a noise-aware clutter filter, K-Means in CIELAB, and a fine-tuned YOLO.
- **From-scratch NumPy code**, checked against OpenCV by automated tests: grayscale, HSV, histogram equalization, pseudo-colour and K-Means.
- **Fast on a CPU:** the classical detector is about 6× faster than YOLO11n at 640 px (about 150 against 25 FPS on our 2.3 GHz test CPU).
- **Usable:** a Streamlit GUI with webcam and video tracking, a line-crossing counter, CSV and MP4 downloads, and clear error messages.
- **Engineered:** one settings file (`config.py`), logging, type hints and docstrings, 121 pytest tests and GitHub Actions CI.

---

## Quick start
```bash
pip install -r requirements.txt
```
```bash
streamlit run app.py
```
Open <http://localhost:8501>. Full setup steps (virtual environment, offline use) are in [Setup](#setup).

---

## How it works

```
                 Input: sample image / upload / webcam / video
                                     |
          +--------------------------+---------------------------+
          |                                                      |
 CLASSICAL (Part 2A)                                 DEEP LEARNING (Part 2B)
 Gaussian blur -> BGR to HSV                         YOLO11n (COCO or fine-tuned)
 [adaptive S_min / V_min]                            -> boxes, classes (NMS)
 inRange per colour (red = 2 ranges)                 per box: centre 60 % -> LAB
 opening + closing                                   K-Means k = 3 -> biggest cluster
 contours, area >= 500 px, [clutter filter]          -> colour name ("Blue Bus")
 moments -> centroid, approxPolyDP -> shape
          |                                                      |
          +--------------------------+---------------------------+
                                     |
          TRACKING: centroid | Kalman + Hungarian | ByteTrack  ->  line counter
                                     |
          OUTPUT: annotated image / video, counts, time per stage, CSV, MP4
                                     |
          EVALUATION (Part 3): synthetic scenes with ground truth, 7 conditions,
          IoU >= 0.5 + correct colour -> precision, recall, F1; MOTA; FPS; ablation
```

Part 1 (colour spaces, histograms, enhancement, filters) feeds both pipelines: white balance + CLAHE is the "enhancement" option, and the median filter is the recommended noise filter.

---

## Key results

All results are reproducible with `python run_part3_demo.py`. The full tables are in [`outputs/part3/results_table.md`](outputs/part3/results_table.md).

**F1 score on synthetic scenes** (40 per condition, mean of 3 independent runs; standard deviations are at most 0.05; every object has a slightly different colour):

| Condition | RGB | HSV | HSV + enhancement | **HSV improved** | YOLO (COCO) | **YOLO fine-tuned** |
|---|---|---|---|---|---|---|
| normal | 0.82 | 1.00 | 1.00 | 0.97 | 0.56 | 1.00 |
| low light | 0.00 | 0.32 | 0.68 | **1.00** | 0.04 | 0.57 |
| bright light | 0.00 | 0.86 | 0.84 | 0.86 | 0.49 | **0.88** |
| shadow | 0.37 | 0.96 | 0.95 | **0.97** | 0.49 | 0.94 |
| colour cast | 0.60 | 0.68 | **0.96** | 0.63 | 0.26 | 0.71 |
| noise | 0.83 | **1.00** | 0.88 | 0.96 | 0.03 | 0.97 |
| cluttered background | 0.30 | 0.36 | 0.34 | 0.67 | 0.01 | **1.00** |

"HSV improved" = adaptive S/V thresholds + clutter filter. "YOLO fine-tuned" was trained on synthetic scenes of the same kind (different seeds), so its scores are optimistic. In bright light the best three methods (0.86–0.88) differ by no more than the run-to-run variation.

**Tracking** (5 synthetic videos with an occluder): the Kalman tracker has **13 identity switches against 30** for the original centroid tracker, at the same MOTA (0.87). Running detection every 2nd frame doubles the speed for 0.02 MOTA. The fine-tuned YOLO11n with the Kalman tracker reaches the same MOTA (0.87; 0.88 when it detects every 2nd frame). With ByteTrack it has the highest MOTA (0.89), because low-confidence boxes keep partly hidden balls, but also the most identity switches (35).

**Colour naming** given the true box: CIELAB distance is correct for 94 % of objects in low light, against 57 % for the HSV rules. It is also a little better under a colour cast (81 % against 75 %). In the other conditions the HSV rules are better, for example 86 % against 59 % in bright light.

**Speed on CPU (640×480)**, measured on an Intel Xeon at 2.3 GHz:

| Method | FPS |
|---|---|
| Classical, 6 colours | ≈150 |
| Classical, 6 colours + Kalman tracking | ≈130 |
| Classical improved (adaptive + clutter filter) | ≈90 |
| YOLO11n at 320 px | ≈66 |
| YOLO11n at 640 px, every 2nd frame | ≈40 |
| YOLO11n at 640 px | ≈25 |
| YOLO11n at 640 px, ONNX Runtime | ≈21 (slower here) |

**Model upgrade, YOLOv8n → YOLO11n** (`28_yolo_upgrade.png`):

| Model | Parameters | ms / frame (640 px) | Mean F1 (COCO model) | Mean F1 (fine-tuned) | Tracking MOTA (fine-tuned + Kalman) |
|---|---|---|---|---|---|
| YOLOv8n | 3.16 M | 43.3 | 0.07 | 0.87 | 0.68 |
| **YOLO11n** | **2.62 M** | 43.0 | **0.26** | 0.87 | **0.87** |

YOLO11n is 17 % smaller at the same speed, its COCO model finds far more objects, and the fine-tuned model loses far fewer partly hidden balls. After fine-tuning both give the same F1, because their remaining errors come from colour naming, which is the same for both.

**Main findings:**
- **HSV is far more robust to lighting than RGB.** Hue stays constant when an object gets darker; RGB values do not. Only over-exposure moves the hue, because a channel clips at 255.
- **Each improvement fixes one condition:** adaptive thresholds fix low light, the clutter filter doubles F1 on clutter, enhancement fixes colour casts. The ablation study shows that combining all of them is not best everywhere.
- **Fine-tuning makes YOLO the best method on cluttered scenes** (COCO model 0.01 → fine-tuned 1.00), but it still misses some partly hidden objects.
- **ONNX Runtime was not faster than PyTorch on our CPU**; skipping frames was.
- **Before detection, a median filter is the safest choice against noise** (F1 ≥ 0.99 for Gaussian noise up to σ = 60 and salt-and-pepper noise up to 60 %). The bilateral filter fails on strong noise.
- **The line-crossing counter needs a good tracker:** near the occluding bar the Kalman tracker counts 21 of 28 crossings, the centroid tracker only 7.
- **In YOLO, the network takes about 85 % of the time;** our K-Means colour step adds about 1 ms per box.
- **Only one real photo is hand-labelled so far**, so the real-photo accuracy numbers are only indicative.

Accuracy numbers are deterministic: the test scenes are seeded, so you get the same values. FPS depends on your computer. The speed values above come from the Xeon CPU and were not measured again when the accuracy tables were last updated.

---

## The five most advanced parts

| # | Part | What it does | Result |
|---|---|---|---|
| 1 | **Kalman filter + Hungarian assignment** (`tracking.py`) | Predicts where each object should be, so a hidden object keeps its ID; pairs tracks and detections optimally | ID switches 30 → 13 |
| 2 | **Adaptive thresholds** (`adaptive_sv`) | S_min from Otsu's method, V_min from the 90th percentile of V, so the limits follow the lighting | low-light F1 0.32 → 1.00 |
| 3 | **Clutter filter** (`filter_clutter`) | Rejects ragged or textured regions (solidity, Laplacian texture), with a limit that rises with the estimated noise | cluttered-scene F1 0.36 → 0.67 |
| 4 | **K-Means in CIELAB** (`dominant_colour`) | Finds the main colour inside a YOLO box; k-means++ and 3 attempts | low-light colour naming 57 % → 94 % |
| 5 | **Transfer learning** (`train_custom_yolo.py`) | Fine-tunes YOLO11n on 400 generated images, on a CPU | cluttered-scene F1 0.01 → 1.00 |

Each part is explained step by step, with code, a worked example and its limits, in [`docs/advanced_parts.md`](docs/advanced_parts.md).

---

## Screenshots

The screenshots were taken on a busy laptop, so the times they show are higher than in the speed table above.

| Home | Colour Spaces |
|---|---|
| ![Home](docs/screenshots/gui_home.png) | ![Colour Spaces](docs/screenshots/gui_colour_spaces.png) |
| **Enhancement** | **YOLO Detection** |
| ![Enhancement](docs/screenshots/gui_enhancement.png) | ![YOLO Detection](docs/screenshots/gui_yolo_detection.png) |
| **Comparison** | **Part 3 results in the GUI** |
| ![Comparison](docs/screenshots/gui_comparison.png) | ![Comparison results](docs/screenshots/gui_comparison_results.png) |

---

## Project structure

```
├── config.py                 # all settings in one place: paths, HSV ranges, detector defaults, upload limits
├── app.py                    # Part 4 - Streamlit GUI: sidebar, input image, page selection
├── app_common.py             # GUI parts shared by pages: model loading, results panel, video/webcam loops
├── app_pages/                # one file per GUI page (home, colour_spaces, enhancement, colour_detection, ...)
├── ui_components.py          # reusable GUI parts: cards, tables, charts, bounding boxes
├── styles.py                 # GUI stylesheet (dark theme)
├── colour_processing.py      # Part 1 - colour spaces, histograms, enhancement, filters, from-scratch code
├── classical_detection.py    # Part 2A - HSV detection, morphology, contours, shapes, tracking
├── yolo_detection.py         # Part 2B - YOLO11n + K-Means dominant colour + colour filter
├── tracking.py               # Kalman-filter multi-object tracker (Hungarian assignment)
├── counting.py               # line-crossing counter (uses the track IDs)
├── evaluation.py             # Part 3 - test scenes, conditions, metrics, tracking, ablation, FPS
├── utils.py                  # shared helpers (I/O, threaded camera, HSV/LAB colour naming, test data)
├── train_custom_yolo.py      # fine-tunes YOLO11n on synthetic shape scenes -> models/
├── annotate.py               # draw boxes on your own photos -> sample_images/labels/*.json
├── run_part1_demo.py         # generates outputs/part1 figures
├── run_part2_demo.py         # generates outputs/part2 figures + tracking video
├── run_part3_demo.py         # runs the evaluation -> outputs/part3 (CSV, tables, charts)
├── requirements.txt
├── packages.txt              # system packages for Streamlit Community Cloud
├── setup.cfg                 # flake8 and pytest settings
├── .streamlit/config.toml    # GUI theme / settings
├── .github/workflows/ci.yml  # GitHub Actions: lint + unit tests on every push
├── tests/                    # pytest unit tests (test_scratch_vs_opencv.py: our NumPy code vs OpenCV)
├── models/yolo11n_shapes.pt  # our fine-tuned YOLO11n (5.5 MB)
├── sample_images/            # fruits.jpg, baboon.jpg (see CREDITS.md); labels/ = hand-made boxes
├── outputs/                  # all generated figures and results (part1, part2, part3)
└── docs/
    ├── dip_concepts.md         # every DIP concept in simple words (start here for the viva)
    ├── part1_concepts.md       # detailed notes: colour processing
    ├── part2_concepts.md       # detailed notes: detection & tracking
    ├── part3_evaluation.md     # methodology, results, discussion, limitations, future work
    ├── viva_questions.md       # 22 likely viva questions with answers
    ├── viva_guide.md           # full viva preparation guide (90 Q&A, formulas, results)
    ├── viva_guide.pdf          # the same guide as a PDF
    ├── advanced_parts.md       # the five most advanced parts, explained step by step
    ├── tough_viva_questions.md # ten hard questions with model answers and follow-ups
    ├── presentation_outline.md # 10-slide presentation plan
    ├── report_structure.md     # report template with references
    ├── report/                 # the project report: Project_Report.pdf and its source
    └── screenshots/            # GUI screenshots
```

---

## Setup

You need **Python 3.10–3.13**. No GPU is needed.

1. Get the code:
   ```bash
   git clone https://github.com/sananmalik/colour-based-object-detection-tracking-system.git
   ```
   ```bash
   cd colour-based-object-detection-tracking-system
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   ```
   Activate it on Windows:
   ```bash
   .venv\Scripts\activate
   ```
   Or on macOS / Linux:
   ```bash
   source .venv/bin/activate
   ```

3. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```

`ultralytics` installs PyTorch. The default build is fine on a CPU-only laptop. If you want a smaller download, install the CPU-only build of PyTorch first by following the instructions on pytorch.org. On the first YOLO run, Ultralytics downloads `yolo11n.pt` (about 5.4 MB) into the project folder automatically. To work offline later (for example in the viva), run the YOLO page once while you have internet, or copy `yolo11n.pt` into the project folder.

---

## How to run

### The GUI
```bash
streamlit run app.py
```
Then open the link it prints (normally <http://localhost:8501>).

The app uses a dark theme. The **sidebar** has the page navigation and the settings, grouped in sections that open and close:
- **Input source:** sample image, uploaded image, webcam snapshot (the camera picture opens large in the main area) or video.
- **Image size and lighting:** maximum image side (for speed) and a simulated lighting condition (low light, bright light, shadow, colour cast or noise).
- Settings for the current page, such as detection mode, morphology or YOLO confidence.

| Page | What you can do |
|---|---|
| Home | Project overview, summary figures (colour spaces, algorithms, average FPS, objects detected) and the processing pipeline. |
| Colour Spaces | RGB, HSV, LAB, YCrCb and Gray channels with one-line explanations, interactive histograms, and RGB vs V-channel equalization with the hue-shift metric. Compare our from-scratch code with OpenCV. |
| Enhancement | Gamma, contrast stretching, CLAHE, Gray-World, Gaussian, median and bilateral filters (with PSNR), pseudo-colouring. A before/after slider (or side-by-side view), brightness histogram and download button. |
| Colour Detection | Eight preset colours (red, orange, yellow, green, cyan, blue, purple, pink), each with its own saturation and brightness minimums, which you can also **set by hand**; or a custom HSV range. **Click on the image to pick a colour**. Adaptive S/V thresholds, clutter filter, morphology and area settings, Kalman or centroid tracker, **save/load settings as JSON**, a results panel with **time per stage** and **CSV download**, masks, a morphology explorer, and video or live-webcam tracking with motion trails, an optional **line-crossing counter**, and downloads of the processed video (MP4), the detections of every frame (CSV) and the line crossings (CSV). |
| YOLO Detection | COCO or our fine-tuned model; HSV or CIELAB colour naming; optional ONNX Runtime; confidence, input size and k settings; colour and class filters; time per stage (pre-processing, network, NMS, K-Means); video and live webcam with ByteTrack or Kalman tracking, "run YOLO every N frames", the line-crossing counter and the same MP4 and CSV downloads. |
| Comparison | Classical DIP and YOLO11 side by side on the current image, a lighting test, and the Part 3 evaluation: F1 with error bars, confusion matrices, ablation, colour naming, tracking (MOTA), speed, the labelled-photo results (with mean IoU and a confusion matrix), the noise / pre-filter test, the line-counter accuracy and the time per stage. |
| About | Team, course details, library versions and the list of implemented algorithms. |

Charts are interactive (Plotly): hover to see values. The before/after slider is plain HTML and JavaScript inside the app, so it works offline.

**Live webcam:** keep *Sample images* as the input source, open the *Colour Detection* or *YOLO Detection* page, go to the **Video and webcam** tab and switch on **Start live webcam**. It reads the camera of the computer that runs Streamlit, so run the app on your own laptop to use it. The *Webcam* input source is different: it takes one photo through the browser.

### Command-line demos (figures for the report)
Generate the Part 1 figures (colour processing) in `outputs/part1`:
```bash
python run_part1_demo.py
```
Generate the Part 2 figures (detection and tracking) and the tracking video in `outputs/part2`:
```bash
python run_part2_demo.py
```
Run the Part 3 evaluation (about 10–15 min on a laptop CPU; `--quick` takes about 2 min) to write the CSVs, tables and charts in `outputs/part3`:
```bash
python run_part3_demo.py
```

Useful options:
- `run_part1_demo.py`: `--image photo.jpg`, `--webcam`, `--show`
- `run_part2_demo.py`: `--no-yolo`
- `run_part3_demo.py`: `--quick`, `--no-yolo`

Running with `--quick` or `--no-yolo` overwrites the full results, so run the full version last.

### Desktop tools (OpenCV windows; need a screen and webcam)
HSV trackbar tuner on the webcam (`p` prints the range, `q` quits):
```bash
python classical_detection.py --tune
```
HSV trackbar tuner on a photo:
```bash
python classical_detection.py --tune --image photo.jpg
```
Live colour tracking with motion trails on the webcam:
```bash
python classical_detection.py --track
```
Run YOLO with colour labels on a photo, keeping only red and blue objects:
```bash
python yolo_detection.py --image photo.jpg --only red blue
```
Run YOLO with colour labels on the webcam:
```bash
python yolo_detection.py --video 0
```
Run our fine-tuned model with ByteTrack, CIELAB colour names, and YOLO on every 2nd frame:
```bash
python yolo_detection.py --video 0 --model models/yolo11n_shapes.pt --bytetrack --naming lab --every 2
```
Use ONNX Runtime instead of PyTorch (the model is exported once to `models/`):
```bash
python yolo_detection.py --video 0 --onnx
```
Live tracking with the original centroid tracker instead of the Kalman filter:
```bash
python classical_detection.py --track --tracker centroid
```

### Fine-tuning YOLO and labelling photos
Re-train the fine-tuned model (generates 480 synthetic images in `datasets/`, about 30–60 min on a CPU):
```bash
python train_custom_yolo.py
```
**Real test set.** The real-photo results are only meaningful with 20–30 labelled photos. To build the set:
1. Take 20–30 photos with a phone of everyday objects with clear colours (fruit, mugs, balls, bottles, toys, stationery). Vary the scene: indoor and outdoor light, a dim room, a busy background, several objects per photo.
2. Put them in one folder, for example `my_photos/` (JPG or PNG).
3. Label them. Drag a box around every coloured object, press SPACE to keep it, ESC when done, then type each colour in the terminal. The photos are copied into `sample_images/`, and photos that already have labels are skipped:
```bash
python annotate.py "my_photos/*.jpg"
```
4. Run `python run_part3_demo.py`. Table 7 then reports precision, recall, F1 and mean IoU for the classical and YOLO methods on your photos, and `27_real_confusion.png` shows which colours are confused.

### Tests
```bash
pip install pytest flake8
```
```bash
pytest
```
```bash
flake8
```
The same checks run on GitHub Actions on every push (`.github/workflows/ci.yml`). The YOLO tests are skipped when `ultralytics` is not installed.

What the tests cover:

| File | What it checks |
|---|---|
| `test_scratch_vs_opencv.py` | Our NumPy grayscale, HSV, histogram equalization, pseudo-colour and K-Means give the same result as OpenCV (at most 1 grey level apart), including edge cases (black, white, flat and pure-colour images) |
| `test_detection.py`, `test_colour_naming.py` | HSV detection, red hue wrap-around, shapes, adaptive thresholds, clutter filter, colour names |
| `test_tracking.py`, `test_metrics.py` | Kalman tracker, Hungarian assignment, IoU, precision / recall, CLEAR-MOT |
| `test_phase3.py` | Line counter, time per stage, noise filters, real-photo IoU and confusion |
| `test_phase4.py` | Settings come from `config.py`; invalid or tiny uploads, a missing camera, a camera that sends nothing, empty detections and broken label files give a clear message instead of a crash |
| `test_fixes.py` | Every hue belongs to exactly one colour, cyan and pink are detected, saved settings load again and a bad settings file gives a clear message, ByteTrack keeps low-confidence boxes only for objects it already knows |

### Settings and logging
- Every setting (HSV ranges, minimum area, YOLO confidence and input size, upload limits, camera index and timeout, team details) is in `config.py`. Change it there and the app, the detectors and the demo scripts all use the new value.
- The scripts and the app write progress and problems with Python's `logging` module (time, level, module), not `print`. Messages appear in the terminal. To see more detail, set `LOG_LEVEL = logging.DEBUG` in `config.py`.

### Deploying to Streamlit Community Cloud
1. Sign in at <https://share.streamlit.io> with the GitHub account that owns the repository.
2. Click **Create app**, choose this repository, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12, then click **Deploy**.

`packages.txt` installs the system libraries OpenCV needs. The first build takes several minutes because PyTorch is large. On the cloud, the live webcam does not work (the server has no camera); use uploaded images, the webcam snapshot or videos instead.

---

## Concepts covered

| Syllabus topic | Where it is used |
|---|---|
| Colour models (RGB, HSV, LAB, YCrCb, Gray) | `convert_colour_spaces`, channel explanations |
| Histogram and histogram equalization | `equalize_hsv_v`, `equalize_rgb_separately`, `histogram_equalization_scratch` |
| Point operations (gamma, contrast stretching, LUTs) | `gamma_correction`, `contrast_stretching` |
| Adaptive equalization (CLAHE) | `clahe_on_lab` |
| Colour constancy / white balance | `gray_world_white_balance` |
| Spatial filtering (Gaussian, median, bilateral) | `gaussian_filter`, `median_filter`, `bilateral_filter`, `psnr` |
| Pseudo-colour image processing | `pseudo_colour`, `pseudo_colour_scratch` |
| Segmentation by colour thresholding | `threshold_hsv`, `colour_mask` |
| Morphological image processing | `morph`, `clean_mask` |
| Contours, moments, shape description | `find_objects`, `classify_shape` |
| Adaptive thresholding (Otsu, percentiles) | `adaptive_sv` |
| Region features (solidity, texture, noise estimate) | `filter_clutter`, `noise_sigma` |
| Perceptual colour space (CIELAB, Delta E) | `lab_colour_name` |
| Object tracking (centroid, Kalman filter, Hungarian, ByteTrack) | `CentroidTracker`, `KalmanTracker`, `YOLODetector.track` |
| Clustering (K-Means) | `kmeans_numpy`, `dominant_colour` |
| CNN object detection and transfer learning (YOLO) | `YOLODetector`, `train_custom_yolo.py` |
| Evaluation (IoU, P/R/F1, confusion matrix, ablation, MOTA, PSNR, FPS) | `evaluation.py` |

**Written from scratch with NumPy only:** RGB→HSV, RGB→Gray, histogram equalization, K-Means and a heat-map colour map. All are checked against OpenCV, and the from-scratch HSV and equalization outputs agree with OpenCV's on 100 % of pixels (within ±1).

---

## Documentation and viva preparation

| Document | Use it for |
|---|---|
| [`docs/report/Project_Report.pdf`](docs/report/Project_Report.pdf) | **The project report** to submit (print-ready A4, 19 pages). Source: `project_report.md`; rebuild with `python docs/report/build_report.py` (needs `markdown`, `pypdf` and Node Playwright) |
| [`docs/viva_guide.pdf`](docs/viva_guide.pdf) | **Start here.** Everything in one file (31 pages): concepts, results, formulas, 90 questions with answers, demo script, checklist, plus the ten tough questions and the five advanced parts as appendices |
| [`docs/advanced_parts.md`](docs/advanced_parts.md) | The five most advanced parts, with code, worked examples and limits |
| [`docs/tough_viva_questions.md`](docs/tough_viva_questions.md) | Ten hard questions an examiner may ask about our results, with follow-ups |
| [`docs/dip_concepts.md`](docs/dip_concepts.md) | Every DIP concept in simple words |
| [`docs/part1_concepts.md`](docs/part1_concepts.md), [`docs/part2_concepts.md`](docs/part2_concepts.md) | Detailed notes on colour processing, and on detection and tracking |
| [`docs/part3_evaluation.md`](docs/part3_evaluation.md) | Evaluation method, all results, discussion and future work |
| [`docs/viva_questions.md`](docs/viva_questions.md) | 22 likely questions with short answers |
| [`docs/presentation_outline.md`](docs/presentation_outline.md), [`docs/report_structure.md`](docs/report_structure.md) | Slide plan and report template |

---

## Limitations
- Most accuracy numbers come from synthetic scenes; only one real photo is hand-labelled.
- The fine-tuned YOLO model knows only four synthetic shapes and was tested on the same kind of images.
- Colour boundaries (HSV ranges, CIELAB prototypes) are chosen by hand.
- No single combination of enhancement, adaptive thresholds and clutter filter is best in every condition.
- Shape labels only make sense for flat shapes.
- ONNX Runtime did not speed up YOLO on our CPU.

See [`docs/part3_evaluation.md`](docs/part3_evaluation.md) for the full discussion and future work.

---

## Acknowledgements
Built with [OpenCV](https://opencv.org), [NumPy](https://numpy.org), [Matplotlib](https://matplotlib.org), [Streamlit](https://streamlit.io), [Plotly](https://plotly.com/python/), [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), [ONNX Runtime](https://onnxruntime.ai) and [lap](https://github.com/gatagat/lap). Sample image credits are in [`sample_images/CREDITS.md`](sample_images/CREDITS.md).

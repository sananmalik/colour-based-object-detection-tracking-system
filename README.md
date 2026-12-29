# Smart Colour-Based Object Detection & Tracking System

A computer vision project that detects, identifies, counts, and tracks objects based on colour using **classical Digital Image Processing (DIP)** and **YOLO11n deep learning**.

The project brings together image enhancement, colour-space analysis, object detection, multi-object tracking, quantitative evaluation, and an interactive Streamlit application.

<p align="center">
  <img src="docs/screenshots/gui_colour_detection.png" alt="Colour detection interface" width="900">
</p>

<p align="center">
  <a href="https://github.com/sananmalik/colour-based-object-detection-tracking-system/actions/workflows/ci.yml">
    <img src="https://github.com/sananmalik/colour-based-object-detection-tracking-system/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%20–%203.13-blue" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.x-green" alt="OpenCV">
  <img src="https://img.shields.io/badge/YOLO11-Ultralytics-purple" alt="YOLO11">
  <img src="https://img.shields.io/badge/Interface-Streamlit-red" alt="Streamlit">
  <img src="https://img.shields.io/badge/Runtime-CPU%20compatible-lightgrey" alt="CPU compatible">
</p>

---

## Overview

This system explores two complementary ways to detect and track coloured objects:

| Pipeline | Approach | Main techniques |
|---|---|---|
| **Classical computer vision** | Detect objects using colour information | HSV thresholding, morphological operations, contours, shape analysis, adaptive thresholds |
| **Deep learning** | Detect object classes, then identify their dominant colour | YOLO11n, non-maximum suppression, K-Means clustering, HSV/CIELAB colour naming |

Both pipelines can be used with image and video inputs. Their outputs can be tracked, counted, visualised, and evaluated.

The project also includes a dedicated colour image-processing module and an interactive interface for experimenting with the algorithms.

## Features

### Colour image processing
- RGB, HSV, CIELAB, YCrCb, and grayscale colour representations.
- Per-channel and interactive histogram analysis.
- Histogram equalisation and contrast enhancement.
- Gamma correction, contrast stretching, and Gray-World white balance.
- CLAHE for local contrast enhancement.
- Gaussian, median, and bilateral filtering.
- Pseudo-colour mapping.
- Selected image-processing operations implemented in NumPy and tested against OpenCV.

### Classical colour-based detection
- Eight colour presets: red, orange, yellow, green, cyan, blue, purple, and pink.
- Custom HSV threshold selection.
- Interactive colour selection from an image.
- Morphological opening and closing.
- Contour extraction, area filtering, centroid calculation, and shape approximation.
- Optional adaptive saturation and brightness thresholds.
- Noise-aware clutter filtering.
- Detection masks and per-stage processing measurements.

### YOLO11n detection and colour identification
- Pre-trained COCO and project fine-tuned YOLO11n models.
- Object bounding boxes and class labels.
- Dominant-colour extraction using K-Means clustering.
- HSV and CIELAB-based colour naming.
- Object-class and colour filtering.
- Configurable confidence and input resolution.
- Optional ONNX Runtime support.

### Multi-object tracking and counting
- Centroid-based tracking.
- Kalman-filter tracking with Hungarian assignment.
- ByteTrack integration for the YOLO pipeline.
- Object identity tracking and motion trails.
- Optional detection on every Nth frame.
- Configurable line-crossing counter.
- Processed MP4 video and CSV downloads.

### Evaluation and comparison
- Reproducible synthetic test scenes with ground-truth annotations.
- Seven simulated conditions: normal, low light, bright light, shadow, colour cast, noise, and clutter.
- Precision, recall, F1 score, and confusion matrices.
- Intersection over Union (IoU) for bounding-box evaluation.
- Tracking metrics including MOTA and identity switches.
- Ablation studies and stage-level performance measurements.
- Classical versus deep-learning comparison.

### Interactive application
- Streamlit-based graphical interface.
- Sample images, uploaded images, webcam snapshots, and video inputs.
- Separate pages for colour spaces, enhancement, classical detection, YOLO detection, and comparison.
- Interactive charts, detection visualisations, and configurable settings.
- CSV and MP4 export options.

---

## System architecture

```text
                 IMAGE / VIDEO / WEBCAM INPUT
                              |
                   Optional preprocessing
                              |
               +--------------+--------------+
               |                             |
       CLASSICAL PIPELINE              YOLO11n PIPELINE
               |                             |
          BGR to HSV                  Object detection
               |                             |
       Colour thresholding             Bounding boxes
               |                             |
       Morphological filters           NMS and class labels
               |                             |
       Contour extraction               K-Means clustering
               |                             |
       Shape and centroid                Colour naming
               |                             |
               +--------------+--------------+
                              |
                       TRACKING LAYER
                              |
             Centroid / Kalman / ByteTrack
                              |
                       LINE COUNTING
                              |
                    VISUALISED OUTPUT
                              |
              Annotated image / video / CSV
                              |
                    EVALUATION MODULE
```

The colour-processing module provides preprocessing and enhancement operations that can be applied before detection.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing, colour conversion, morphology, and contours |
| NumPy | Array processing and from-scratch algorithms |
| Ultralytics YOLO11n | Deep-learning object detection |
| Matplotlib | Static figures and plots |
| Pandas | Evaluation tables and CSV data |
| lap | Linear assignment for object tracking |
| Streamlit | Interactive web application |
| Plotly | Interactive charts and visualisation |
| pytest | Automated testing |
| GitHub Actions | Continuous integration |

---

## Screenshots

| Application home | Colour-space analysis |
|---|---|
| ![Home](docs/screenshots/gui_home.png) | ![Colour spaces](docs/screenshots/gui_colour_spaces.png) |

| Image enhancement | YOLO detection |
|---|---|
| ![Enhancement](docs/screenshots/gui_enhancement.png) | ![YOLO detection](docs/screenshots/gui_yolo_detection.png) |

| Pipeline comparison | Evaluation dashboard |
|---|---|
| ![Comparison](docs/screenshots/gui_comparison.png) | ![Evaluation](docs/screenshots/gui_comparison_results.png) |

---

## Experimental results

The repository includes a reproducible evaluation pipeline. The figures below are from the project's recorded synthetic-scene experiments; they are not a guarantee of performance on arbitrary real-world footage.

### Detection F1 score

The following table compares the recorded F1 scores across the seven test conditions.

| Condition | RGB | HSV | HSV + enhancement | HSV improved | YOLO11n COCO | YOLO11n fine-tuned |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 0.82 | 1.00 | 1.00 | 0.97 | 0.56 | 1.00 |
| Low light | 0.00 | 0.32 | 0.68 | **1.00** | 0.04 | 0.57 |
| Bright light | 0.00 | 0.86 | 0.84 | 0.86 | 0.49 | **0.88** |
| Shadow | 0.37 | 0.96 | 0.95 | **0.97** | 0.49 | 0.94 |
| Colour cast | 0.60 | 0.68 | **0.96** | 0.63 | 0.26 | 0.71 |
| Noise | 0.83 | **1.00** | 0.88 | 0.96 | 0.03 | 0.97 |
| Cluttered background | 0.30 | 0.36 | 0.34 | 0.67 | 0.01 | **1.00** |

**Important evaluation context:** the fine-tuned YOLO model was trained on synthetic scenes generated by the same scene-generation approach, using different random seeds. This makes the results useful for controlled comparison, but they should not be interpreted as independent real-world benchmark performance.

### Tracking results

In the recorded synthetic-video experiment with an occluder:

- The Kalman tracker reduced identity switches from **30 to 13** compared with the original centroid tracker.
- Both achieved a recorded MOTA of **0.87**.
- YOLO11n with ByteTrack achieved a recorded MOTA of **0.89**, with 35 identity switches.

MOTA and identity switches measure different aspects of tracking quality; neither should be interpreted alone.

### Recorded CPU performance

The following FPS measurements were recorded on an Intel Xeon CPU at 2.3 GHz, using 640 × 480 input unless otherwise specified.

| Method | Recorded FPS |
|---|---:|
| Classical detector, six colours | ≈150 |
| Classical detector + Kalman tracking | ≈130 |
| Improved classical detector | ≈90 |
| YOLO11n, 320 px | ≈66 |
| YOLO11n, 640 px, every second frame | ≈40 |
| YOLO11n, 640 px | ≈25 |
| YOLO11n, 640 px, ONNX Runtime | ≈21 |

Actual performance varies with processor, input resolution, camera, and runtime environment.

For full methodology, metrics, ablation results, and limitations, see [Part 3: Evaluation](docs/part3_evaluation.md) and [the recorded results table](outputs/part3/results_table.md).

---

## Getting started

### Requirements

- Python **3.10–3.13**
- pip
- A supported operating system (Windows, Linux, or macOS)
- Webcam only if you intend to use camera features

A GPU is not required for the CPU workflows demonstrated by the project. YOLO inference and evaluation can be slower on CPU.

### 1. Clone the repository

```bash
git clone https://github.com/sananmalik/colour-based-object-detection-tracking-system.git
cd colour-based-object-detection-tracking-system
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally:

```text
http://localhost:8501
```

On the first run, the Ultralytics runtime may download the pre-trained YOLO11n weights. An internet connection is therefore recommended for the initial YOLO setup.

---

## Running the project

### Streamlit application

```bash
streamlit run app.py
```

### Generate Part 1: colour-processing demonstrations

```bash
python run_part1_demo.py
```

Generates colour-processing figures in `outputs/part1/`.

### Generate Part 2: detection and tracking demonstrations

```bash
python run_part2_demo.py
```

Generates detection figures and tracking outputs in `outputs/part2/`.

### Run Part 3: evaluation

```bash
python run_part3_demo.py
```

Runs the synthetic-scene evaluation and generates result tables, CSV files, and charts in `outputs/part3/`. The full evaluation can take several minutes on a laptop CPU.

### Run tests

```bash
pytest
```

The repository also includes GitHub Actions CI for automated linting and testing on Python 3.10 and 3.12. YOLO-dependent tests are skipped in the lightweight CI environment because PyTorch is not installed there.

---

## Project structure

```text
.
├── app.py                    # Streamlit entry point
├── app_common.py             # Shared application and inference helpers
├── app_pages/                # Individual GUI pages
├── config.py                 # Central application and detector settings
├── colour_processing.py      # Colour-space and image-processing operations
├── classical_detection.py    # Classical HSV-based object detection
├── yolo_detection.py         # YOLO11n detection and colour identification
├── tracking.py               # Kalman and multi-object tracking logic
├── counting.py               # Line-crossing counter
├── evaluation.py             # Evaluation datasets and metrics
├── utils.py                  # Shared utilities
├── train_custom_yolo.py      # Fine-tuning workflow
├── annotate.py               # Image annotation helper
├── run_part1_demo.py         # Colour-processing demonstrations
├── run_part2_demo.py         # Detection and tracking demonstrations
├── run_part3_demo.py         # Evaluation runner
├── requirements.txt          # Python dependencies
├── models/                   # Fine-tuned model weights
├── sample_images/            # Sample inputs and annotations
├── tests/                    # Automated tests
├── outputs/                  # Generated figures and evaluation results
└── docs/                     # Technical documentation and viva resources
```

---

## Documentation

The repository includes technical and academic documentation:

| Document | Description |
|---|---|
| [DIP concepts](docs/dip_concepts.md) | Core image-processing concepts explained simply |
| [Part 1 concepts](docs/part1_concepts.md) | Colour spaces, histograms, enhancement, and filtering |
| [Part 2 concepts](docs/part2_concepts.md) | Classical detection, YOLO, and tracking |
| [Part 3 evaluation](docs/part3_evaluation.md) | Experimental methodology, metrics, results, and limitations |
| [Advanced parts](docs/advanced_parts.md) | Five advanced implementation details |
| [Viva guide](docs/viva_guide.md) | Detailed viva preparation guide |
| [Viva questions](docs/viva_questions.md) | Common viva questions and answers |
| [Tough viva questions](docs/tough_viva_questions.md) | Challenging technical questions |
| [Presentation outline](docs/presentation_outline.md) | Suggested presentation structure |
| [Report structure](docs/report_structure.md) | Project report structure |
| [Full project report (PDF)](docs/report/Project_Report.pdf) | Complete written project report |

---

## Contributing

Contributions are welcome. Please read the [contribution guidelines](CONTRIBUTING.md) for development setup, testing, and pull-request expectations.

## Limitations

- Classical colour thresholding can be affected by strong illumination changes, colour overlap, and complex backgrounds.
- Adaptive thresholds and clutter filtering improve selected conditions but do not eliminate all false detections.
- YOLO inference is slower than the classical pipeline on the recorded CPU environment.
- The fine-tuned model uses synthetic training data; performance on diverse real-world objects needs broader validation.
- The real-photo evaluation set is limited, so real-world accuracy conclusions are preliminary.
- Tracking may lose identities during long occlusions or when detections are missed.
- FPS results depend on hardware and runtime configuration.

## Future improvements

Potential next steps include:

- Expand the annotated real-world dataset across different cameras and lighting conditions.
- Evaluate generalisation on independent datasets and unseen object categories.
- Improve occlusion handling and track re-identification.
- Explore model quantisation and inference optimisation.
- Add broader automated integration and performance tests.

## Team

**Course:** Digital Image Processing  
**Class:** CS 5A  
**Instructor:** Sir Sehryar Ahmad Khan

**Project team:**
- Naveed Ahmed
- M Zeeshan
- Sanan Malik

## Acknowledgements

- [OpenCV](https://opencv.org/) for computer vision and image-processing tools.
- [Ultralytics](https://www.ultralytics.com/) for YOLO model tooling.
- [Streamlit](https://streamlit.io/) for the interactive application framework.
- The open-source Python ecosystem for scientific computing and testing tools.

---

<p align="center">
  Built as a Digital Image Processing course project.
  <br>
  <a href="https://github.com/sananmalik">GitHub: @sananmalik</a>
</p>

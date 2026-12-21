# Viva Preparation Guide

**Smart Colour-Based Object Detection and Tracking System using Classical DIP and Deep Learning**

Digital Image Processing · CS 5A · Instructor: Sir Sehryar Ahmad Khan

Team: Naveed Ahmed, Muhammad Zeeshan, Sanan Malik

This one document holds everything needed for the viva: what the project does, how every part works, the numbers to remember, the code map, a demo script and about 90 questions with answers. Read it from top to bottom once, then use the checklists in the last section.

---

## Contents

1. How to use this guide
2. The project in 60 seconds
3. Objectives and scope
4. System architecture
5. Part 1: colour image processing
6. Part 2A: classical detection, step by step
7. Part 2B: YOLOv8 + K-Means colour
8. Tracking and the line counter
9. Part 3: how we evaluated
10. Results: the numbers to remember
11. The five most advanced parts, explained simply
12. From-scratch code and the tests that check it
13. Software quality (config, logging, error handling, tests)
14. Part 4: the GUI and the live demo script
15. Code map: where everything is
16. Formula sheet
17. Viva questions and answers
18. Trap questions, limitations and honest answers
19. Glossary
20. Last-day checklist and team split

---

## 1. How to use this guide

- **Every member must be able to explain every part.** Examiners often ask a question to the person who did *not* write that part.
- **Answer in three steps:** what it is (one sentence), why we used it (one sentence), our evidence (a number or a figure from our results). Example: "We detect in HSV because hue stays the same when brightness changes. In bright light RGB scored F1 0.00 and HSV 0.86."
- **If you do not know, say so** and say how you would find out. Never invent a number.
- **Numbers in this guide** come from our last full run of `python run_part3_demo.py` on our CPU laptop. Accuracy numbers are the same on every computer (the test scenes are generated with fixed seeds). Speed (ms, FPS) depends on the computer.

---

## 2. The project in 60 seconds

> "Our system finds objects by their colour, names them, counts them and tracks them in video. We built it in two ways. The **classical** way uses only image processing: convert to HSV, threshold each colour, clean the mask with morphology, find contours, and track the centroids with a Kalman filter. The **deep learning** way uses YOLOv8n to find objects and K-Means to find each object's main colour, giving labels like 'Blue Bus'. We then **compared both scientifically** on generated scenes with known answers under seven conditions: normal, low light, bright light, shadow, colour cast, noise and clutter. The classical method is about six times faster and needs no training, but clutter fools it. YOLO knows *what* an object is, and after fine-tuning it handles clutter, but it is slower and misses partly hidden objects. Everything runs on a laptop CPU and has a Streamlit GUI."

The three sentences to remember:
1. **HSV beats RGB under changing light** because hue stays the same when brightness changes.
2. **Classical is fast and explainable but only knows colour; YOLO knows what objects are but is slower.** The best system is a hybrid.
3. **Each improvement fixes one specific failure:** adaptive thresholds fix low light, white balance + CLAHE fix colour casts, the clutter filter fixes busy backgrounds, the Kalman filter fixes identity switches.

---

## 3. Objectives and scope

| Objective | Where it is done |
|---|---|
| Apply the colour image processing syllabus (colour models, histograms, enhancement, filtering, pseudo-colour) | Part 1, `colour_processing.py`, GUI pages Colour Spaces and Enhancement |
| Detect, label, count and track coloured objects with classical DIP | Part 2A, `classical_detection.py`, `tracking.py`, `counting.py` |
| Detect objects with deep learning and find their colour | Part 2B, `yolo_detection.py` |
| Compare both methods with proper metrics under different conditions | Part 3, `evaluation.py`, `run_part3_demo.py` |
| Make everything usable without code | Part 4, `app.py` (Streamlit) |
| Run without a GPU | Everything is tested on a CPU laptop |

**Out of scope:** 3-D position, training on a large real dataset, GPU optimisation.

---

## 4. System architecture

```
                         Input: sample image / upload / webcam / video
                                            |
                         Optional: simulated lighting condition (Part 3)
                                            |
            +-------------------------------+-------------------------------+
            |                                                               |
   CLASSICAL PIPELINE (Part 2A)                                 DEEP LEARNING PIPELINE (Part 2B)
   Gaussian blur 5x5                                            YOLOv8n (COCO or fine-tuned)
   BGR -> HSV                                                   -> boxes, classes, confidence (NMS)
   [adaptive S_min / V_min]                                     For each box:
   inRange per colour (red = 2 ranges)                            central 60 %, resize 40x40, -> LAB
   opening + closing (5x5 ellipse)                                K-Means k = 3 (k-means++, 3 tries)
   findContours, area >= 500 px                                   biggest cluster -> colour name
   [clutter filter: solidity, texture]                          Label "Blue Bus"
   moments -> centroid, approxPolyDP -> shape
   Label "Red Circle", count per colour
            |                                                               |
            +-------------------------------+-------------------------------+
                                            |
                 TRACKING: centroid tracker | Kalman + Hungarian | ByteTrack (YOLO)
                 LINE COUNTER: counts each track ID once per direction
                                            |
                 OUTPUT: annotated image/video, counts, CSV, MP4, time per stage
                                            |
           EVALUATION (Part 3): synthetic scenes with ground truth, 7 conditions,
           IoU >= 0.5 + correct colour -> precision, recall, F1; MOTA; FPS; ablation
```

**Part 1** (colour spaces, histograms, enhancement, filters, pseudo-colour) feeds the pipelines: white balance + CLAHE is the "enhancement" option, and the median filter is the recommended noise filter.

---

## 5. Part 1: colour image processing

### 5.1 Image basics
- A colour image is a **3-D array** height × width × 3, `uint8`, values **0–255**.
- **OpenCV uses BGR order**, Matplotlib and Streamlit use RGB. We convert only when showing an image (`utils.bgr_to_rgb`). If you forget, red and blue swap.
- A **look-up table (LUT)** precomputes the output for all 256 input values. Gamma correction, equalization and pseudo-colour are LUTs, so they are very fast.

### 5.2 Colour models

| Model | Channels | Why it matters for us |
|---|---|---|
| RGB | amount of red, green, blue light | Brightness is mixed into all three channels, so a shadow changes R, G and B together. Bad for colour detection. |
| HSV | Hue (which colour, an angle), Saturation (purity), Value (brightness = max(R,G,B)) | Lighting mainly changes V; **hue stays stable**. We detect in HSV. OpenCV stores H as 0–179 (degrees ÷ 2) to fit one byte. Red sits at both ends, so it needs **two ranges**. |
| CIELAB | L (lightness), a (green–red), b (blue–yellow) | **Perceptually uniform**: distance matches how different colours look. We enhance only L (colours stay the same) and name YOLO colours by LAB distance. |
| YCrCb | Y (luma), Cr, Cb (colour differences) | Used by JPEG; colour stored at lower resolution. Popular for skin detection. |
| Gray | Y = 0.299 R + 0.587 G + 0.114 B | Weights follow the eye's sensitivity (most to green). |

### 5.3 Histograms and equalization
- A **histogram** counts how many pixels have each value. Dark image: counts on the left. Low contrast: a narrow peak.
- **Histogram equalization** uses the cumulative histogram (CDF) as the mapping:
  `new(k) = round((cdf(k) − cdf_min) / (N − cdf_min) × 255)`. The result has a roughly flat histogram and more contrast.
- **Do not equalize R, G and B separately.** Each channel gets a different curve, so the R:G:B ratio changes, and that ratio is the hue. We measured an average **hue shift of about 60°** that way, against **0.1°** when equalizing only V of HSV.
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization): splits the image into 8×8 tiles and equalizes each (adaptive = local contrast), and clips each histogram at `clipLimit` so noise in flat areas is not amplified. We apply it to **L of LAB**.

### 5.4 Enhancement
- **Gamma correction:** `out = 255 · (in/255)^(1/γ)`. In our formula γ > 1 brightens dark regions. Non-linear: shadows change more than highlights.
- **Contrast stretching:** linear map of [low, high] to [0, 255], with low and high at the **2nd and 98th percentiles**, so a few extreme pixels do not spoil it.
- **Gray-World white balance:** assumes the average colour of a scene is gray; multiplies each channel by `mean of all channels / mean of this channel`. Removes colour casts (yellow indoor light).

### 5.5 Noise and filters
- **Gaussian noise:** small random change on every pixel. **Salt-and-pepper:** random pure black and white pixels.
- **Gaussian filter:** weighted average (bell-shaped kernel). Good for Gaussian noise, blurs edges.
- **Median filter:** takes the median of the neighbourhood (non-linear). **Best for salt-and-pepper**, because an extreme value is never the median. Keeps edges.
- **Bilateral filter:** weights neighbours by distance **and** colour similarity, so edges stay sharp. It **fails on strong noise**, because a noise pixel is very different from its neighbours, so it is barely averaged (our Table 9).
- **Kernel size is odd** (3, 5, 7) so there is a centre pixel.
- **PSNR** = 10·log10(255² / MSE) in dB; higher means closer to the clean image.

### 5.6 Pseudo-colour
People can tell apart about 30 gray levels but thousands of colours. Pseudo-colour maps each gray level to a colour (heat map), so hidden detail becomes visible (thermal cameras, CT/MRI, depth maps). A colour map is simply **three LUTs**. Our `pseudo_colour_scratch` builds a black → red → yellow → white map by hand, and the test checks that it equals `cv2.applyColorMap` with the same table.

---

## 6. Part 2A: classical detection, step by step

`classical_detection.detect_colours()`. For each step: what, why, and the setting (all settings are in `config.py`).

| # | Step | What it does | Why | Setting |
|---|---|---|---|---|
| 1 | Gaussian blur | Smooths the image | Single noisy pixels would become tiny false blobs | 5×5 (`BLUR_KSIZE`) |
| 2 | BGR → HSV | Separates colour from brightness | Hue is stable under lighting changes | `cv2.cvtColor` |
| 3 | Adaptive S/V (optional) | Computes `V_min`, `S_min` from this image | Fixed thresholds fail in dark scenes | `V_min = clip(0.25 × 90th percentile of V, 20, 100)`, `S_min = clip(0.6 × Otsu(S), 40, 110)` |
| 4 | Thresholding | `cv2.inRange(hsv, lower, upper)` per colour gives a binary mask | Segmentation by colour | `COLOUR_RANGES`; red = 0–9 **or** 170–179 |
| 5 | Morphology | **Opening** (erode, then dilate) removes specks; **closing** (dilate, then erode) fills holes | One clean blob per object | 5×5 ellipse (`MORPH_KSIZE`) |
| 6 | Contours | `cv2.findContours` traces each blob's outline | Turns pixels into objects | external contours only |
| 7 | Area filter | Drops blobs smaller than the minimum | Removes leftover noise | 500 px (`MIN_AREA`) |
| 8 | Clutter filter (optional) | Rejects ragged or textured blobs | Busy backgrounds create false objects | solidity ≥ 0.75, texture ≤ 0.8 + 0.06 × noise σ |
| 9 | Box, centroid | `boundingRect`; centroid from **moments**: cx = M10/M00, cy = M01/M00 | Position for drawing and tracking | |
| 10 | Shape | `approxPolyDP` (Douglas–Peucker), ε = 4 % of perimeter. 3 corners = triangle; 4 = square/rectangle (by the **rotated** box ratio, `minAreaRect`); circularity 4πA/P² > 0.8 = circle | Label "Red Circle" | |
| 11 | Count | Detections per colour | Output | `count_by_colour` |

**Why S_min and V_min?** Hue is meaningless for grayish (low S) and very dark (low V) pixels. Without them, gray walls and black shadows would get random colours.

**Why does weak salt-and-pepper noise not hurt?** Black and white pixels have low saturation, so they fail `S_min`, and opening removes what is left.

---

## 7. Part 2B: YOLOv8 + K-Means colour

### 7.1 YOLO
- **YOLO = "You Only Look Once"**: a **single-stage** CNN detector. One forward pass predicts all boxes, classes and confidences, so it is fast. (Two-stage detectors such as Faster R-CNN first propose regions, then classify them.)
- **YOLOv8n** = nano version: about **3.2 M parameters, 6 MB**, pre-trained on **COCO (80 classes)**: person, car, bus, bottle, ...
- Steps and our time per stage (640 px): pre-processing (resize/pad to 640, normalise to 0–1) ≈ 1 ms → **network ≈ 28.5 ms (over 90 % of the time)** → post-processing: **confidence threshold** (0.35) and **NMS** ≈ 0.6 ms.
- **NMS (non-maximum suppression):** when several boxes overlap the same object, keep the most confident one and delete those with IoU above a limit.
- **Fine-tuning (transfer learning):** we started from the COCO weights and trained 25 epochs on 400 synthetic images of our four shapes (`train_custom_yolo.py`). Early layers (edges, textures) are reused, so a small dataset is enough. Labels in YOLO format: `class x_centre y_centre width height`, all divided by image size.

### 7.2 Dominant colour with K-Means (`dominant_colour`, `kmeans_numpy`)
1. Keep the **central 60 %** of the box (corners are usually background).
2. Resize to **40×40 = 1600 pixels** (fast on CPU) and convert to **CIELAB**.
3. **K-Means, k = 3**, written in NumPy:
   1. Choose 3 starting centres with **k-means++** (each new centre is a pixel far from the centres already chosen).
   2. Assign every pixel to its nearest centre.
   3. Move each centre to the mean of its pixels.
   4. Repeat 2–3 until the centres stop moving.
   5. Do it **3 times** from different starts, keep the result with the smallest total squared distance (inertia), as `cv2.kmeans` does.
4. The **largest cluster** is the dominant colour. If it is white/gray/black (windows, tyres) and a coloured cluster has at least 25 % of the pixels, report the coloured one ("Red Car" with dark windows).
5. **Name the colour**: HSV rules (hue range; low S = gray/white; low V = black) or the nearest CIELAB prototype.

**Speed:** about 4–5 ms per box in NumPy against 0.7 ms for `cv2.kmeans` (compiled C++). To keep it fast we compute squared distances with one matrix product, using |p − c|² = |p|² − 2 p·c + |c|², and the cluster means with `np.bincount`.

**Story for the viva:** our new test compared `kmeans_numpy` with `cv2.kmeans` and found that with plain random starts our version sometimes merged two colours and split a third. Adding k-means++ and 3 attempts fixed it (0 failures in 200 trials). This is exactly why we compare our code with OpenCV.

---

## 8. Tracking and the line counter

### 8.1 Centroid tracker (original, `CentroidTracker`)
Each frame, every detection is matched to the **nearest existing track of the same colour** within 80 px. Unmatched detections start new IDs; a track missing for more than 10 frames is deleted. Each track keeps its last 40 centroids, which are drawn as the **motion trail**. It fails when objects cross or are hidden.

### 8.2 Kalman tracker (`tracking.py`)
- **State** per object: (x, y, vx, vy). **Constant-velocity model.**
- **Predict:** move each track by its velocity: x' = F·x, and its uncertainty grows.
- **Match:** cost = distance between **predicted** positions and detections; the **Hungarian algorithm** (`lap` library, Jonker–Volgenant) finds the best one-to-one assignment. Pairs farther than 80 px are not matched.
- **Correct:** blend the prediction and the measurement with the **Kalman gain** (more trust to whichever is less uncertain).
- **Occlusion:** while an object is hidden, the prediction keeps moving the track for up to 15 frames, so it keeps its ID when it reappears.
- Result: **identity switches 30 → 13** at the same speed.

### 8.3 ByteTrack (YOLO)
Built into Ultralytics. Its trick: a **second matching round with low-confidence boxes**, so a partly hidden object (which gets a low score) keeps its track.

### 8.4 Frame skipping (`FrameSkipper`)
Run the detector only every N-th frame; in between, the Kalman filter **predicts** the boxes. Every 2nd frame almost doubles the FPS for a small accuracy loss.

### 8.5 Line counter (`counting.py`)
- A line from A to B. For a point P, the sign of the **cross product** (B − A) × (P − A) says on which side P is.
- When a **track ID** changes side, and the crossing point lies within the segment, it is counted once per direction (`forward` / `backward`), also per colour.
- **Why it needs tracking:** without stable IDs, an object that gets a new ID after an occlusion is never seen changing side. Near the occluding bar, Kalman counted 21 of 28 crossings, the centroid tracker 7.

---

## 9. Part 3: how we evaluated

- **Synthetic scenes with ground truth** (`evaluation.make_scene`): 4–7 shapes in 6 colours on a gradient background. Every object gets its **own random colour variation** (hue ± 4, saturation × 0.75–1.0, brightness × 0.8–1.0) and shading. The generator records the true box and colour, so accuracy can be measured exactly.
- **40 scenes per condition, repeated on 3 independent test sets** (seeds 100, 1100, 2100). Tables show mean ± standard deviation (at most 0.05), so differences larger than about 0.05 are real.
- **7 conditions:** normal; low light (× 0.3 + noise σ 5); bright light (× 1.5 + 50, clips); shadow (region at 45 %); colour cast (B × 0.75, R × 1.3); noise (Gaussian σ 25); cluttered background (60 coloured lines + 25 blobs).
- **6 methods:** RGB threshold (baseline), HSV threshold, HSV + enhancement, HSV improved (adaptive + clutter filter), YOLOv8n COCO + K-Means, YOLOv8n fine-tuned.
- **Fairness:** the RGB baseline gets the same knowledge as HSV (the centre of each HSV range, converted to BGR, ± 60). The COCO model is scored on box and colour only (it cannot know "triangle"). The fine-tuned model was trained on different seeds (no test image seen).
- **Metric:** a detection is a **true positive** if **IoU ≥ 0.5 and the colour is correct**. Precision, recall, F1. Tracking: MOTA and ID switches. Speed: ms per frame and FPS. Plus an **ablation study**, a **confusion matrix**, a **noise/filter test**, a **line-counting test**, **time per stage**, and **real photos** (hand-labelled with `annotate.py`).

---

## 10. Results: the numbers to remember

### 10.1 F1 by condition (mean of 3 runs)

| Condition | RGB | HSV | HSV + enh. | HSV improved | YOLO COCO | YOLO fine-tuned |
|---|---|---|---|---|---|---|
| normal | 0.82 | **1.00** | **1.00** | 0.97 | 0.11 | **1.00** |
| low light | 0.00 | 0.32 | 0.68 | **1.00** | 0.01 | 0.56 |
| bright light | 0.00 | **0.86** | 0.84 | **0.86** | 0.14 | 0.82 |
| shadow | 0.37 | 0.96 | 0.95 | **0.97** | 0.09 | 0.94 |
| colour cast | 0.60 | 0.68 | **0.96** | 0.63 | 0.04 | 0.70 |
| noise | 0.83 | **1.00** | 0.88 | 0.96 | 0.00 | 0.97 |
| clutter | 0.30 | 0.36 | 0.34 | 0.67 | 0.11 | **1.00** |

**How to read it:** RGB collapses in low and bright light. Each improvement wins its own condition (adaptive → low light, enhancement → colour cast, clutter filter → clutter). The COCO model is near zero because it does not know our shapes (it calls a red circle a "frisbee"); fine-tuning makes it the best on clutter.

### 10.2 Other key numbers

| Topic | Number |
|---|---|
| Hue shift: equalizing RGB separately vs only V | ≈ 60° vs 0.1° |
| Adaptive thresholds, low light F1 | 0.32 → 1.00 |
| Enhancement, colour cast F1 | 0.68 → 0.96 |
| Clutter filter, clutter F1 | 0.36 → 0.67 |
| Fine-tuned YOLO, clutter F1 | 1.00 (COCO model 0.11) |
| CIELAB vs HSV naming in low light | 94 % vs 57 % correct |
| Kalman vs centroid ID switches | 13 vs 30 (same MOTA 0.87) |
| Line counter near the bar (Kalman vs centroid) | 21/28 vs 7/28 |
| Line counter in open space | classical 88–92 %, YOLO 76–84 % |
| Median filter before detection | F1 ≥ 0.99 for every noise level tested |
| Bilateral on 40 % salt-and-pepper | F1 0.00 |
| Speed, classical 6 colours | ≈ 5 ms, ≈ 200 FPS |
| Speed, YOLOv8n 640 + K-Means | ≈ 32 ms, ≈ 31 FPS (the network alone ≈ 28.5 ms) |
| YOLO 640 every 2nd frame / YOLO 320 | ≈ 46 / ≈ 67 FPS |
| ONNX Runtime | slower on our CPU (≈ 24 FPS, 41 ms vs 32 ms) |
| Real photo (fruits.jpg, 7 objects), mean IoU | YOLO 0.95, HSV 0.73 |
| Our NumPy code vs OpenCV | same output within ±1 on ≥ 99 % of pixels; OpenCV ≈ 4–500× faster |

### 10.3 Which method is better?

| Criterion | Better |
|---|---|
| Speed, no training, explainable | Classical |
| Low light | HSV + adaptive thresholds |
| Colour cast | HSV + enhancement |
| Cluttered background | Fine-tuned YOLO |
| Knowing *what* the object is | YOLO only |
| Keeping identities | Kalman tracker |

**Conclusion: a hybrid** — YOLO for *what*, colour named after white balance, Kalman tracker for identities, YOLO only every 2nd frame for speed.

---

## 11. The five most advanced parts, explained simply

**1. Kalman filter + Hungarian assignment.** Imagine you see a ball every frame. You *predict* where it will be next from its speed, then *correct* the guess with what you actually see. If the ball hides behind something, you keep predicting, so when it reappears you know it is the same ball. With many balls, the Hungarian algorithm pairs predictions and detections so that the total distance is smallest, never giving one detection to two tracks. Result: identity switches 30 → 13.

**2. Adaptive thresholds (Otsu + percentile).** A fixed rule "V must be above 60" fails in a dark room, where every object is below 60. So we ask the image itself: how bright are the bright pixels (90th percentile)? Take a quarter of that as the limit. For saturation, **Otsu's method** finds the threshold that best splits the S histogram into "grayish" and "coloured" (it maximises the between-class variance). Result: low-light F1 0.32 → 1.00.

**3. Clutter filter (solidity, Laplacian texture, noise estimate).** A real object is a solid, smooth blob; clutter is ragged and textured. **Solidity** = area ÷ convex-hull area (a star or scribble has low solidity). **Texture** = average absolute Laplacian (second derivative, large on fine detail) after blurring. Because noise also looks like texture, the limit grows with the image's estimated noise (Immerkær's method). Result: clutter F1 0.36 → 0.67.

**4. K-Means in CIELAB for YOLO colour.** YOLO says "car" but not which colour. We take the middle of the box, and K-Means splits its pixels into 3 colour groups; the biggest group is the car's colour. We cluster in CIELAB because there, distance matches how different colours look, so the lit and shaded side of the same car end up in one group. k-means++ and 3 attempts stop it from getting stuck in a bad grouping.

**5. Transfer learning (fine-tuning YOLO).** Training a detector from zero needs a huge dataset. Instead we start from a network that already learned edges, corners and textures on COCO, and teach only the final task (our four shapes) with 400 generated images. F1 on clutter went 0.11 → 1.00. Honest caveat: trained and tested on the same *kind* of synthetic images, so this is optimistic.

---

## 12. From-scratch code and the tests that check it

| Our NumPy function | Compared with | Test result |
|---|---|---|
| `rgb_to_gray_scratch` | `cv2.cvtColor(BGR2GRAY)` | max difference 1 grey level |
| `bgr_to_hsv_scratch` | `cv2.cvtColor(BGR2HSV)` | max difference 1 (hue compared on the circle) |
| `histogram_equalization_scratch` | `cv2.equalizeHist` | identical on all test images, also flat and two-level images |
| `pseudo_colour_scratch` | `cv2.applyColorMap` with the same table | identical |
| `kmeans_numpy` | `cv2.kmeans` | same clusters and centres (< 1 apart) on 10 data sets |

- Edge cases tested: black, white, flat grey, pure colours, red on both sides of hue 0, constant gray image, fewer pixels than clusters, all pixels identical.
- **Why is OpenCV faster?** It is compiled C++ with SIMD instructions (one instruction on many pixels) and multiple threads. NumPy creates temporary arrays for every step.
- File: `tests/test_scratch_vs_opencv.py`. Run `pytest`.

---

## 13. Software quality

- **`config.py`:** every setting in one place (paths, HSV ranges, blur and kernel sizes, minimum area, YOLO confidence and input size, K-Means k, upload limits, camera index and timeout, team details). Change it once and the app, detectors and scripts all use it.
- **Logging instead of print:** every module has `log = logging.getLogger(__name__)`; scripts call `setup_logging()` once. Messages have time, level (INFO / WARNING / ERROR) and module name, and the level can be changed in one place.
- **Error handling:**
  - Invalid upload: empty file, not an image, image smaller than 32 px, or larger than 20 MB → a clear message, no crash.
  - Video that cannot be read, or larger than 200 MB → a clear message.
  - Webcam not found → message suggesting another input. Camera opened but sends no picture → we stop waiting after 5 s (`read_frame`) instead of hanging.
  - Empty detections → a note with suggestions (lower S/V minimum, adaptive thresholds, other model).
  - An error while processing a video frame → message with the frame number; the frames already processed are kept.
  - A broken label file → skipped with a warning instead of stopping the evaluation.
  - Any other error on a page → a short message in the page, full details in the terminal log.
- **Type hints and docstrings** on every function.
- **Tests:** 104 pytest tests (detection, colour naming, tracking, metrics, counter, timings, error handling, NumPy vs OpenCV). **GitHub Actions** runs flake8 and pytest on every push.

---

## 14. Part 4: the GUI and the live demo script

Run: `streamlit run app.py`. Streamlit re-runs the script from the top on every widget change; the YOLO model is kept in memory with `@st.cache_resource`, and YOLO results for the same image and settings with `@st.cache_data`.

| Page | What it shows |
|---|---|
| Home | Project summary, pipeline diagram, list of algorithms, a live timing of the classical detector on the current image |
| Colour Spaces | Channels of RGB, HSV, LAB, YCrCb, Gray; histograms; scratch vs OpenCV |
| Enhancement | Gamma, contrast stretching, CLAHE, white balance, noise filters, pseudo-colour, with a before/after slider |
| Colour Detection | Tabs: Result (detections / compare / mask), Pick a colour (click to get HSV range), Masks and morphology, Video and webcam (tracking, line counter, MP4 and CSV export) |
| YOLO Detection | Model choice (COCO or fine-tuned), confidence, input size, k, HSV/LAB naming, ONNX, colour and class filters, ByteTrack or Kalman, every N frames |
| Comparison | Both methods on the current image, lighting test, and all Part 3 results in tabs |
| About | Team, algorithms, technologies |

### Demo script (about 5 minutes)
1. **Home** (20 s): "Two pipelines, one comparison."
2. **Colour Spaces → HSV** (40 s): show the hue channel; say why HSV.
3. **Colour Detection, Fruits photo** (60 s): detections, then **Mask** view, then **Masks and morphology** tab (opening removes specks, closing fills holes). Point at **Time per stage**.
4. **Sidebar → Simulated lighting = low light** (30 s): detection drops; tick **Adaptive S and V thresholds**: objects return.
5. **Video and webcam tab → Video source, counting line on → Process** (60 s): tracking trails, count, objects-per-frame chart, download MP4/CSV.
6. **YOLO Detection, bus photo** (40 s): "Blue Bus", palette column; filter "only red".
7. **Comparison → Accuracy tab** (60 s): F1 table, best per condition highlighted; one sentence per method.

**Backup plan:** if the webcam or a model fails, use the synthetic test video and the sample images (they need no camera and no internet). Keep screenshots from `docs/screenshots/` ready.

---

## 15. Code map: where everything is

| Concept | File | Function / class |
|---|---|---|
| All settings | `config.py` | `COLOUR_RANGES`, `MIN_AREA`, `YOLO_CONF`, ... |
| Colour spaces | `colour_processing.py` | `convert_colour_spaces`, `hue_channel_visual` |
| Histograms, equalization | `colour_processing.py` | `compute_histograms`, `equalize_hsv_v`, `histogram_equalization_scratch` |
| Gamma, stretching, CLAHE, white balance | `colour_processing.py` | `gamma_correction`, `contrast_stretching`, `clahe_on_lab`, `gray_world_white_balance` |
| Filters, noise, PSNR | `colour_processing.py` | `gaussian_filter`, `median_filter`, `bilateral_filter`, `add_salt_pepper_noise`, `psnr` |
| Pseudo-colour | `colour_processing.py` | `pseudo_colour`, `pseudo_colour_scratch` |
| HSV thresholding | `classical_detection.py` | `preprocess`, `colour_mask`, `threshold_hsv` |
| Morphology | `classical_detection.py` | `morph`, `clean_mask` |
| Contours, centroid, shape | `classical_detection.py` | `find_objects`, `classify_shape` |
| Adaptive thresholds, clutter filter | `classical_detection.py` | `adaptive_sv`, `filter_clutter`, `noise_sigma` |
| Full classical detector | `classical_detection.py` | `detect_colours` |
| Centroid tracker | `classical_detection.py` | `CentroidTracker` |
| Kalman tracker | `tracking.py` | `KalmanTrack`, `KalmanTracker`, `assign` |
| YOLO + colour | `yolo_detection.py` | `YOLODetector`, `dominant_colour`, `kmeans_numpy` |
| Frame skipping, ONNX | `yolo_detection.py` | `FrameSkipper`, `export_onnx` |
| Colour names | `utils.py` | `hsv_to_colour_name`, `lab_colour_name` |
| Line counter | `counting.py` | `LineCounter` |
| Test scenes, metrics, experiments | `evaluation.py` | `make_scene`, `iou`, `run_accuracy_repeated`, `run_tracking`, ... |
| GUI | `app.py`, `app_pages/*.py`, `app_common.py` | `render(inp)` per page |

---

## 16. Formula sheet

| Name | Formula |
|---|---|
| Grayscale | Y = 0.299 R + 0.587 G + 0.114 B |
| HSV value, saturation | V = max(R,G,B); S = (V − min) / V (0 if V = 0) |
| HSV hue (OpenCV) | angle of the colour on the wheel (0–360°) ÷ 2 → 0–179 |
| Equalization | new(k) = round((cdf(k) − cdf_min) / (N − cdf_min) × 255) |
| Gamma | out = 255 · (in/255)^(1/γ) |
| Gray-World | channel × (mean of all channels / mean of this channel) |
| PSNR | 10 · log10(255² / MSE) dB |
| Centroid | cx = M10 / M00, cy = M01 / M00 (M00 = area) |
| Circularity | 4πA / P² (1 for a perfect circle) |
| Solidity | contour area / convex-hull area |
| IoU | area of overlap / area of union |
| Precision, recall | TP / (TP + FP), TP / (TP + FN) |
| F1 | 2PR / (P + R) |
| MOTA | 1 − (misses + false positives + ID switches) / ground-truth objects |
| FPS | 1000 / milliseconds per frame |
| Kalman | predict x' = F x, P' = F P Fᵀ + Q; gain K = P' Hᵀ (H P' Hᵀ + R)⁻¹; correct x = x' + K (z − H x') |
| Side of a line | sign of (B − A) × (P − A) = (Bx − Ax)(Py − Ay) − (By − Ay)(Px − Ax) |
| k-means++ | next centre chosen with probability ∝ D(x)², the squared distance to the nearest chosen centre |

---

## 17. Viva questions and answers

### A. Basics and colour models
1. **What is a digital colour image?** A 3-D array height × width × 3 of 8-bit values 0–255. In OpenCV the channel order is B, G, R.
2. **Why does OpenCV use BGR?** Historical: early camera drivers and Windows bitmaps stored pixels as BGR, and OpenCV kept it.
3. **Why HSV instead of RGB?** HSV separates colour (H, S) from brightness (V). Light changes mostly V, so hue stays the same. Our results: in bright light RGB F1 0.00, HSV 0.86.
4. **Why does red need two ranges?** Hue is a circle and red is at 0°/360°. In OpenCV (0–179) red pixels are near 0 and near 179, so we combine two masks (0–9 and 170–179).
5. **Why is OpenCV hue 0–179?** Degrees ÷ 2, so the value fits in one byte (uint8, max 255).
6. **What is saturation, and why do we need a minimum?** Purity of the colour; 0 is gray. For grayish pixels hue is meaningless, so `S_min` rejects them.
7. **What colour is a pixel with S = 0?** Gray, white or black depending on V. Its hue is undefined.
8. **What is CIELAB and why perceptually uniform matters?** L lightness, a green–red, b blue–yellow. Equal distances look like equal colour differences, so distance can be used to compare colours.
9. **Where did you use LAB?** CLAHE on L only (colours unchanged), K-Means clustering of YOLO boxes, and colour naming by nearest prototype.
10. **What is YCrCb used for?** Video and JPEG compression (colour stored at lower resolution) and skin detection.
11. **Why the grayscale weights 0.299, 0.587, 0.114?** The eye is most sensitive to green and least to blue.

### B. Histograms and enhancement
12. **What is a histogram?** The count of pixels for each intensity value.
13. **How does histogram equalization work?** It maps each value through the normalised cumulative histogram, which spreads values over 0–255 and increases contrast.
14. **Why not equalize R, G, B separately?** Each channel gets its own curve, so ratios and hue change (≈ 60° shift in our test vs 0.1° for V only).
15. **Equalization vs CLAHE?** Global uses one curve; CLAHE equalizes tiles separately and clips the histogram so noise is not amplified.
16. **What is gamma correction?** A power-law LUT; with our formula γ > 1 brightens shadows more than highlights.
17. **Contrast stretching vs equalization?** Stretching is linear (keeps the histogram's shape); equalization is non-linear (flattens it).
18. **What is the Gray-World assumption?** The average colour of a scene is gray, so the channel means should be equal; scaling them removes colour casts.
19. **Why did enhancement hurt the noise condition?** CLAHE increases local contrast, and noise is local contrast, so noise is amplified (F1 1.00 → 0.88).
20. **What is a LUT and why is it fast?** A 256-entry table of precomputed outputs; each pixel becomes one table look-up.

### C. Filtering and noise
21. **Best filter for salt-and-pepper noise?** Median: an extreme value is almost never the median of its neighbourhood. Our test: F1 ≥ 0.99 up to 60 % noise.
22. **Why did the bilateral filter fail on strong noise?** It averages only similar-coloured neighbours; a noise pixel has no similar neighbours, so it stays (F1 0.00 at 40 % salt-and-pepper).
23. **Gaussian vs median filter?** Gaussian is a weighted average (linear, fast, blurs edges); median is non-linear (keeps edges, removes impulses).
24. **Why must kernels be odd-sized?** So there is a centre pixel.
25. **Why blur before thresholding?** To remove single noisy pixels that would become false blobs. Removing the blur lowered F1 in noise from 1.00 to 0.70 (ablation).
26. **What is PSNR?** 10·log10(255²/MSE) in dB; higher = closer to the clean image.

### D. Classical detection
27. **Walk us through your pipeline.** Blur → HSV → (adaptive S/V) → inRange per colour → opening + closing → contours → area ≥ 500 → (clutter filter) → box, centroid, shape → label and count → tracker.
28. **What does `cv2.inRange` return?** A binary mask: 255 where H, S and V are all inside the range, 0 elsewhere.
29. **Explain erosion, dilation, opening, closing.** Erosion shrinks white regions, dilation grows them. Opening = erosion then dilation (removes specks, keeps size). Closing = dilation then erosion (fills holes, keeps size).
30. **Why opening first, then closing?** First remove noise, then fill holes; doing it the other way would first grow the noise.
31. **What is a structuring element?** The small shape (we use a 5×5 ellipse) that morphology slides over the mask.
32. **How do you find the centre?** Image moments: cx = M10/M00, cy = M01/M00 (centre of mass); better than the box centre for irregular shapes.
33. **How does shape detection work?** `approxPolyDP` simplifies the contour with ε = 4 % of the perimeter: 3 corners triangle, 4 corners square or rectangle (by the rotated box ratio), high circularity circle.
34. **Why `minAreaRect` for squares?** A tilted square's upright box is larger than the square itself; the rotated box gives the true side ratio.
35. **Why a minimum area?** Small blobs are noise. With 50 px instead of 500, clutter F1 fell to 0.05.
36. **How do you choose HSV ranges?** Defaults in `config.py`; in the GUI, the "Pick a colour" tab: click on the object and it builds a range around its H, S, V.
37. **What happens if two touching objects have the same colour?** They merge into one blob — a known limitation of thresholding (watershed could separate them).

### E. Improvements
38. **How do adaptive thresholds work?** `V_min` = 25 % of the 90th percentile of V; `S_min` = 60 % of Otsu's threshold on S, both clipped to safe limits.
39. **What is Otsu's method?** It picks the threshold that best separates a histogram into two groups by maximising the between-class variance.
40. **Why did adaptive thresholds slightly hurt colour cast?** A lower `S_min` lets more colour-shifted pixels through (0.68 → 0.63).
41. **How does the clutter filter work?** Rejects blobs with solidity < 0.75 or texture (mean |Laplacian| after blur) above a noise-dependent limit.
42. **What does the Laplacian measure?** The second derivative: large where intensity changes fast (fine detail, edges, texture).
43. **How did you estimate noise?** Immerkær's method: a Laplacian-like kernel whose response on flat regions is pure noise; its average gives σ.
44. **Why not use all improvements together?** The ablation shows they interact: enhancement adds texture, so the clutter filter then rejects real objects. Choose per condition.
45. **What is an ablation study?** Remove or add one step at a time and measure the change, to see which step causes which effect.

### F. YOLO and colour
46. **What is YOLO?** A single-stage CNN detector: one pass predicts all boxes, classes and confidences.
47. **Single-stage vs two-stage detectors?** Two-stage (Faster R-CNN) first proposes regions then classifies them — more accurate, slower. Single-stage is faster.
48. **Why YOLOv8n?** Smallest version (3.2 M parameters, 6 MB) that runs in real time on a CPU (≈ 31 FPS at 640 px).
49. **What is COCO?** A large dataset with 80 everyday classes, used to pre-train the model.
50. **What does the confidence threshold do?** Drops boxes the network is unsure about (we use 0.35).
51. **What is NMS?** Removes overlapping duplicate boxes, keeping the most confident.
52. **Why did COCO YOLO score only 0.11 on our scenes?** It does not know circles or triangles; it called a red circle a "frisbee" and missed most shapes.
53. **How did you fine-tune?** Transfer learning: COCO weights, 25 epochs, 400 synthetic images labelled with 4 shapes, YOLO-format labels.
54. **Is the fine-tuned score (1.00) trustworthy?** Only for scenes like our synthetic ones; it was trained on the same kind of images (different seeds). On real objects it would need real training photos.
55. **How do you find the colour of a YOLO object?** Central 60 % of the box → 40×40 → CIELAB → K-Means k = 3 → largest (preferably chromatic) cluster → name.
56. **Why the central 60 %?** Box corners usually contain background.
57. **Why k = 3?** Typically object colour, shading/highlight and background; k is a slider in the GUI.
58. **What is k-means++ and why did you add it?** A way to choose spread-out starting centres. Our test found plain random starts sometimes merged two colours; k-means++ + 3 attempts fixed it.
59. **HSV rules vs CIELAB naming?** CIELAB is better in low light (94 % vs 57 %); HSV rules are better elsewhere because paler colours land nearer the wrong LAB prototype.
60. **Did ONNX make it faster?** No (≈ 41 vs 32 ms on our CPU); PyTorch is already optimised for CPUs, and our export uses a fixed 640×640 input. Frame skipping was the real speed-up.
61. **Where is YOLO's time spent?** The network: about 28.5 ms of ≈ 31 ms per image. Our K-Means colour step adds only about 1 ms.

### G. Tracking and counting
62. **How does the centroid tracker work?** Match each detection to the nearest track of the same colour within 80 px; new IDs for the rest; delete after 10 missing frames.
63. **When does it fail?** When objects cross or are hidden; IDs swap or restart.
64. **What is a Kalman filter?** A predict–correct estimator of the state (x, y, vx, vy); prediction from motion, correction from measurement, weighted by uncertainty.
65. **What is the Kalman gain?** The weight given to the measurement versus the prediction; large when the prediction is uncertain.
66. **What is the Hungarian algorithm?** Finds the one-to-one assignment with the smallest total cost.
67. **What is MOTA?** 1 − (misses + false positives + ID switches) / ground-truth objects.
68. **Why is MOTA equal (0.87) for Kalman and centroid?** Both use the same detections; misses and false positives dominate MOTA. ID switches (30 → 13) show the difference.
69. **What is ByteTrack?** Ultralytics' tracker; it also matches low-confidence boxes in a second round.
70. **What does frame skipping do?** Runs the detector every N-th frame; the Kalman filter predicts in between. Every 2nd frame ≈ doubles FPS.
71. **How does the line counter decide a crossing?** The cross-product sign gives the side; a track ID changing side within the segment is counted once per direction.
72. **Why can't you count without tracking?** You need the same ID on both sides of the line. After an occlusion the centroid tracker gives a new ID, so it counted 7 of 28 vs 21 for Kalman.

### H. Evaluation
73. **Why synthetic test scenes?** We know the exact ground truth, so we can measure accuracy precisely and repeat with fixed seeds.
74. **What is IoU?** Overlap area ÷ union area of two boxes. We need ≥ 0.5 and the correct colour for a true positive.
75. **Precision vs recall?** Precision: how many detections are right. Recall: how many real objects were found.
76. **Why F1?** One number that balances precision and recall (harmonic mean punishes a low value in either).
77. **Why 3 repeated runs?** To show run-to-run variation (std ≤ 0.05); smaller differences could be chance.
78. **Was the RGB baseline fair?** Yes: it gets the same knowledge as HSV (range centres) with ± 60 tolerance, and objects vary in colour so no method gets exact colours.
79. **What does the confusion matrix show?** True colour vs predicted colour. Most errors: orange ↔ yellow (narrowest hue band; bright light clips orange towards yellow).
80. **How did you test on real photos?** Hand-labelled boxes with `annotate.py` (fruits.jpg, 7 objects): YOLO mean IoU 0.95 vs HSV 0.73. One photo is too few; the tool is ready for 20–30 more.
81. **How did you measure speed?** Mean time of several runs on 640×480 frames with `time.perf_counter`; FPS = 1000 / ms; plus time per stage.

### I. Implementation and GUI
82. **What did you implement from scratch?** Gray, HSV, histogram equalization, pseudo-colour LUT, K-Means; all tested against OpenCV.
83. **Why is OpenCV faster than your NumPy code?** Compiled C++, SIMD instructions and multi-threading; NumPy makes temporary arrays.
84. **How does Streamlit work?** It re-runs the whole script on each interaction; caching keeps the model loaded.
85. **How did you make it work without a GPU?** Nano model, smaller input sizes (320–640), caching, frame skipping, threaded camera reading.
86. **What is the threaded capture for?** A background thread keeps reading the camera and keeps only the newest frame, so processing never waits for the camera.
87. **What happens with a bad upload or no camera?** A clear message, no crash; the camera wait stops after 5 s. All covered by tests.
88. **Why `config.py` and logging?** One place for settings; logging gives time, level and module and can be filtered, unlike print.
89. **How do you know your code is correct?** 104 automated tests plus GitHub Actions on every push, and comparison with OpenCV.
90. **What would you do with more time?** Label 50+ real photos, fine-tune YOLO on real objects (including hidden and dark ones), choose enhancement automatically per frame, learn colour boundaries from data, OpenVINO/INT8 for speed, DeepSORT for long occlusions.

---

## 18. Trap questions, limitations and honest answers

| Question | Honest answer |
|---|---|
| "Your fine-tuned YOLO scores 1.00. Isn't that suspicious?" | Yes, it is optimistic: trained and tested on the same kind of synthetic images (different seeds). It shows the method works, not real-world accuracy. |
| "Only one labelled real photo?" | Correct, 7 objects; numbers are indicative only. The labelling tool and evaluation are ready; 20–30 photos are the next step. |
| "Why is HSV improved worse than HSV in normal light (0.97 vs 1.00)?" | The clutter filter occasionally rejects a real object. That is the cost of fixing clutter; the ablation shows it. |
| "CIELAB is supposed to be better. Why is it worse?" | It is better in low light (94 % vs 57 %). Elsewhere our hand-chosen prototypes put pale orange near brown and purple near pink. It needs prototypes learned from data. |
| "Why didn't ONNX help?" | Measured: slower on our CPU. We report it honestly and kept the option because it may help on other hardware. |
| "Your HSV ranges are hand-tuned. Will they work with another camera?" | Possibly not exactly; cameras differ. That is why the GUI has click-to-pick and adaptive thresholds. |
| "Synthetic lighting is not real lighting." | True: real cameras also change exposure and white balance automatically. Our conditions are pixel operations; real-photo robustness tests partly cover this. |
| "Shape detection on fruit?" | Meaningless; it is designed for flat man-made shapes. Labels are optional in the GUI. |
| "Did you write YOLO?" | No. We used Ultralytics YOLOv8, fine-tuned it, and wrote the colour step, tracking integration, frame skipping and the evaluation ourselves. |

---

## 19. Glossary

- **Ablation:** removing one part to measure its effect.
- **Binary mask:** image with only 0 and 255 marking selected pixels.
- **CDF:** cumulative distribution function (running total of the histogram).
- **CLAHE:** contrast-limited adaptive histogram equalization.
- **CNN:** convolutional neural network.
- **Contour:** the outline of a white region in a mask.
- **Convex hull:** the smallest convex shape around a contour (like a rubber band).
- **Ground truth:** the true answer (box, colour) used to score detections.
- **Hungarian algorithm:** optimal one-to-one assignment.
- **Inertia:** total squared distance of points to their cluster centres (K-Means).
- **IoU:** intersection over union of two boxes.
- **Kalman filter:** predict–correct state estimator.
- **Moments:** weighted sums over a region's pixels; give area and centroid.
- **NMS:** non-maximum suppression of duplicate boxes.
- **ONNX:** a standard file format for neural networks.
- **Otsu's method:** automatic threshold maximising between-class variance.
- **SIMD:** single instruction, multiple data (CPU processes many values at once).
- **Structuring element:** the small shape used by morphology.
- **Transfer learning:** reusing a model trained on a big dataset for a new task.

---

## 20. Last-day checklist and team split

**The day before**
- [ ] Run `streamlit run app.py` on the laptop you will use; open every page once (first YOLO load takes a few seconds).
- [ ] Run `pytest` (all tests pass) and `python run_part1_demo.py`.
- [ ] Check the webcam works, and keep the synthetic video as a backup.
- [ ] Every member: explain sections 2, 6, 7, 8 and 10 without reading.
- [ ] Learn the numbers in section 10.2.
- [ ] Practise the demo script (section 14) with a timer.

**Suggested split for presenting** (everyone must still know all parts)

| Member | Leads on | Backs up |
|---|---|---|
| Naveed Ahmed | Part 1 (colour spaces, histograms, enhancement, filters, from-scratch code) | Evaluation |
| Muhammad Zeeshan | Part 2A (classical pipeline, adaptive thresholds, clutter filter, tracking, line counter) | GUI demo |
| Sanan Malik | Part 2B and Part 3 (YOLO, K-Means, fine-tuning, evaluation, results) | Part 1 |

Change the split to match who actually built each part.

**In the room**
- Start with the 60-second summary.
- Answer: what → why → our number.
- Point at a figure or the GUI when you can.
- If unsure: "We did not measure that; we would test it by ..."

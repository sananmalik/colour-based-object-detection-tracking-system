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
7. Part 2B: YOLO11 + K-Means colour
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

Appendix A. Ten tough viva questions (with follow-ups)

Appendix B. The five advanced parts in detail

---

## 1. How to use this guide

- **Every member must be able to explain every part.** Examiners often ask a question to the person who did *not* write that part.
- **Answer in three steps:** what it is (one sentence), why we used it (one sentence), our evidence (a number or a figure from our results). Example: "We detect in HSV because hue stays the same when brightness changes. In bright light RGB scored F1 0.00 and HSV 0.86."
- **If you do not know, say so** and say how you would find out. Never invent a number.
- **Numbers in this guide** come from our last full run of `python run_part3_demo.py`. Accuracy numbers are the same on every computer (the test scenes are generated with fixed seeds). Speed (ms, FPS) depends on the computer; ours was measured on an Intel Xeon CPU at 2.3 GHz.

---

## 2. The project in 60 seconds

> "Our system finds objects by their colour, names them, counts them and tracks them in video. We built it in two ways. The **classical** way uses only image processing: convert to HSV, threshold each colour, clean the mask with morphology, find contours, and track the centroids with a Kalman filter. The **deep learning** way uses YOLO11n to find objects and K-Means to find each object's main colour, giving labels like 'Blue Bus'. We then **compared both scientifically** on generated scenes with known answers under seven conditions: normal, low light, bright light, shadow, colour cast, noise and clutter. The classical method is about six times faster and needs no training, but clutter fools it. YOLO knows *what* an object is, and after fine-tuning it handles clutter, but it is slower and misses partly hidden objects. Everything runs on a laptop CPU and has a Streamlit GUI."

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
   Gaussian blur 5x5                                            YOLO11n (COCO or fine-tuned)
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
| 4 | Thresholding | `cv2.inRange(hsv, lower, upper)` per colour gives a binary mask | Segmentation by colour | `COLOUR_RANGES`: 8 colours, each with its own S and V minimums; red = 0–9 **or** 170–179 |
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

## 7. Part 2B: YOLO11 + K-Means colour

### 7.1 YOLO
- **YOLO = "You Only Look Once"**: a **single-stage** CNN detector. One forward pass predicts all boxes, classes and confidences, so it is fast. (Two-stage detectors such as Faster R-CNN first propose regions, then classify them.)
- **YOLO11n** = nano version: about **2.6 M parameters, 5.4 MB**, pre-trained on **COCO (80 classes)**: person, car, bus, bottle, ...
- Steps and our time per stage (640 px): pre-processing (resize/pad to 640, normalise to 0–1) ≈ 1 ms → **network ≈ 44 ms (about 85 % of the time)** → post-processing: **confidence threshold** (0.35) and **NMS** ≈ 1 ms.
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
- **Match:** cost = distance between **predicted** positions and detections; the **Hungarian algorithm** (`lap` library, Jonker–Volgenant) finds the best one-to-one assignment. Pairs farther than 80 px (plus 10 px for every missed frame) are not matched.
- **Correct:** blend the prediction and the measurement with the **Kalman gain** (more trust to whichever is less uncertain).
- **Occlusion:** while an object is hidden, the prediction keeps moving the track for up to 15 frames, so it keeps its ID when it reappears.
- Result: **identity switches 30 → 13** at the same speed.

### 8.3 ByteTrack (YOLO)
Built into Ultralytics. Its trick: a **second matching round with low-confidence boxes**, so a partly hidden object (which gets a low score) keeps its track. We pass it boxes down to confidence 0.1, but show a low-confidence box only if that object was already seen at the normal confidence. Result: the **highest MOTA (0.89)**, misses 351 → 266 compared with YOLO + Kalman, but more ID switches (35 against 28).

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
- **6 methods:** RGB threshold (baseline), HSV threshold, HSV + enhancement, HSV improved (adaptive + clutter filter), YOLO11n COCO + K-Means, YOLO11n fine-tuned.
- **Fairness:** the RGB baseline gets the same knowledge as HSV (the centre of each HSV range, converted to BGR, ± 60). The COCO model is scored on box and colour only (it cannot know "triangle"). The fine-tuned model was trained on different seeds (no test image seen).
- **Metric:** a detection is a **true positive** if **IoU ≥ 0.5 and the colour is correct**. Precision, recall, F1. Tracking: MOTA and ID switches. Speed: ms per frame and FPS. Plus an **ablation study**, a **confusion matrix**, a **noise/filter test**, a **line-counting test**, **time per stage**, and **real photos** (hand-labelled with `annotate.py`).

---

## 10. Results: the numbers to remember

### 10.1 F1 by condition (mean of 3 runs)

| Condition | RGB | HSV | HSV + enh. | HSV improved | YOLO COCO | YOLO fine-tuned |
|---|---|---|---|---|---|---|
| normal | 0.82 | **1.00** | **1.00** | 0.97 | 0.56 | **1.00** |
| low light | 0.00 | 0.32 | 0.68 | **1.00** | 0.04 | 0.57 |
| bright light | 0.00 | 0.86 | 0.84 | 0.86 | 0.49 | **0.88** |
| shadow | 0.37 | 0.96 | 0.95 | **0.97** | 0.49 | 0.94 |
| colour cast | 0.60 | 0.68 | **0.96** | 0.63 | 0.26 | 0.71 |
| noise | 0.83 | **1.00** | 0.88 | 0.96 | 0.03 | 0.97 |
| clutter | 0.30 | 0.36 | 0.34 | 0.67 | 0.01 | **1.00** |

**How to read it:** RGB collapses in low and bright light. In bright light HSV (0.86) and fine-tuned YOLO (0.88) are equally good, because the difference is within the run-to-run variation. Each improvement wins its own condition (adaptive → low light, enhancement → colour cast, clutter filter → clutter). The COCO model finds only about 40 % of the shapes in normal scenes (high precision, low recall) and almost nothing in noise or clutter, because circles and triangles are not COCO classes; fine-tuning makes it the best on clutter.

### 10.2 Other key numbers

| Topic | Number |
|---|---|
| Hue shift: equalizing RGB separately vs only V | ≈ 60° vs 0.1° |
| Adaptive thresholds, low light F1 | 0.32 → 1.00 |
| Enhancement, colour cast F1 | 0.68 → 0.96 |
| Clutter filter, clutter F1 | 0.36 → 0.67 |
| Fine-tuned YOLO, clutter F1 | 1.00 (COCO model 0.01) |
| YOLOv8n → YOLO11n | 3.16 M → 2.62 M parameters, same speed; COCO mean F1 0.07 → 0.26; tracking MOTA 0.68 → 0.87; fine-tuned F1 the same (0.87) |
| CIELAB vs HSV naming | low light 94 % vs 57 %; bright light 59 % vs 86 % |
| Kalman vs centroid ID switches | 13 vs 30 (same MOTA 0.87) |
| Fine-tuned YOLO11n + Kalman, MOTA | 0.87 (0.88 every 2nd frame) |
| Fine-tuned YOLO11n + ByteTrack | highest MOTA (0.89), but 35 ID switches |
| Line counter near the bar (Kalman vs centroid vs ByteTrack) | 21/28 vs 7/28 vs 1/28 |
| Line counter in open space | 88–92 % for all trackers |
| Median filter before detection | F1 ≥ 0.99 for every noise level tested |
| Bilateral on 40 % salt-and-pepper | F1 0.00 |
| Speed, classical 6 colours | ≈ 6.6 ms, ≈ 150 FPS (on our 2.3 GHz test CPU) |
| Speed, YOLO11n 640 + K-Means | ≈ 40 ms, ≈ 25 FPS (classical is about 6× faster) |
| YOLO 640 every 2nd frame / YOLO 320 | ≈ 40 / ≈ 66 FPS |
| ONNX Runtime | slower on our CPU (≈ 21 FPS, 47.5 ms vs 40 ms) |
| Real photo (fruits.jpg, 7 objects), F1 and mean IoU | HSV F1 0.62, IoU 0.73; YOLO F1 0.55, IoU 0.89 |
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

Short version below; the full explanation with code and worked examples is in Appendix B (also `docs/advanced_parts.md`).

**1. Kalman filter + Hungarian assignment.** Imagine you see a ball every frame. You *predict* where it will be next from its speed, then *correct* the guess with what you actually see. If the ball hides behind something, you keep predicting, so when it reappears you know it is the same ball. With many balls, the Hungarian algorithm pairs predictions and detections so that the total distance is smallest, never giving one detection to two tracks. Result: identity switches 30 → 13.

**2. Adaptive thresholds (Otsu + percentile).** Fixed limits (V must be above 50–100, depending on the colour) fail in a dark room, where most objects are below them. So we ask the image itself: how bright are the bright pixels (90th percentile)? Take a quarter of that as the limit. For saturation, **Otsu's method** finds the threshold that best splits the S histogram into "grayish" and "coloured" (it maximises the between-class variance). Result: low-light F1 0.32 → 1.00.

**3. Clutter filter (solidity, Laplacian texture, noise estimate).** A real object is a solid, smooth blob; clutter is ragged and textured. **Solidity** = area ÷ convex-hull area (a star or scribble has low solidity). **Texture** = average absolute Laplacian (second derivative, large on fine detail) after blurring. Because noise also looks like texture, the limit grows with the image's estimated noise (Immerkær's method). Result: clutter F1 0.36 → 0.67.

**4. K-Means in CIELAB for YOLO colour.** YOLO says "car" but not which colour. We take the middle of the box, and K-Means splits its pixels into 3 colour groups; the biggest group is the car's colour. We cluster in CIELAB because there, distance matches how different colours look, so the lit and shaded side of the same car end up in one group. k-means++ and 3 attempts stop it from getting stuck in a bad grouping.

**5. Transfer learning (fine-tuning YOLO).** Training a detector from zero needs a huge dataset. Instead we start from a network that already learned edges, corners and textures on COCO, and teach only the final task (our four shapes) with 400 generated images. F1 on clutter went 0.01 → 1.00. Honest caveat: trained and tested on the same *kind* of synthetic images, so this is optimistic.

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
  - A damaged or wrong settings file → a clear message; the old settings stay.
  - A broken label file → skipped with a warning instead of stopping the evaluation.
  - Any other error on a page → a short message in the page, full details in the terminal log.
- **Type hints and docstrings** on every function.
- **Tests:** 121 pytest tests (detection, colour naming, tracking, metrics, counter, timings, error handling, NumPy vs OpenCV). **GitHub Actions** runs flake8 and pytest on every push.

---

## 14. Part 4: the GUI and the live demo script

Run: `streamlit run app.py`. Streamlit re-runs the script from the top on every widget change; the YOLO model is kept in memory with `@st.cache_resource`, and YOLO results for the same image and settings with `@st.cache_data`.

| Page | What it shows |
|---|---|
| Home | Project summary, pipeline diagram, list of algorithms, a live timing of the classical detector on the current image |
| Colour Spaces | Channels of RGB, HSV, LAB, YCrCb, Gray; histograms; scratch vs OpenCV |
| Enhancement | Gamma, contrast stretching, CLAHE, white balance, noise filters, pseudo-colour, with a before/after slider |
| Colour Detection | 8 preset colours or a custom range, S and V minimums per colour or set by hand; tabs: Result (detections / compare / mask), Pick a colour (click to get HSV range), Masks and morphology, Video and webcam (tracking, line counter, MP4 and CSV export) |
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

**Live webcam (optional):** keep *Sample images* as the input source, open the *Video and webcam* tab on the Colour Detection or YOLO Detection page and switch on *Start live webcam*. The *Webcam* input source in the sidebar only takes one photo.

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
36. **How do you choose HSV ranges?** Defaults in `config.py`: 8 colours that together cover the whole hue circle without gaps, each with its own S and V minimums; in the GUI, the "Pick a colour" tab: click on the object and it builds a range around its H, S, V.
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
48. **Why YOLO11n?** Smallest version (2.6 M parameters, 5.4 MB) that runs in real time on a CPU (≈ 25 FPS at 640 px on our test CPU). It replaced YOLOv8n: 17 % fewer parameters, the same speed and a better pre-trained model.
49. **What is COCO?** A large dataset with 80 everyday classes, used to pre-train the model.
50. **What does the confidence threshold do?** Drops boxes the network is unsure about (we use 0.35).
51. **What is NMS?** Removes overlapping duplicate boxes, keeping the most confident.
52. **Why did COCO YOLO score only 0.56 on normal scenes and 0.01 on clutter?** It does not know circles or triangles; it finds some shapes as similar COCO objects (a frisbee, a kite or a sports ball), with high precision but low recall, and finds almost nothing in noise or clutter.
53. **How did you fine-tune?** Transfer learning: COCO weights, 25 epochs, 400 synthetic images labelled with 4 shapes, YOLO-format labels.
54. **Is the fine-tuned score (1.00) trustworthy?** Only for scenes like our synthetic ones; it was trained on the same kind of images (different seeds). On real objects it would need real training photos.
55. **How do you find the colour of a YOLO object?** Central 60 % of the box → 40×40 → CIELAB → K-Means k = 3 → largest (preferably chromatic) cluster → name.
56. **Why the central 60 %?** Box corners usually contain background.
57. **Why k = 3?** Typically object colour, shading/highlight and background; k is a slider in the GUI.
58. **What is k-means++ and why did you add it?** A way to choose spread-out starting centres. Our test found plain random starts sometimes merged two colours; k-means++ + 3 attempts fixed it.
59. **HSV rules vs CIELAB naming?** CIELAB is better in low light (94 % vs 57 %) and slightly better under a colour cast (81 % vs 75 %); HSV rules are better elsewhere because paler colours land nearer the wrong LAB prototype.
60. **Did ONNX make it faster?** No (≈ 47.5 vs 40 ms on our CPU); PyTorch is already optimised for CPUs, and our export uses a fixed 640×640 input. Frame skipping was the real speed-up.
61. **Where is YOLO's time spent?** The network: about 44 ms of ≈ 51 ms per image in the stage test (about 85 %). Our K-Means colour step adds about 1 ms per box.

### G. Tracking and counting
62. **How does the centroid tracker work?** Match each detection to the nearest track of the same colour within 80 px; new IDs for the rest; delete after 10 missing frames.
63. **When does it fail?** When objects cross or are hidden; IDs swap or restart.
64. **What is a Kalman filter?** A predict–correct estimator of the state (x, y, vx, vy); prediction from motion, correction from measurement, weighted by uncertainty.
65. **What is the Kalman gain?** The weight given to the measurement versus the prediction; large when the prediction is uncertain.
66. **What is the Hungarian algorithm?** Finds the one-to-one assignment with the smallest total cost.
67. **What is MOTA?** 1 − (misses + false positives + ID switches) / ground-truth objects.
68. **Why is MOTA equal (0.87) for Kalman and centroid?** Both use the same detections; misses and false positives dominate MOTA. ID switches (30 → 13) show the difference.
69. **What is ByteTrack?** Ultralytics' tracker; it also matches low-confidence boxes in a second round. With our fine-tuned YOLO it gives the highest MOTA (0.89), but Kalman gives fewer ID switches.
70. **What does frame skipping do?** Runs the detector every N-th frame; the Kalman filter predicts in between. Every 2nd frame ≈ doubles FPS.
71. **How does the line counter decide a crossing?** The cross-product sign gives the side; a track ID changing side within the segment is counted once per direction.
72. **Why can't you count without tracking?** You need the same ID on both sides of the line. After an occlusion the centroid tracker gives a new ID, so it counted 7 of 28 vs 21 for Kalman. ByteTrack counted only 1: a high MOTA does not mean stable IDs.

### H. Evaluation
73. **Why synthetic test scenes?** We know the exact ground truth, so we can measure accuracy precisely and repeat with fixed seeds.
74. **What is IoU?** Overlap area ÷ union area of two boxes. We need ≥ 0.5 and the correct colour for a true positive.
75. **Precision vs recall?** Precision: how many detections are right. Recall: how many real objects were found.
76. **Why F1?** One number that balances precision and recall (harmonic mean punishes a low value in either).
77. **Why 3 repeated runs?** To show run-to-run variation (std ≤ 0.05); smaller differences could be chance.
78. **Was the RGB baseline fair?** Yes: it gets the same knowledge as HSV (range centres) with ± 60 tolerance, and objects vary in colour so no method gets exact colours.
79. **What does the confusion matrix show?** True colour vs predicted colour. Most errors: orange ↔ yellow (narrowest hue band; bright light clips orange towards yellow).
80. **How did you test on real photos?** Hand-labelled boxes with `annotate.py` (fruits.jpg, 7 objects): YOLO mean IoU 0.89 vs HSV 0.73. One photo is too few; the tool is ready for 20–30 more.
81. **How did you measure speed?** Mean time of several runs on 640×480 frames with `time.perf_counter`; FPS = 1000 / ms; plus time per stage.

### I. Implementation and GUI
82. **What did you implement from scratch?** Gray, HSV, histogram equalization, pseudo-colour LUT, K-Means; all tested against OpenCV.
83. **Why is OpenCV faster than your NumPy code?** Compiled C++, SIMD instructions and multi-threading; NumPy makes temporary arrays.
84. **How does Streamlit work?** It re-runs the whole script on each interaction; caching keeps the model loaded.
85. **How did you make it work without a GPU?** Nano model, smaller input sizes (320–640), caching, frame skipping, threaded camera reading.
86. **What is the threaded capture for?** A background thread keeps reading the camera and keeps only the newest frame, so processing never waits for the camera.
87. **What happens with a bad upload or no camera?** A clear message, no crash; the camera wait stops after 5 s. All covered by tests.
88. **Why `config.py` and logging?** One place for settings; logging gives time, level and module and can be filtered, unlike print.
89. **How do you know your code is correct?** 121 automated tests plus GitHub Actions on every push, and comparison with OpenCV.
90. **What would you do with more time?** Label 50+ real photos, fine-tune YOLO on real objects (including hidden and dark ones), choose enhancement automatically per frame, learn colour boundaries from data, OpenVINO/INT8 for speed, DeepSORT for long occlusions.

---

## 18. Trap questions, limitations and honest answers

| Question | Honest answer |
|---|---|
| "Your fine-tuned YOLO scores 1.00. Isn't that suspicious?" | Yes, it is optimistic: trained and tested on the same kind of synthetic images (different seeds). It shows the method works, not real-world accuracy. |
| "Only one labelled real photo?" | Correct, 7 objects; numbers are indicative only. The labelling tool and evaluation are ready; 20–30 photos are the next step. |
| "Why is HSV improved worse than HSV in normal light (0.97 vs 1.00)?" | The clutter filter occasionally rejects a real object. That is the cost of fixing clutter; the ablation shows it. |
| "CIELAB is supposed to be better. Why is it worse?" | It is better in low light (94 % vs 57 %) and slightly better under a colour cast. Elsewhere our hand-chosen prototypes put pale orange near brown and purple near pink. It needs prototypes learned from data. |
| "Why didn't ONNX help?" | Measured: slower on our CPU. We report it honestly and kept the option because it may help on other hardware. |
| "Your HSV ranges are hand-tuned. Will they work with another camera?" | Possibly not exactly; cameras differ. That is why the GUI has click-to-pick and adaptive thresholds. |
| "Synthetic lighting is not real lighting." | True: real cameras also change exposure and white balance automatically. Our conditions are pixel operations; real-photo robustness tests partly cover this. |
| "Shape detection on fruit?" | Meaningless; it is designed for flat man-made shapes. Labels are optional in the GUI. |
| "Did you write YOLO?" | No. We used Ultralytics YOLO11, fine-tuned it, and wrote the colour step, tracking integration, frame skipping and the evaluation ourselves. |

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

<div style="page-break-before: always"></div>

## Appendix A. Ten tough viva questions

These questions go beyond "what is HSV?". An examiner who has read our results tables could ask them. Each one has four parts:
- **Why it is hard:** the trap in the question.
- **Answer:** a model answer, using our own numbers.
- **Follow-up:** the question that may come next.

The basic questions are in section 17 of this guide (90 questions) and [`viva_questions.md`](viva_questions.md). The five advanced parts are explained in [`advanced_parts.md`](advanced_parts.md).

---

#### 1. "Your fine-tuned YOLO scores F1 = 1.00. Isn't that just testing on your training data?"

**Why it is hard:** a perfect score usually means a mistake, and you must not sound defensive.

**Answer:** The training and test images are different images: training uses seeds 20000 and up, testing uses seeds 100, 1100 and 2100. So it is not the *same* data. But it is the *same distribution*: the same generator, shapes, sizes and backgrounds. So F1 = 1.00 shows that the network learned this task. It does **not** show real-world accuracy. We say this in the README and the report. The honest real-world test is the hand-labelled photos, and we have labelled only one so far, so we call those numbers indicative.

The fine-tuned model is also not perfect everywhere: low light 0.57 and colour cast 0.71, and in tracking it misses more partly hidden objects than colour thresholding (351 against 136 misses with the Kalman tracker, 266 with ByteTrack).

**Follow-up:** *"How would you test it properly?"* Label 30 or more real photos taken in different places and lighting, and never use them for training or tuning. Report precision, recall and IoU on them, with a confusion matrix. `annotate.py` and Table 7 already do this; we only need more photos.

---

#### 2. "The Kalman and centroid trackers both have MOTA 0.87. So is the Kalman tracker better at all?"

**Why it is hard:** it looks as if our improvement did nothing.

**Answer:** MOTA = 1 − (misses + false positives + ID switches) / ground-truth objects.
- Centroid: 1 − (136 + 251 + 30) / 3150 = 0.868
- Kalman: 1 − (136 + 251 + 13) / 3150 = 0.873

Misses and false positives come from the **detector**, and both trackers get exactly the same detections. The only thing a tracker changes is the ID switches, and those fell from **30 to 13 (−57 %)**. In 3150 objects that moves MOTA by only 0.005. So MOTA is the wrong metric to compare *trackers* that share a detector; the ID-switch count (or IDF1) is the right one.

It matters in practice: the line counter needs stable IDs, and near the occluder it counted 21 of 28 crossings with Kalman against 7 with the centroid tracker.

**Follow-up:** *"Why does the gate grow by 10 px for every missed frame?"* While an object is hidden, the uncertainty about its position grows, because any error in its velocity adds up every frame. A wider gate lets it be matched again when it reappears a little away from the prediction.

---

#### 3. "YOLO + Kalman on every 2nd frame has a higher MOTA (0.88) than on every frame (0.87). How can doing less work give a better result?"

**Why it is hard:** it sounds like a bug.

**Answer:** It comes from what the tracker *outputs*.
- **Every frame:** `update()` returns only the real detections. If YOLO misses an object in a frame (it often does for partly hidden objects), that frame has no box for it, which counts as a miss.
- **Every 2nd frame:** on the skipped frames, `predict_only()` outputs a predicted box for every track that was seen recently (missing ≤ 2 frames), *including* objects YOLO just missed. Those predicted boxes fill gaps.

The numbers match this: misses fell from 351 to 258, false positives rose from 41 to 102 (predictions for objects that had really left), and ID switches stayed about the same (28 → 29). The fine-tuned YOLO misses many half-hidden objects, so filling gaps helps a little more than the extra false positives hurt. The gain is small (0.01). With the older YOLOv8n, which missed far more (967), the gain was bigger (0.68 → 0.70).

With the classical detector, which rarely misses, skipping frames *lowers* MOTA (0.87 → 0.85). So the effect depends on the detector.

**Follow-up:** *"So should you show predicted boxes on every frame?"* Yes, it would probably help this detector: draw coasting tracks for 1–2 frames even when detection runs. That is a cheap change worth testing. ByteTrack solves the same problem in another way: it uses the low-confidence boxes of half-hidden objects, which cuts the misses to 266 and gives the highest MOTA (0.89), but with 35 ID switches.

---

#### 4. "In low light, fine-tuned YOLO has precision = recall = 0.57. Explain exactly why they are equal."

**Why it is hard:** you must reason from the definitions, not memorise.

**Answer:** A detection is a true positive only if its box overlaps a real object with IoU ≥ 0.5 **and** its colour is correct.
- The fine-tuned network finds every object in dark images, because shape survives darkness, and it makes no extra boxes. So the number of predictions = the number of real objects.
- When the colour is wrong, the detection is a false positive *and* the real object is a false negative.

Precision = TP / predictions and recall = TP / real objects. With equal denominators, precision = recall.

The 0.57 matches Table 5: HSV naming is correct for only **57 %** of objects in low light. So the problem is the **K-Means colour naming**, not the detector. With CIELAB naming, low-light naming rises to 94 %.

**Follow-up:** *"Why is hue unreliable in the dark?"* See question 8.

---

#### 5. "Enhancement, adaptive thresholds and the clutter filter each help. But using all three gets worse (shadow 0.96 → 0.83, clutter 0.70 → 0.57). Why don't improvements add up?"

**Why it is hard:** it asks you to admit a weakness and explain it with DIP reasoning.

**Answer:** They change the same image statistics and interact:
- **CLAHE raises local contrast everywhere, including in texture and noise.** The clutter filter's texture measure then rises too, so it rejects real objects (clutter 0.70 → 0.57).
- **CLAHE also brightens shadows unevenly.** Adaptive V_min is computed from the whole image's 90th percentile. Our likely explanation is that after enhancement it is too high for the parts still in shadow (shadow 0.96 → 0.83). We did not test this separately.
- **Gray-World** assumes the scene averages to gray. On a scene full of saturated objects it shifts colours that were already correct.

Each improvement was designed for one problem. An ablation study shows exactly this kind of interaction, which is why we ran one.

**Follow-up:** *"So what would you deploy?"* Adaptive thresholds + clutter filter ("HSV improved") as the default, and enhancement only when a colour cast is detected (for example, when the mean a* or b* of LAB is far from 0). Better still, choose the setting automatically from simple image statistics.

---

#### 6. "Your NumPy K-Means does the same thing as `cv2.kmeans`, yet it is about 7 times slower. Why? And why did you need k-means++?"

**Why it is hard:** it is two questions, one on performance and one on the algorithm.

**Answer, speed:** Our K-Means takes about 4–5 ms per box; `cv2.kmeans` takes about 0.7 ms.
- OpenCV is compiled C++ that uses SIMD instructions (one instruction on several numbers) and works in place.
- NumPy runs each step (matrix product, argmin, bincount) as a separate call and creates a temporary array for each, so data goes through memory several times.
- Both run 3 attempts with k-means++ starts, so the work is the same; the difference is the implementation.

We already vectorised it: |p − c|² = |p|² − 2 p·c + |c|² turns all distances into one matrix product, and `np.bincount` computes the means without a Python loop. That halved the time. It is still small next to the network's ≈ 44 ms per frame.

**Answer, k-means++:** K-Means only finds a *local* minimum, so the result depends on the starting centres. With plain random starts, two centres sometimes began in the same colour, and two real colours were merged into one cluster. Our scratch-vs-OpenCV test caught this: one colour was split into two clusters (84 and 116 pixels) while two other colours were merged into one cluster of 400. k-means++ picks each new starting centre with probability ∝ D², the squared distance to the nearest centre so far, so the starts are spread out. Keeping the best of 3 attempts (lowest inertia) gave 0 failures in 200 trials.

**Follow-up:** *"What is the complexity?"* O(n · k · d · iterations) = 1600 pixels × 3 clusters × 3 channels × up to 20 rounds × 3 attempts. That is small because we resize the crop to 40 × 40.

---

#### 7. "Otsu's method assumes a histogram with two peaks. What does `adaptive_sv` do with a completely gray image, or one that is all one colour?"

**Why it is hard:** it tests whether you know the method's assumptions and the edge cases.

**Answer:** In both cases the S histogram has only one peak, so Otsu's threshold is not meaningful. We protect against this in two ways:
1. **Clipping:** S_min is clipped to 40–110 and V_min to 20–100.
    - A gray image has S ≈ 0, so Otsu gives about 0 and S_min becomes 40. All the gray pixels are below 40, so **nothing is detected**, which is correct.
    - In an image that is all red, S is the same everywhere, so Otsu also returns about 0 and S_min becomes 40. The red pixels (S ≈ 205) pass, so the whole image becomes one red region. That is also correct: everything *is* red.
2. **Tests:** `test_adaptive_thresholds_on_one_peak_images` in `tests/test_detection.py` checks both cases (a noisy gray image gives S_min = 40 and no detections; an all-red image gives one red region). Other tests check adaptive thresholds on dark and normal scenes.

We also never use Otsu's threshold directly: S_min = 0.6 × Otsu, so slightly less saturated objects are kept.

**Follow-up:** *"Why the 90th percentile of V and not the mean?"* The mean depends on how much of the image is background. The 90th percentile follows the light on the brightest part of the scene, and ignores the top 10 %, so a few highlights do not move it.

---

#### 8. "Why does hue become unreliable in low light? Show it with the formula."

**Why it is hard:** it needs the actual HSV formula.

**Answer:** Hue is computed from the differences between the channels, divided by the range:

- H = 60° × (G − B) / (max − min) when R is the maximum (similar formulas for G and B)
- S = (max − min) / max

Take a red object (200, 40, 40) at 30 % brightness: (60, 12, 12). Then max − min = 48 instead of 160.

Our low-light condition also adds noise with σ = 5. A ±5 change in G or B now moves the hue by about 60° × 5 / 48 ≈ **6°** per channel. At full brightness (max − min = 160) the same ±5 would move it only about 2°. Colours that sit close to a hue boundary (orange and red, or orange and yellow) then cross it. With 8-bit rounding, small values lose precision too.

CIELAB does better here (94 % against 57 %) because it does not divide by a small range: the colour axes a* and b* just get smaller in the dark, and the nearest reference colour stays the same.

**Follow-up:** *"Then why is CIELAB worse in bright light (59 % against 86 %)?"*
- Our bright-light condition is ×1.5 + 50. Adding 50 to every channel raises max but not max − min, so S drops: the colours are washed out.
- In LAB, washed-out colours move towards the white reference, so the nearest reference becomes "white" or "gray".
- In HSV, the hue survives as long as no channel clips at 255, so the hue rules still name the colour.

---

#### 9. "In bright light even HSV only reaches 0.86. Isn't hue supposed to be independent of brightness?"

**Why it is hard:** it attacks our main claim.

**Answer:** Hue is independent of brightness only for a **multiplicative** change without clipping. If every channel is multiplied by the same factor, the ratios stay the same and so does the hue. Our bright-light condition does two other things:
1. **It adds a constant (+50).** That lowers saturation, S = (max − min) / max, so pale objects fall below S_min.
2. **It clips at 255.** An orange (255, 140, 0) becomes (255, 255, 50) after ×1.5 + 50, which is yellow. Clipping changes the channel ratios, and so it changes the hue.

The confusion matrix agrees: for every classical method the most common colour error is orange → yellow, followed by orange → red. Orange has the narrowest hue band, so a small hue shift moves it into a neighbour. So the claim "HSV is robust to lighting" holds for dimming and shadows (shadow 0.96, against 0.37 for RGB), and it is weaker for over-exposure. RGB scored 0.00 in bright light, so HSV is still far better.

**Follow-up:** *"How would you fix over-exposure?"* Over-exposure loses information that cannot be restored after capture: once a channel is clipped, the original value is gone. The fix is at capture: lower the camera's exposure, or take several exposures and merge them (HDR).

---

#### 10. "You ran each test 3 times. Is that enough to claim one method is better than another?"

**Why it is hard:** it tests statistical honesty.

**Answer:** It depends on the size of the difference.
- Each run has 40 scenes, about 220 objects per condition, and the 3 runs use different seeds. The standard deviation between runs is at most 0.05, and usually 0.01–0.02.
- **Large differences are clearly real:** low light 0.32 against 1.00, or clutter 0.36 against 0.67. They are more than 10 standard deviations apart.
- **Small differences are not significant:** shadow 0.96 (HSV) against 0.97 (HSV improved), noise 0.96 against 0.97, or bright light 0.86 (HSV) against 0.88 (fine-tuned YOLO). We do not claim a winner there.

A proper test would be a paired comparison over the same scenes, for example a paired t-test or a bootstrap confidence interval on the per-scene F1. We did not run one, and we say so.

Also, all of this is on **synthetic** scenes, so it measures robustness to the conditions we simulated, not to every real situation.

**Follow-up:** *"Why synthetic scenes at all?"* Because we know the exact ground truth (boxes and colours), we can control one condition at a time, and every run can be repeated with the same seeds. Real photos are the next step, and the tools for them are ready.

---

### How to answer any tough question

1. **Agree with what is true first.** For example: "Yes, 1.00 is optimistic."
2. **Give the reason, using a definition or formula.**
3. **Give our number.**
4. **Say what we would do next.**

Never claim more than the data shows. "We did not measure that, but we would test it by …" is a strong answer.


<div style="page-break-before: always"></div>

## Appendix B. The five advanced parts in detail

These five parts go beyond the course syllabus. Each part is explained in the same order:

1. The problem.
2. The idea in plain words.
3. The code that does it.
4. A small worked example.
5. What it changed in our results.
6. Its limits.

All numbers come from `python run_part3_demo.py` (see [`outputs/part3/results_table.md`](../outputs/part3/results_table.md)).

| # | Part | File | Main result |
|---|---|---|---|
| 1 | Kalman filter + Hungarian assignment | `tracking.py` | identity switches 30 → 13 |
| 2 | Adaptive thresholds (Otsu + percentile) | `classical_detection.py` | low-light F1 0.32 → 1.00 |
| 3 | Clutter filter (solidity, texture, noise estimate) | `classical_detection.py` | cluttered-scene F1 0.36 → 0.70 |
| 4 | K-Means in CIELAB for the colour of a YOLO box | `yolo_detection.py` | low-light colour naming 57 % → 94 % (CIELAB names) |
| 5 | Transfer learning (fine-tuning YOLO11n) | `train_custom_yolo.py` | cluttered-scene F1 0.01 → 1.00 |

---

### 1. Kalman filter + Hungarian assignment (`tracking.py`)

#### The problem
The original centroid tracker gives a detection the ID of the track whose **last** position is nearest. That fails in two cases:
- An object hides behind something for a few frames. When it comes back it has moved, so it is nearer to nothing and gets a **new ID**.
- Two objects of the same colour pass close to each other, and their IDs **swap**.

#### The idea
Do not compare with where the object *was*. Compare with where it *should be now*.

A Kalman filter keeps, for every object, its position and its velocity, and how sure it is about both. Every frame it runs two steps:

1. **Predict:** move the object by its velocity. Uncertainty grows.
2. **Correct:** if the object was detected, move the estimate towards the detection. Uncertainty shrinks.

While the object is hidden, only the predict step runs, so the track keeps moving behind the occluder.

With many objects we must decide which detection belongs to which track. The **Hungarian algorithm** finds the one-to-one pairing with the smallest total distance. It never gives one detection to two tracks.

#### The code
The state is `x = [cx, cy, vx, vy]` and the model is "constant velocity":

```python
kf = cv2.KalmanFilter(4, 2)                       # 4 state values, 2 measured values
kf.transitionMatrix  = [[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]]   # cx += vx, cy += vy
kf.measurementMatrix = [[1,0,0,0],[0,1,0,0]]      # we only measure cx, cy
kf.processNoiseCov     = diag(1, 1, 0.5, 0.5)     # Q: how much the motion may change
kf.measurementNoiseCov = eye(2) * 4               # R: how noisy a detection is
```

Each frame, `KalmanTracker.update`:
1. Calls `predict()` for every track.
2. Builds a cost matrix of distances between predictions and detections. The cost is infinite if the colours differ or the distance is beyond the **gate**. The gate is 80 px, plus 10 px for every frame the track has been missing.
3. Solves the matching with `lap.lapjv`, a fast Hungarian-type solver.
4. Corrects matched tracks. Unmatched tracks count a missed frame and are deleted after 15. Unmatched detections start new tracks.

#### Worked example
A ball moves 10 px per frame to the right: x = 100, 110, 120. Then it hides for 3 frames and reappears at x = 160.
- **Centroid tracker:** the last position is 120, 40 px away. With other balls nearby, a wrong match or a new ID is likely.
- **Kalman tracker:** it predicted 130, 140, 150 and 160 during and after the gap, so the distance is about 0. It keeps the same ID.

#### The formulas
- Predict: x' = F x, P' = F P Fᵀ + Q
- Gain: K = P' Hᵀ (H P' Hᵀ + R)⁻¹
- Correct: x = x' + K (z − H x'), P = (I − K H) P'

If R is large compared to P', the detection is noisy, so K is small and we trust the prediction. If R is small, K is large and we trust the detection.

#### Result
On 5 synthetic videos with an occluding bar (3150 ground-truth objects):

| Tracker | MOTA | ID switches |
|---|---|---|
| Centroid | 0.87 | 30 |
| Kalman | 0.87 | **13** |

The line counter depends on IDs. It counted **21 of 28** crossings near the occluder with Kalman, against **7** with the centroid tracker.

MOTA is the same because it is dominated by misses and false positives, which come from the *detector*. Both trackers get the same detections.

#### Limits
- The constant-velocity model is wrong for sudden turns or bounces. The gate must then be wide enough.
- Q and R were set by hand, not learned.
- Two same-colour objects that cross *while both are hidden* can still swap. Appearance features (as in DeepSORT) would be the next step.

---

### 2. Adaptive S/V thresholds (`adaptive_sv` in `classical_detection.py`)

#### The problem
HSV thresholding needs minimum saturation (S_min) and brightness (V_min). Each colour has its own fixed values in `config.py` (S 60–100, V 50–100), which work in normal light. At 30 % brightness the V of most objects falls below its limit, so **most objects are missed**: low-light recall was 0.20 and F1 0.32.

#### The idea
Let the image set its own limits.
- **V_min:** look at how bright the bright pixels are (the 90th percentile of V) and take a quarter of that. A dark image gives a low limit and a bright image gives a high one.
- **S_min:** use **Otsu's method** on the S histogram. Otsu tries every threshold and keeps the one that best splits the pixels into two groups ("grayish" and "coloured"), that is, the one with the largest *between-class variance*. We take 60 % of it so weakly coloured objects are kept.
- Both values are clipped (V_min to 20–100 and S_min to 40–110), so a strange image cannot push them to 0.

#### The code
```python
def adaptive_sv(hsv, v_ratio=0.25, s_ratio=0.60):
    v_min = int(np.clip(v_ratio * np.percentile(hsv[..., 2], 90), 20, 100))
    otsu, _ = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    s_min = int(np.clip(s_ratio * otsu, 40, 110))
    return s_min, v_min
```

#### Worked example
- **Normal light** (test scene 100): the 90th percentile of V is 240, so V_min = 0.25 × 240 = 60, which is within the range of our fixed values (50–100).
- **Low light** (image at 30 % brightness, test scene 100): the 90th percentile is 77, so V_min = 0.25 × 77 ≈ 19, which is clipped to **20**. With the fixed limits of 50–100, most of the darkened objects are rejected; with 20 they pass.

#### Why a percentile and not the mean?
The mean depends on how much background there is. A big dark background lowers the mean even when the objects are bright. The 90th percentile measures "how bright is the brightest part of the scene", which follows the lighting, and it ignores the top 10 % so a few specular highlights do not move it.

#### Result
| Condition | Fixed thresholds | Adaptive |
|---|---|---|
| Low light | 0.32 | **1.00** |
| Shadow | 0.96 | 0.97 |
| Normal | 1.00 | 0.97 (with the clutter filter) |

The ratios 0.25 and 0.60 were chosen on separate **tuning scenes** (seeds 5000 and up), not on the test scenes (seeds 100, 1100 and 2100).

#### Limits
- Otsu assumes the S histogram has two peaks. In an image that is almost all coloured, or almost all gray, there is only one peak and the threshold is less meaningful. The clipping limits protect us.
- Adaptive thresholds fix **brightness** only. A **colour cast** moves the hue itself, so they do not help there (0.68 → 0.63). White balance (Gray-World) does (0.96).

---

### 3. Clutter filter (`filter_clutter`, `noise_sigma`)

#### The problem
On a busy background (leaves, carpet, posters), small patches have the same hue as our target colour. HSV thresholding finds them all, so precision drops to 0.23 and F1 to 0.36.

#### The idea
A real object is a **solid** blob with a **smooth** surface. Clutter is ragged and textured. We measure both and reject regions that fail.

1. **Solidity** = contour area ÷ convex-hull area. The convex hull is the "rubber band" around the shape. A disc or square has solidity about 1. A star, a branch or a scribble has much less. We keep regions with solidity ≥ 0.75.
2. **Texture** = the mean absolute **Laplacian** inside the region, after a 9 × 9 Gaussian blur. The Laplacian is the second derivative. It is near 0 on flat colour and large where the intensity changes quickly (fine detail). We erode the region by 7 px first, so the object's own outline is not counted as texture.
3. **Noise-aware limit.** Image noise also makes the Laplacian large, so on a noisy photo *every* object would look textured. We therefore estimate the noise level σ with **Immerkær's method** and raise the limit: max texture = 0.8 + 0.06 × σ.

#### Immerkær's noise estimate
A 3 × 3 kernel that is the difference of two Laplacians:

```
 1 -2  1
-2  4 -2
 1 -2  1
```

It gives 0 on flat areas, ramps and even smooth curves, so what remains is mostly noise. σ = √(π/2) × sum(|response|) / (6 (W−2)(H−2)).

#### The code
```python
max_texture = texture_base + texture_per_noise * noise_sigma(gray)        # 0.8 + 0.06 * sigma
smooth_lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (9, 9), 0), cv2.CV_32F))
for d in detections:
    f = region_features(d["contour"], smooth_lap)       # solidity and texture
    if f["solidity"] >= min_solidity and f["texture"] <= max_texture:
        kept.append(d)
```

#### Result
| Condition | Plain HSV | + clutter filter (ablation) | HSV improved (adaptive + filter, 3 runs) |
|---|---|---|---|
| Cluttered background | 0.36 (precision 0.23) | **0.70** | 0.67 (precision 0.64) |
| Noise (σ = 25) | 1.00 | 0.99 | 0.96 |

Without the noise term, the filter would reject real objects in noisy images.

#### Limits
- A textured real object (a patterned shirt) or a non-convex one (a hand, a banana seen from the side) can be rejected.
- Recall falls a little (0.81 → 0.71 for "HSV improved") because some real objects touch clutter of the same colour and merge into one ragged blob.
- The ablation shows the improvements interact: "enhancement + adaptive + clutter filter" all together scores only 0.57 on clutter, because CLAHE boosts texture. So we choose per condition.

---

### 4. K-Means in CIELAB for the colour of a YOLO box (`dominant_colour`, `kmeans_numpy`)

#### The problem
YOLO tells us *what* an object is ("car") and *where* it is, but not its colour. The box also contains background, windows, tyres and shadows, so the average colour of the box is a muddy mix.

#### The idea
Find the main colour groups inside the box and report the biggest one.

1. **Crop the central 60 %** of the box. The corners are usually background.
2. **Resize the crop to 40 × 40** (1600 pixels), so it is fast on a CPU.
3. **Convert to CIELAB.** In LAB, the straight-line distance between two colours roughly matches how different they *look*. A lit and a shaded part of the same red car are close in LAB, so they fall into one group.
4. **K-Means with k = 3** (our NumPy implementation). The groups are usually object colour, highlight/shadow and leftover background.
5. **Biggest cluster wins**, with one rule: if it is white, gray or black but a coloured cluster has at least 25 % of the pixels, report the coloured one ("Red Car", not "Gray Car" because of the windows).
6. **Name the colour:** by HSV hue bands, or by the nearest CIELAB reference colour (ΔE, the Euclidean distance in LAB).

#### K-Means, step by step
1. Choose k starting centres with **k-means++**. The first centre is a random pixel. Each next centre is chosen with probability proportional to D², its squared distance to the nearest centre already chosen. So the starting centres are spread out.
2. Give every pixel to its nearest centre.
3. Move every centre to the mean of its pixels.
4. Repeat steps 2–3 until the centres move less than 0.5 or 20 rounds have passed.
5. Do all this **3 times** and keep the result with the smallest **inertia** (the sum of squared distances to the centres).

Our scratch-vs-OpenCV test found that with plain random starts, two centres sometimes landed in the same colour, which merged two real colours into one cluster. k-means++ with 3 attempts fixed this: 0 failures in 200 trials.

#### The code (the vectorised part)
```python
d2 = (p**2).sum(1)[:, None] - 2 * pixels @ centres.T + (c**2).sum(1)[None, :]   # |p-c|² for all pairs
labels = d2.argmin(axis=1)
counts = np.bincount(labels, minlength=k)
sums = np.stack([np.bincount(labels, weights=pixels[:, c], minlength=k) for c in range(3)], axis=1)
centres = sums / counts[:, None]
```

|p − c|² = |p|² − 2 p·c + |c|² turns the distance computation into one matrix product, which NumPy runs in optimised C code. Our K-Means takes about **4–5 ms** per box, against 0.7 ms for `cv2.kmeans`, and gives the same clusters (tested on 10 data sets).

#### Result
Colour naming accuracy when the true box is given (Table 5):

| Condition | HSV hue rules | CIELAB distance |
|---|---|---|
| Normal | **100 %** | 87 % |
| Low light | 57 % | **94 %** |
| Bright light | **86 %** | 59 % |
| Colour cast | 75 % | **81 %** |

So **neither naming method is best everywhere**. In the dark, hue becomes unreliable (as V and S drop, hue is computed from tiny differences), but LAB still separates colours. In bright light, colours get washed out towards white, and LAB distance then calls pale colours "white" or "gray".

#### Limits
- k = 3 is fixed. A striped or multi-coloured object gets only its biggest colour.
- The CIELAB reference colours are hand-picked. Learning them from labelled photos would be better.
- The "central 60 %" rule fails for thin objects (a bicycle frame), where the centre is mostly background.

---

### 5. Transfer learning: fine-tuning YOLO11n (`train_custom_yolo.py`)

#### The problem
The pre-trained YOLO11n knows the 80 COCO classes (person, car, cup, ...). Our synthetic test scenes contain coloured **circles, squares, triangles and rectangles**, which are not COCO classes. So the COCO model finds only some of them (normal scenes: precision 0.98 but recall 0.39, F1 0.56) and almost nothing in noise or clutter (F1 0.03 and 0.01).

#### The idea
Training a detector from zero needs hundreds of thousands of labelled images and a GPU. But the early layers of a trained network detect general things (edges, corners, colour blobs, textures) that are useful for *any* images. So we **keep the trained weights and continue training on our own small data set**: transfer learning.

#### How
1. Generate **400 training and 80 validation** synthetic scenes with known boxes, from seeds 20000 and up (separate from the test seeds). Write them in YOLO format: one `.txt` line per object, `class cx cy w h`, normalised to 0–1.
2. Start from `yolo11n.pt` (COCO weights) and train for **25 epochs** at 416 px, batch 16, on the **CPU** (about 15–30 minutes).
3. Save the result as `models/yolo11n_shapes.pt` (5.5 MB). The GUI and the evaluation can use either model.

```python
model = YOLO("yolo11n.pt")                 # start from COCO weights
model.train(data="shapes.yaml", epochs=25, imgsz=416, batch=16, device="cpu")
```

The class names come from the shapes. The **colour still comes from K-Means**, so the network does not need a class for every colour–shape pair.

#### Result
| Condition | YOLO (COCO) | YOLO fine-tuned | HSV improved |
|---|---|---|---|
| Normal | 0.56 | **1.00** | 0.97 |
| Cluttered background | 0.01 | **1.00** | 0.67 |
| Low light | 0.04 | 0.57 | **1.00** |
| Bright light | 0.49 | **0.88** | 0.86 |
| Colour cast | 0.26 | 0.71 | 0.63 (0.96 with enhancement) |

On clutter, the network uses *shape and context*, not colour alone, so it ignores same-coloured background patches that fool HSV thresholding.

In low light, the fine-tuned model has precision = recall = 0.57. It finds every box, but the K-Means colour is wrong, because the HSV naming is right for only 57 % of dark objects (Table 5). The problem is the colour step, not the detector.

#### Limits (say these yourself in the viva)
- The model was trained and tested on the **same kind** of synthetic images (different seeds, same generator). F1 = 1.00 measures learning *this* task, not real-world accuracy.
- It knows only four shapes. For real objects we use the COCO model.
- It misses more partly hidden objects than colour thresholding (351 against 136 misses in the tracking test), although its MOTA is the same (0.87) because it makes far fewer false positives. ByteTrack lowers the misses to 266 (MOTA 0.89).
- Upgrading from YOLOv8n to YOLO11n did not change the fine-tuned F1 (both 0.87 on average), because the remaining errors are colour-naming errors. It did make the model 17 % smaller and cut tracking misses from 967 to 351.
- The next step is to fine-tune on 50+ real labelled photos, which `annotate.py` can produce.

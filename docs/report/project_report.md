<!--
Source of the project report (at most 20 printed pages). Build the PDF with build_report.py.
Special lines:
  FIG <label> | <image path> | <width %> | <caption>
  TAB <label> | <caption>            (placed directly before a table)
  EQ <equation text> | <number>
  [@fig:x] / [@tab:x]                 cross-references, replaced by "Figure n" / "Table n"
-->

# Abstract {.unnumbered}

Detecting and tracking objects by colour is simple and fast, but very sensitive to lighting, shadows and cluttered backgrounds. This project builds and compares two pipelines that run on an ordinary laptop CPU. The classical pipeline uses HSV thresholding with optional adaptive thresholds, morphology, contour analysis, a noise-aware clutter filter and a Kalman-filter tracker. The deep-learning pipeline uses YOLO11n, pre-trained and fine-tuned, and names each object's colour with K-Means clustering in CIELAB. A colour processing module demonstrates colour spaces, equalization, enhancement, filtering and pseudo-colouring, with key operations written from scratch and verified against OpenCV, and everything is available in a Streamlit interface. On synthetic scenes with exact ground truth, under seven conditions and three runs, HSV kept F1 = 0.86 in bright light where RGB fell to 0.00. Adaptive thresholds raised low-light F1 from 0.32 to 1.00, white balance with CLAHE raised colour-cast F1 from 0.68 to 0.96, and the clutter filter roughly doubled F1 on clutter (0.36 to 0.67), where the fine-tuned YOLO reached 1.00. The Kalman tracker reduced identity switches from 30 to 13. The classical pipeline ran about six times faster than YOLO11n on a CPU. Replacing YOLOv8n with YOLO11n gave a 17 % smaller model at the same speed, a much better pre-trained detector and better tracking of partly hidden objects; with ByteTrack it reached the highest tracking accuracy (MOTA 0.89). The two approaches are complementary, and a hybrid is recommended.

**Keywords:** colour image processing, HSV, CIELAB, morphology, object tracking, Kalman filter, YOLO11, K-Means.

# Introduction

## Background and Problem Statement

Colour is a strong cue for finding objects: a robot can pick red parts from a conveyor, a traffic camera can follow a yellow taxi, and a sorting machine can reject fruit of the wrong colour. Colour-based detection needs no training data, is easy to explain and runs in real time on cheap hardware. Its weakness is that the colour a camera records depends on the light: the same red object looks dark in a dim room, washed out in strong light and orange under warm bulbs, and a busy background may contain patches of the same colour. Deep-learning detectors such as YOLO are more robust because they learn what objects look like, but they need labelled data, are slower on a CPU and do not report colour.

**Problem statement:** build a system that detects, labels, counts and tracks objects by colour in images, videos and a live webcam feed, using a classical image processing pipeline and a deep-learning pipeline, and compare the two quantitatively under controlled changes in lighting, noise and clutter on a laptop without a GPU.

## Objectives and Scope

1. **Part 1:** demonstrate colour spaces, histogram equalization, enhancement, noise filtering and pseudo-colouring, and implement key operations from scratch.
2. **Part 2A:** detect, label, count and track objects by colour with HSV thresholding, morphology and contours.
3. **Part 2B:** detect objects with YOLO11n and name their dominant colour with K-Means ("Blue Bus").
4. **Part 3:** compare the methods by accuracy, tracking quality and speed under seven conditions, and improve the weaknesses found.
5. **Part 4:** make every function usable through a graphical interface.

The system runs on a CPU only, has presets for eight colours (red, orange, yellow, green, cyan, blue, purple, pink) and recognises the 80 COCO classes or four synthetic shapes with our fine-tuned model. Accuracy is measured mainly on synthetic scenes, whose ground truth is exact, and checked on real photographs; the test scenes use six of the eight colours (no cyan or pink).

# Literature Review

**Colour models.** RGB mixes colour and brightness, so all three values change when light changes. Smith's HSV model [2] separates hue (the angle on a colour wheel), saturation and value; hue is largely unaffected by uniform brightness changes, which makes HSV the standard space for colour segmentation [1]. CIELAB separates lightness from two opponent colour axes and is designed so that distances match perceived colour differences.

**Enhancement and filtering.** Histogram equalization spreads intensities using the cumulative histogram [1]; CLAHE [3], [4] equalizes small tiles and clips their histograms to limit noise amplification. The Gray-World assumption [5] removes colour casts by equalizing the channel means. The median filter removes impulse noise, and the bilateral filter [6] smooths while preserving edges.

**Segmentation and morphology.** Thresholding produces a binary mask; Otsu's method [17] chooses a threshold that maximises the between-class variance. Morphological opening and closing [7] remove specks and fill holes, regions are extracted by border following [8], and contours can be simplified with the Douglas–Peucker algorithm [9].

**Tracking.** The Kalman filter [18] predicts each object's position and velocity and corrects the prediction with new measurements. SORT [15] combined it with optimal assignment by the Hungarian algorithm, and ByteTrack [19] also matches low-confidence detections. Tracking is commonly evaluated with the CLEAR-MOT metrics [20].

**Deep learning and clustering.** One-stage detectors such as YOLO [12] predict all boxes in one network pass; YOLO11n [13] is small enough for a CPU and is pre-trained on COCO [14]. Transfer learning adapts such a network to new classes with little data. K-Means [10], [11] with k-means++ initialisation [16] finds the main colours of a region.

**Our contribution.** Classical and deep-learning detectors are rarely compared on the same data. This work evaluates both on identical scenes and conditions with repeated runs, measures each improvement in an ablation study, gives the deep-learning pipeline a fair test by fine-tuning it, and verifies from-scratch implementations automatically against OpenCV.

# Methodology

## System Overview

The system has four parts sharing one Python code base ([@fig:arch]). The input (image, video or webcam) can optionally be altered by a simulated lighting condition, processed by either pipeline, and tracked, counted and displayed. It is built with OpenCV, NumPy, Matplotlib, Streamlit, Plotly and Ultralytics YOLO11 (PyTorch). The main modules are `colour_processing.py` (Part 1), `classical_detection.py` (Part 2A), `yolo_detection.py` (Part 2B), `tracking.py` and `counting.py`, `evaluation.py` (Part 3) and `app.py` (Part 4); all settings are kept in `config.py`, and 121 automated tests run on every change. Timings were measured on an Intel Xeon CPU at 2.30 GHz without a GPU.

FIG fig:arch | architecture.png | 80 | System architecture. Both pipelines share the input, tracking, counting and output stages.

## Colour Image Processing (Part 1)

Images are converted between RGB, HSV, CIELAB, YCrCb and grayscale (Y = 0.299R + 0.587G + 0.114B). With R, G, B in 0–1, V = max(R, G, B), C = V − min(R, G, B) and S = C / V, and the hue is

EQ H = 60° × (G − B)/C if V = R;   60° × (B − R)/C + 120° if V = G;   60° × (R − G)/C + 240° if V = B | 1

OpenCV stores H / 2 (0–179), so red lies at both ends of the range. Histogram equalization maps each level k through the cumulative histogram, new(k) = round((cdf(k) − cdf_min) / (N − cdf_min) × 255). Equalizing R, G and B separately changes their ratio and therefore the hue, so we equalize only V ([@fig:equal]). Enhancement covers gamma correction, contrast stretching (2nd–98th percentile), CLAHE on the L channel of CIELAB and Gray-World white balance. Gaussian, median and bilateral filters are compared with PSNR = 10 log10(255² / MSE), and pseudo-colouring maps gray levels to colours through look-up tables. RGB-to-gray, RGB-to-HSV, histogram equalization, a heat colour map and K-Means were also written with NumPy only and compared with OpenCV by automated tests.

## Classical Detection and Tracking (Part 2A)

Each frame is smoothed (5 × 5 Gaussian) and converted to HSV. For each colour, `cv2.inRange` keeps pixels within its hue range and above its own minimum saturation and value ([@tab:hsv]); red combines two ranges. The hue ranges cover the whole circle without gaps. The mask is cleaned by opening and then closing with a 5 × 5 ellipse, external contours are extracted, and regions under 500 pixels are discarded. For each region we compute the bounding box, the centroid from image moments (cx = M10/M00, cy = M01/M00) and the shape: `approxPolyDP` with a tolerance of 4 % of the perimeter gives 3 vertices for a triangle, 4 for a square or rectangle (by the side ratio of the rotated box), and many vertices with circularity 4πA/P² > 0.8 for a circle. Detections are labelled ("Red Circle") and counted per colour ([@fig:pipeline]).

TAB tab:hsv | Default hue ranges (OpenCV units, degrees ÷ 2) and minimum S and V (0–255).

| Colour | Hue | S_min | V_min | Colour | Hue | S_min | V_min |
|---|---|---|---|---|---|---|---|
| red | 0–9, 170–179 | 100 | 70 | cyan | 86–94 | 90 | 60 |
| orange | 10–21 | 100 | 100 | blue | 95–128 | 100 | 50 |
| yellow | 22–34 | 90 | 100 | purple | 129–160 | 60 | 50 |
| green | 35–85 | 70 | 50 | pink | 161–169 | 60 | 80 |

FIG fig:pipeline | ../../outputs/part2/08_classical_pipeline.png | 92 | The classical pipeline on a noisy scene: input, hue channel, red mask from two hue ranges, opening, closing, contours with centroids, and final labels and counts.

**Adaptive thresholds.** Fixed limits fail when the whole scene darkens, so the adaptive option computes them from each frame, with P90 the 90th percentile and Otsu(S) Otsu's threshold of the saturation channel (factors chosen on separate tuning scenes):

EQ V_min = clip(0.25 × P90(V), 20, 100),     S_min = clip(0.6 × Otsu(S), 40, 110) | 2

**Clutter filter.** Real objects are solid and smooth; clutter is ragged and textured. A region is kept only if its solidity (area ÷ convex-hull area) is at least 0.75 and its texture (mean absolute Laplacian of the blurred image inside the region) is at most 0.8 + 0.06σ, where σ is the frame's noise level estimated with Immerkær's method [21], so that noisy frames are not rejected.

**Tracking and counting.** The original centroid tracker gives each detection the identity of the nearest track of the same colour within 80 pixels. The improved tracker keeps a constant-velocity Kalman filter per object (state [cx, cy, vx, vy]):

EQ x′ = F x,  P′ = F P Fᵀ + Q;    K = P′Hᵀ(H P′Hᵀ + R)⁻¹,  x = x′ + K(z − H x′) | 3

Each frame, all tracks are predicted, a cost matrix of prediction–detection distances is built (infinite for another colour or beyond a gate of 80 pixels plus 10 per missed frame), and the optimal assignment is found with the Jonker–Volgenant (Hungarian-type) solver. Unmatched tracks coast on their prediction for up to 15 frames, so hidden objects keep their identity. YOLO detections can also be tracked with ByteTrack [19]: boxes with a confidence as low as 0.1 may continue a track, but only for objects already seen at the normal confidence. A line counter counts a crossing when the sign of the cross product (B − A) × (P − A) changes for the same track, once per direction.

## Deep-Learning Detection (Part 2B)

YOLO11n (about 2.6 million parameters) runs on the CPU with confidence 0.35 and input size 640, returning a class, confidence and box per object after non-maximum suppression. For each box, the central 60 % is resized to 40 × 40 pixels and converted to CIELAB, where distance matches perceived colour difference. Our NumPy K-Means (k = 3, k-means++ initialisation, best of three attempts) clusters the pixels, and the largest cluster gives the colour, unless it is white, gray or black and a chromatic cluster holds at least 25 % of the pixels. The colour is named by HSV hue rules or by the nearest CIELAB reference, giving labels such as "Blue Bus".

Because the COCO model cannot recognise our synthetic test shapes, YOLO11n was also **fine-tuned** from its COCO weights on 400 generated training scenes and 80 validation scenes (seeds separate from the test seeds), for 25 epochs at 416 pixels on the CPU. The colour still comes from K-Means.

## Evaluation Design (Part 3)

Each synthetic test scene (640 × 480) contains 4–7 shapes in six colours on a gradient background; every object has its own random colour variation and shading, and the generator records its true box, colour and shape. Seven conditions are applied ([@tab:conditions], [@fig:conditions]).

TAB tab:conditions | Simulated test conditions.

| Condition | Simulation | Condition | Simulation |
|---|---|---|---|
| normal | unchanged | colour cast | blue × 0.75, red × 1.3 |
| low light | brightness × 0.3, noise σ = 5 | noise | Gaussian noise, σ = 25 |
| bright light | × 1.5 + 50 (saturating) | cluttered | 60 lines and 25 blobs of colour |
| shadow | soft region darkened to 45 % | | |

FIG fig:conditions | ../../outputs/part3/15_condition_examples.png | 85 | The seven test conditions applied to the same synthetic scene.

Six methods were compared: an RGB threshold baseline (the centre of each colour's range ± 60 per channel), the HSV threshold pipeline, HSV with enhancement (Gray-World and CLAHE), HSV improved (adaptive thresholds and clutter filter), YOLO11n + K-Means with COCO weights (scored on box and colour only) and the fine-tuned YOLO11n. A detection is a true positive if its IoU with a ground-truth box is at least 0.5 and its colour is correct; precision, recall and F1 = 2PR / (P + R) follow. Each experiment uses 40 scenes per condition and is repeated on three independent test sets (mean ± standard deviation). Tracking was evaluated on five generated videos of 120 frames with six moving balls and an occluding bar, using MOTA = 1 − (misses + false positives + identity switches) / ground-truth objects. Speed is the mean of five timings on 640 × 480 frames.

## Graphical Interface (Part 4)

The Streamlit interface ([@fig:gui]) has seven pages: Home, Colour Spaces, Enhancement, Colour Detection, YOLO Detection, Comparison and About. The sidebar selects the input (sample image, upload, webcam, video) and a simulated lighting condition. The detection pages show results tables, the time per stage and the masks, support live webcam and video tracking with motion trails and the line counter, and offer CSV and MP4 downloads. Detection settings can be saved and loaded. Invalid inputs (empty or damaged files, a missing camera) produce clear messages instead of errors.

# Results and Discussion

## Colour Processing

Equalizing R, G and B separately shifted the hue by about 60° on average, whereas equalizing only V shifted it by about 0.1° ([@fig:equal]). The median filter removed salt-and-pepper noise almost completely, and Gray-World removed an artificial warm cast. All from-scratch implementations agreed with OpenCV on every pixel within ±1 gray level, and our K-Means found the same clusters as `cv2.kmeans` ([@tab:scratch]). OpenCV is faster because it is compiled C++ using SIMD instructions, whereas NumPy creates temporary arrays at every step.

FIG fig:equal | ../../outputs/part1/03_equalization.png | 72 | Equalizing R, G and B separately changes the colours (mean hue shift about 60°); equalizing only V keeps them (about 0.1°).

TAB tab:scratch | From-scratch NumPy implementations against OpenCV (640 × 480 image).

| Operation | NumPy (ms) | OpenCV (ms) | Agreement with OpenCV |
|---|---|---|---|
| RGB → grayscale | ≈ 1.5 | ≈ 0.03 | 100 % of pixels |
| RGB → HSV | ≈ 26 | ≈ 0.05 | 100 % within ±1 |
| Histogram equalization | ≈ 0.9 | ≈ 0.25 | identical |
| K-Means (1600 pixels, k = 3) | ≈ 4–5 | ≈ 0.7 | same clusters |

## Detection Examples

On a synthetic scene the classical pipeline found all nine objects with the correct colour and shape ([@fig:pipeline]). On a real photograph of fruit it found the colour regions, but the shape labels were meaningless ("Yellow Pentagon"), because the shape rules are designed for flat geometric shapes ([@fig:classical]). YOLO11n with K-Means gave useful labels on real photographs, such as "Blue Bus" and "Orange Orange", with tight boxes ([@fig:yolo]). It also showed typical failures: a red circle was called "Red Frisbee", the nearest COCO class, most synthetic shapes were not detected at all, and a lemon was labelled "Yellow Orange" (right colour, wrong class).

FIG fig:classical | ../../outputs/part2/10_classical_detection.png | 85 | Classical detection with colour masks, labels and counts on a synthetic scene (top) and a real photograph of fruit (bottom).

FIG fig:yolo | ../../outputs/part2/12_yolo_colour.png | 92 | YOLO11n (COCO) with the dominant colour from K-Means on real photographs and a synthetic scene.

## Accuracy under Different Conditions

[@tab:f1] and [@fig:f1] give the F1 score of each method in each condition. Standard deviations over the three runs were at most 0.05, so larger differences are not due to chance.

TAB tab:f1 | F1 score by condition (mean ± standard deviation over three runs of 40 scenes).

| Condition | RGB | HSV | HSV + enh. | HSV improved | YOLO (COCO) | YOLO fine-tuned |
|---|---|---|---|---|---|---|
| normal | 0.82 ± 0.01 | **1.00** ± 0.00 | **1.00** ± 0.00 | 0.97 ± 0.01 | 0.56 ± 0.02 | **1.00** ± 0.00 |
| low light | 0.00 ± 0.00 | 0.32 ± 0.01 | 0.68 ± 0.01 | **1.00** ± 0.00 | 0.04 ± 0.02 | 0.57 ± 0.02 |
| bright light | 0.00 ± 0.00 | 0.86 ± 0.02 | 0.84 ± 0.01 | 0.86 ± 0.01 | 0.49 ± 0.01 | **0.88** ± 0.02 |
| shadow | 0.37 ± 0.03 | 0.96 ± 0.01 | 0.95 ± 0.01 | **0.97** ± 0.01 | 0.49 ± 0.03 | 0.94 ± 0.01 |
| colour cast | 0.60 ± 0.03 | 0.68 ± 0.04 | **0.96** ± 0.01 | 0.63 ± 0.02 | 0.26 ± 0.00 | 0.71 ± 0.05 |
| noise | 0.83 ± 0.01 | **1.00** ± 0.00 | 0.88 ± 0.01 | 0.96 ± 0.01 | 0.03 ± 0.01 | 0.97 ± 0.01 |
| cluttered | 0.30 ± 0.01 | 0.36 ± 0.01 | 0.34 ± 0.00 | 0.67 ± 0.02 | 0.01 ± 0.00 | **1.00** ± 0.00 |

FIG fig:f1 | ../../outputs/part3/17_f1_by_condition.png | 92 | F1 score of each method in each condition, with error bars over three runs.

**HSV against RGB.** RGB thresholding scored 0.00 in both low and bright light. As an orange object is dimmed to 0.2× its brightness, its hue stays at 34°, and the HSV threshold detects it fully from 0.5× to 1.2×, the RGB box only from 0.9× to 1.1× ([@fig:hsvrgb]). Above 1.1× the red channel clips at 255 and the hue moves towards yellow (60° at 2×). HSV is still imperfect in bright light (0.86), because adding a constant lowers saturation and clipping at 255 shifts some hues; the most frequent colour error of all HSV methods was orange reported as yellow, as orange has the narrowest hue band.

FIG fig:hsvrgb | ../../outputs/part3/16_hsv_vs_rgb_brightness.png | 92 | RGB and HSV values of an orange object as brightness changes, and the brightness range in which each threshold detects it.

**Improvements.** Adaptive thresholds raised low-light F1 from 0.32 to 1.00, white balance with CLAHE raised colour-cast F1 from 0.68 to 0.96, and the clutter filter roughly doubled F1 on clutter by raising precision from 0.23 to 0.64.

**YOLO.** The COCO model scored 0.56 on normal scenes (precision 0.98, recall 0.39) and almost zero under noise and clutter, because the shapes are not COCO classes. After fine-tuning it reached 1.00 on normal and cluttered scenes, recognising objects by shape rather than colour alone, but only 0.57 in low light, where it found every object but the HSV naming of dark pixels was wrong in 43 % of cases ([@tab:naming]). In bright light it scored 0.88, level with HSV (0.86) within the run-to-run variation.

## Ablation Study and Colour Naming

[@tab:ablation] removes or adds one step at a time. Removing the blur lowered F1 under noise from 1.00 to 0.70, and a 50-pixel area filter reduced cluttered-scene F1 to 0.05, making the area filter the most important step against clutter. Combining all three improvements was not best everywhere (shadow 0.83, clutter 0.57), because CLAHE increases texture and noise, which the clutter filter then rejects. The steps interact, so the best combination depends on the condition.

TAB tab:ablation | Ablation study (F1, one run of 40 scenes per condition).

| Variant | normal | low | bright | shadow | cast | noise | clutter |
|---|---|---|---|---|---|---|---|
| HSV pipeline (baseline) | 1.00 | 0.32 | 0.84 | 0.96 | 0.68 | 1.00 | 0.37 |
| No Gaussian blur | 1.00 | 0.13 | 0.84 | 0.96 | 0.68 | 0.70 | 0.35 |
| No morphology | 1.00 | 0.35 | 0.85 | 0.96 | 0.64 | 1.00 | 0.28 |
| Area filter 50 px | 1.00 | 0.30 | 0.84 | 0.96 | 0.67 | 0.98 | 0.05 |
| + enhancement | 1.00 | 0.69 | 0.83 | 0.95 | **0.96** | 0.86 | 0.34 |
| + adaptive S/V | 1.00 | **1.00** | 0.85 | **1.00** | 0.67 | 1.00 | 0.33 |
| + clutter filter | 1.00 | 0.29 | 0.84 | 0.95 | 0.65 | 0.99 | **0.70** |
| + all three | 0.93 | 0.99 | 0.84 | 0.83 | 0.92 | 0.93 | 0.57 |

[@tab:naming] measures colour naming alone, given the true box. CIELAB naming was much better in low light (94 % against 57 %), where the hue of dark pixels is unreliable, but worse in bright light (59 % against 86 %), where washed-out colours lie closer to the white and gray references.

TAB tab:naming | Colour naming accuracy given the true box (% correct).

| Method | normal | low | bright | shadow | cast | noise | clutter |
|---|---|---|---|---|---|---|---|
| HSV hue rules | **100** | 57 | **86** | **93** | 75 | **98** | **100** |
| CIELAB distance | 87 | **94** | 59 | 90 | **81** | 87 | 91 |

## Tracking and Counting

The Kalman tracker reduced identity switches from 30 to 13 ([@tab:tracking]). MOTA was unchanged (0.87) because misses and false positives come from the shared detector. Detecting on every second frame and using the Kalman prediction in between almost doubled the speed for a loss of 0.02 MOTA. The fine-tuned YOLO11n reached the same MOTA (0.87) with far fewer false positives, but missed more partly hidden balls, as it was trained only on fully visible shapes; with YOLO, detecting every second frame slightly raised MOTA (0.88) because the Kalman prediction filled some of those gaps. ByteTrack gave the highest MOTA (0.89): the low confidence boxes of half-hidden balls reduced the misses from 351 to 266, but it had the most identity switches (35). Stable identities matter for counting: with the counting line near the occluding bar, the Kalman tracker counted 21 of 28 crossings, the centroid tracker only 7 and ByteTrack only 1, because balls leaving the bar received new identities.

TAB tab:tracking | Tracking on five synthetic videos with an occluding bar (3150 ground-truth objects).

| Method | MOTA | ID switches | Misses | False pos. | FPS |
|---|---|---|---|---|---|
| Centroid tracker | 0.87 | 30 | 136 | 251 | 227 |
| **Kalman tracker** | 0.87 | **13** | 136 | 251 | 209 |
| Kalman, detect every 2nd frame | 0.85 | 20 | 141 | 322 | 423 |
| YOLO fine-tuned + ByteTrack | **0.89** | 35 | 266 | 37 | 28 |
| YOLO fine-tuned + Kalman | 0.87 | 28 | 351 | 41 | 31 |
| YOLO fine-tuned + Kalman, every 2nd | 0.88 | 29 | 258 | 102 | 59 |

## Speed, Noise and Real Photographs

The classical pipeline with six colours ran six times faster than YOLO11n at 640 pixels ([@tab:speed]). A 320-pixel input or running YOLO on every second frame reached 40–66 FPS, while ONNX Runtime was slower than PyTorch on this CPU. The network takes about 85 % of YOLO's time (44 ms); our K-Means colour step adds about 1 ms per box. All timings were made on a 2.3 GHz, four-core cloud CPU; a faster laptop gives higher numbers with similar ratios.

TAB tab:speed | Processing speed on the CPU (640 × 480 frames, mean of five timings).

| Method | ms / frame | FPS | Method | ms / frame | FPS |
|---|---|---|---|---|---|
| Classical, 6 colours | 6.6 | 152 | YOLO11n 320 + K-Means | 15.1 | 66 |
| + Kalman tracking, drawing | 7.6 | 132 | YOLO11n 640, every 2nd frame | 25.2 | 40 |
| Classical improved | 10.8 | 92 | YOLO11n 640 + K-Means | 40.2 | 25 |
| Classical + enhancement | 21.3 | 47 | YOLO11n 640, ONNX Runtime | 47.5 | 21 |

With the detector's own blur switched off, a median pre-filter kept F1 ≥ 0.99 for Gaussian noise up to σ = 60 and salt-and-pepper noise up to 60 %, whereas the bilateral filter failed on strong noise (F1 = 0.00 at 40 % salt-and-pepper) because it keeps pixels that differ strongly from their neighbours.

On three real photographs, adaptive thresholds kept 52 % of the objects in low light where fixed thresholds kept none, and enhancement kept 92 % under a colour cast against 21 %. YOLO kept 92–100 % of its boxes in bright light, shadow and colour cast (58–67 % in low light and noise), but many changed colour name. On one hand-labelled photograph (7 objects), HSV thresholding reached F1 = 0.62, YOLO 0.55 and HSV with adaptive thresholds only 0.40, while YOLO's boxes fitted more tightly (mean IoU 0.89 against 0.73). One photograph is too small a sample for firm conclusions.

## Model Upgrade: YOLOv8n to YOLO11n

The project first used YOLOv8n and was then upgraded to YOLO11n [13]. Both were tested on the same scenes and fine-tuned the same way ([@fig:upgrade], [@tab:upgrade]). YOLO11n has 17 % fewer parameters and runs at the same speed. Its pre-trained COCO model finds many more of our shapes (mean F1 0.07 → 0.26) and 12 instead of 8 objects on the three real photographs. After fine-tuning both models score the same F1 (0.87): both find practically every object, so the remaining errors come from the shared colour-naming step. The clearest gain is in tracking, where the fine-tuned YOLO11n missed far fewer partly hidden balls (967 → 351) and MOTA rose from 0.68 to 0.87.

FIG fig:upgrade | ../../outputs/part3/28_yolo_upgrade.png | 92 | F1 of YOLOv8n and YOLO11n, pre-trained (COCO) and fine-tuned, on the same scenes.

TAB tab:upgrade | YOLOv8n against YOLO11n (one run; speed at 640 px for COCO and 416 px for fine-tuned models; MOTA with the Kalman tracker).

| Model | Parameters | ms / frame | Mean F1 | Real-photo objects | Tracking MOTA |
|---|---|---|---|---|---|
| YOLOv8n (COCO) | 3.16 M | 43.3 | 0.07 | 8 | – |
| **YOLO11n (COCO)** | **2.62 M** | 43.0 | **0.26** | **12** | – |
| YOLOv8n fine-tuned | 3.14 M | 41.2 | 0.87 | – | 0.68 |
| **YOLO11n fine-tuned** | **2.61 M** | **37.4** | 0.87 | – | **0.87** |

## Discussion

The two approaches are complementary ([@tab:summary]). The classical pipeline is fast, needs no training and is fully explainable, and with the right step for each condition it is very accurate; its weaknesses are clutter and meaningless shape labels on real objects. The deep-learning pipeline knows what objects are, ignores same-coloured clutter and gives tight boxes, but it only knows its training classes, misses partly hidden objects and is six times slower on a CPU. A practical system should be a hybrid: a YOLO model fine-tuned on the real target objects finds them, their colour is named after white balance (in CIELAB for dark scenes), and a Kalman tracker keeps identities while YOLO runs on every second frame.

TAB tab:summary | Which method to use when.

| Criterion | Better method | Criterion | Better method |
|---|---|---|---|
| Speed | Classical (≈ 6× faster) | Cluttered background | Fine-tuned YOLO (1.00) |
| Low light | HSV + adaptive (1.00) | Colour names in the dark | CIELAB (94 %) |
| Colour cast | HSV + enhancement (0.96) | Keeping identities | Kalman tracker |
| No training, explainable | Classical | Object categories | YOLO only |

FIG fig:gui | gui_grid.jpg | 78 | The Streamlit interface: Home, Colour Detection, YOLO Detection and Comparison pages (taken on a busy laptop, so the times are higher than in the speed table).

# Conclusion and Future Work

This project built and compared a classical and a deep-learning system for colour-based object detection and tracking that run in real time on a CPU. All Part 1 operations were demonstrated, confirming that equalization must be applied to brightness only, and our from-scratch code matched OpenCV within ±1. HSV thresholding with morphology found all objects in plain scenes at about 150 FPS on our test CPU and stayed usable in bright light (F1 = 0.86) where RGB failed. YOLO11n with K-Means gave meaningful labels on real images and, after fine-tuning, reached F1 = 1.00 on cluttered backgrounds; compared with YOLOv8n it is 17 % smaller at the same speed and tracks partly hidden objects much better. Adaptive thresholds (low light 0.32 → 1.00), white balance with CLAHE (colour cast 0.68 → 0.96), the clutter filter (0.36 → 0.67) and the Kalman tracker (identity switches 30 → 13) each fixed a measured weakness, and the ablation study showed that they must be chosen per condition. Every function is available in the Streamlit interface.

**Limitations.** Most results come from synthetic scenes and only one real photograph is hand-labelled; the fine-tuned YOLO was trained and tested on the same kind of synthetic images, so its scores are optimistic; colour boundaries were chosen by hand; and the lighting conditions are simulated pixel operations.

**Future work.** Label 50 or more real photographs and fine-tune YOLO on them; choose enhancement steps automatically per frame; learn colour boundaries from data; speed up inference with OpenVINO or quantisation; and add appearance features (as in DeepSORT) for long occlusions.

# References {.unnumbered}

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
2. A. R. Smith, "Color gamut transform pairs," *ACM SIGGRAPH Computer Graphics*, vol. 12, no. 3, pp. 12–19, 1978.
3. S. M. Pizer *et al.*, "Adaptive histogram equalization and its variations," *Computer Vision, Graphics, and Image Processing*, vol. 39, no. 3, pp. 355–368, 1987.
4. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*. Academic Press, 1994, pp. 474–485.
5. G. Buchsbaum, "A spatial processor model for object colour perception," *J. Franklin Institute*, vol. 310, no. 1, pp. 1–26, 1980.
6. C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in *Proc. IEEE ICCV*, 1998, pp. 839–846.
7. J. Serra, *Image Analysis and Mathematical Morphology*. Academic Press, 1982.
8. S. Suzuki and K. Abe, "Topological structural analysis of digitized binary images by border following," *CVGIP*, vol. 30, no. 1, pp. 32–46, 1985.
9. D. H. Douglas and T. K. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line or its caricature," *Cartographica*, vol. 10, no. 2, pp. 112–122, 1973.
10. J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symp.*, 1967, pp. 281–297.
11. S. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.
12. J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. IEEE CVPR*, 2016, pp. 779–788.
13. G. Jocher and J. Qiu, *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics
14. T.-Y. Lin *et al.*, "Microsoft COCO: Common objects in context," in *Proc. ECCV*, 2014, pp. 740–755.
15. A. Bewley, Z. Ge, L. Ott, F. Ramos and B. Upcroft, "Simple online and realtime tracking," in *Proc. IEEE ICIP*, 2016, pp. 3464–3468.
16. D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," in *Proc. ACM-SIAM SODA*, 2007, pp. 1027–1035.
17. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
18. R. E. Kalman, "A new approach to linear filtering and prediction problems," *J. Basic Engineering*, vol. 82, no. 1, pp. 35–45, 1960.
19. Y. Zhang *et al.*, "ByteTrack: Multi-object tracking by associating every detection box," in *Proc. ECCV*, 2022, pp. 1–21.
20. K. Bernardin and R. Stiefelhagen, "Evaluating multiple object tracking performance: The CLEAR MOT metrics," *EURASIP J. Image and Video Processing*, vol. 2008, 2008.
21. J. Immerkær, "Fast noise variance estimation," *Computer Vision and Image Understanding*, vol. 64, no. 2, pp. 300–302, 1996.

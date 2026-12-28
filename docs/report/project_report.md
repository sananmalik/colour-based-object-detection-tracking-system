<!--
Source of the project report (at most 20 printed pages). Build the PDF with build_report.py.
Special lines:
  FIG <label> | <image path> | <width %> | <caption>
  TAB <label> | <caption>            (placed directly before a table)
  EQ <equation text> | <number>
  [@fig:x] / [@tab:x]                 cross-references, replaced by "Figure n" / "Table n"
-->

# Abstract {.unnumbered}

Finding objects by their colour is simple and fast, but it is easily disturbed by lighting, shadows and busy backgrounds. In this project we built two systems for this task and compared them on an ordinary laptop processor (CPU). The first is a classical image processing pipeline. It selects colours in the HSV colour space, cleans the result, finds the objects and tracks them with a Kalman filter. The second is a deep-learning pipeline. It finds objects with the YOLO11n network and names their colour with K-Means clustering. We also wrote several basic operations ourselves, checked them against OpenCV, and made everything available in a Streamlit application.

We tested both systems on computer-generated scenes, where the correct answer is known exactly, under seven conditions. Accuracy is given as the F1 score, where 1.00 is perfect. In bright light, HSV kept an F1 of 0.86, while RGB fell to 0.00. Adaptive thresholds raised the F1 in low light from 0.32 to 1.00. White balance with contrast enhancement raised it from 0.68 to 0.96 under a colour cast. Our clutter filter raised it from 0.36 to 0.67 on busy backgrounds, where the fine-tuned YOLO reached 1.00. The Kalman tracker reduced identity mistakes from 30 to 13. The classical pipeline was about six times faster than YOLO11n. Each system is strong where the other is weak, so we recommend using them together.

**Keywords:** colour image processing, HSV, CIELAB, morphology, object tracking, Kalman filter, YOLO11, K-Means.

# Introduction

## Background and Problem Statement

Colour is one of the easiest ways to find an object. A robot can pick red parts from a conveyor belt, a traffic camera can follow a yellow taxi, and a sorting machine can remove fruit of the wrong colour. Colour-based detection needs no training data, is easy to explain and runs in real time on low-cost hardware.

Its main weakness is light. The same red object looks dark in a dim room, pale in strong light and orange under a warm bulb. A busy background may also contain patches of the same colour. Deep-learning detectors such as YOLO handle these problems better because they learn what objects look like. However, they need labelled training data, are slower on a CPU and do not tell us the colour of the object.

**Problem statement:** build a system that detects, labels, counts and tracks objects by colour in images, videos and a live webcam. Build it in two ways, with classical image processing and with deep learning, and measure how well each one works when the lighting, noise and background change, using a computer without a graphics card (GPU).

## Objectives and Scope

1. **Part 1:** show how colour spaces, histogram equalization, enhancement, noise filters and pseudo-colouring work, and write the key operations ourselves.
2. **Part 2A:** detect, label, count and track objects by colour with classical image processing.
3. **Part 2B:** detect objects with YOLO11n and name their main colour with K-Means, for example "Blue Bus".
4. **Part 3:** compare the methods by accuracy, tracking quality and speed under seven conditions, and improve the weak points we find.
5. **Part 4:** make every function easy to use through a graphical interface.

The system runs on a CPU only. It has ready-made settings for eight colours: red, orange, yellow, green, cyan, blue, purple and pink. YOLO recognises the 80 everyday classes of the COCO dataset, or four simple shapes with our own fine-tuned model. We measured accuracy mainly on generated scenes, because their correct answers are known exactly, and then checked the system on real photographs. The generated scenes use six of the eight colours (no cyan or pink).

# Literature Review

**Colour models.** RGB mixes colour and brightness, so all three values change when the light changes. Smith's HSV model [2] separates hue (the type of colour, given as an angle on a colour wheel), saturation (how pure the colour is) and value (how bright it is). Hue changes very little when only the brightness changes, so HSV is widely used to select colours [1]. CIELAB separates lightness from colour and is designed so that the distance between two colours matches how different they look to the eye.

**Enhancement and filtering.** Histogram equalization improves contrast by spreading the brightness values over the full range [1]. CLAHE [3], [4] does this in small tiles and limits the increase in noise. The Gray-World method [5] removes a colour tint by making the average red, green and blue equal. The median filter removes isolated black and white dots, and the bilateral filter [6] smooths an image while keeping its edges.

**Segmentation and morphology.** Thresholding turns an image into a black-and-white mask. Otsu's method [17] chooses the threshold that best separates the pixels into two groups. Morphological opening and closing [7] remove small specks and fill small holes. The outline of each region is then traced [8] and can be simplified to a few corner points with the Douglas–Peucker algorithm [9].

**Tracking.** A Kalman filter [18] predicts where an object will be next and corrects the prediction when the object is seen again. SORT [15] combines this with the Hungarian algorithm, which finds the best match between predictions and detections. ByteTrack [19] also uses detections with low confidence. Tracking quality is usually measured with the CLEAR-MOT metrics [20].

**Deep learning and clustering.** YOLO [12] finds all objects in one pass through a neural network. YOLO11n [13] is small enough for a CPU and is already trained on the COCO dataset [14]. Transfer learning adapts such a network to new classes with little data. K-Means [10], [11] groups similar pixels to find the main colours of a region, and k-means++ [16] gives it better starting points.

**Our contribution.** Many projects use either a classical or a deep-learning method. We test both on exactly the same scenes, repeat every accuracy test three times, measure the effect of each improvement separately, and fine-tune YOLO so that the comparison is fair. We also check our own implementations against OpenCV with automated tests.

# Methodology

## System Overview

The system has four parts that share one Python program ([@fig:arch]). The input can be an image, a video or a webcam. The user can also simulate a lighting condition. The input then goes through one of the two pipelines, and the objects are tracked, counted and shown on the screen.

We used OpenCV, NumPy, Matplotlib, Streamlit, Plotly and Ultralytics YOLO11 (PyTorch). The main files are `colour_processing.py` (Part 1), `classical_detection.py` (Part 2A), `yolo_detection.py` (Part 2B), `tracking.py` and `counting.py`, `evaluation.py` (Part 3) and `app.py` (Part 4). All settings are kept in one file, `config.py`, and 121 automated tests run on every change. The speed was measured on an Intel Xeon CPU at 2.30 GHz without a GPU.

FIG fig:arch | architecture.png | 80 | System architecture. Both pipelines share the input, tracking, counting and output stages.

## Colour Image Processing (Part 1)

Images are converted between RGB, HSV, CIELAB, YCrCb and grayscale (Y = 0.299R + 0.587G + 0.114B). To convert RGB to HSV, we first scale R, G and B to the range 0–1. Then V = max(R, G, B), C = V − min(R, G, B), S = C / V, and the hue is

EQ H = 60° × (G − B)/C if V = R;   60° × (B − R)/C + 120° if V = G;   60° × (R − G)/C + 240° if V = B | 1

OpenCV stores half of the hue angle (0–179), so red appears at both ends of the range.

**Histogram equalization** replaces each brightness level k using the cumulative histogram: new(k) = round((cdf(k) − cdf_min) / (N − cdf_min) × 255). If R, G and B are equalized separately, their ratio changes, and so does the colour. We therefore equalize only the brightness channel V ([@fig:equal]).

**Enhancement and filters.** The enhancement tools are gamma correction, contrast stretching (2nd to 98th percentile), CLAHE on the lightness channel of CIELAB, and Gray-World white balance. We compare the Gaussian, median and bilateral filters with PSNR = 10 log10(255² / MSE), where a higher value means a cleaner image. Pseudo-colouring gives each gray level its own colour from a table.

**Our own implementations.** We wrote RGB-to-gray, RGB-to-HSV, histogram equalization, a heat colour map and K-Means with NumPy only. Automated tests compare them with OpenCV.

## Classical Detection and Tracking (Part 2A)

The classical pipeline works in five steps ([@fig:pipeline]):

1. **Prepare:** the frame is smoothed with a 5 × 5 Gaussian filter and converted to HSV.
2. **Select the colour:** `cv2.inRange` keeps the pixels inside the hue range of each colour and above its minimum saturation and value ([@tab:hsv]). Red needs two ranges. Together, the ranges cover the whole colour wheel without gaps.
3. **Clean the mask:** opening removes specks and closing fills holes (5 × 5 ellipse).
4. **Find the objects:** outlines are extracted, and regions smaller than 500 pixels are ignored. The centre comes from the image moments: cx = M10/M00 and cy = M01/M00.
5. **Name the shape:** `approxPolyDP` simplifies the outline with a tolerance of 4 % of the perimeter. Three corners mean a triangle. Four corners mean a square or a rectangle, depending on the side lengths. Many corners with a circularity 4πA/P² above 0.8 mean a circle.

Each object gets a label such as "Red Circle", and the objects of each colour are counted.

TAB tab:hsv | Default hue ranges (OpenCV units, degrees ÷ 2) and minimum S and V (0–255).

| Colour | Hue | S_min | V_min | Colour | Hue | S_min | V_min |
|---|---|---|---|---|---|---|---|
| red | 0–9, 170–179 | 100 | 70 | cyan | 86–94 | 90 | 60 |
| orange | 10–21 | 100 | 100 | blue | 95–128 | 100 | 50 |
| yellow | 22–34 | 90 | 100 | purple | 129–160 | 60 | 50 |
| green | 35–85 | 70 | 50 | pink | 161–169 | 60 | 80 |

FIG fig:pipeline | ../../outputs/part2/08_classical_pipeline.png | 92 | The classical pipeline on a noisy scene: input, hue channel, red mask from two hue ranges, opening, closing, contours with centroids, and final labels and counts.

**Adaptive thresholds.** Fixed limits fail when the whole scene becomes dark. The adaptive option therefore calculates the limits from each frame. P90(V) is the 90th percentile of the brightness, and Otsu(S) is Otsu's threshold of the saturation channel. We chose the factors on separate scenes that were not used for testing:

EQ V_min = clip(0.25 × P90(V), 20, 100),     S_min = clip(0.6 × Otsu(S), 40, 110) | 2

**Clutter filter.** Real objects are usually solid and smooth, while background clutter is ragged and textured. We keep a region only if it passes two tests. Its solidity (area ÷ area of its convex hull) must be at least 0.75. Its texture (mean absolute Laplacian of the blurred image) must be at most 0.8 + 0.06σ. Here σ is the noise level of the frame, estimated with Immerkær's method [21], so that objects in noisy images are not rejected by mistake.

**Tracking.** Tracking gives each object an identity number (ID) and keeps it from frame to frame. Our first version, the centroid tracker, matches each detection to the nearest object of the same colour within 80 pixels. Our improved version uses a Kalman filter that stores the position and speed of each object, [cx, cy, vx, vy]:

EQ x′ = F x,  P′ = F P Fᵀ + Q;    K = P′Hᵀ(H P′Hᵀ + R)⁻¹,  x = x′ + K(z − H x′) | 3

In every frame, the filter predicts the new position of each object. The predictions are then matched to the detections so that the total distance is as small as possible (Jonker–Volgenant solver, a fast form of the Hungarian algorithm). Two objects can be matched only if they have the same colour and are close enough: 80 pixels, plus 10 for every missed frame. If an object is hidden, its predicted position is used for up to 15 frames, so it can keep its ID.

YOLO detections can also be tracked with ByteTrack [19]. It may use boxes with a confidence as low as 0.1, but only for objects that were already seen clearly.

**Counting.** A line counter counts an object when it moves from one side of a line AB to the other. The side is given by the sign of the cross product (B − A) × (P − A), where P is the centre of the object. Each object is counted once per direction.

## Deep-Learning Detection (Part 2B)

YOLO11n has about 2.6 million parameters. We run it on the CPU with an input size of 640 and a minimum confidence of 0.35. For each object it returns a class, a confidence and a box.

To find the colour, we take the central 60 % of the box, because the corners usually show the background. We resize it to 40 × 40 pixels and convert it to CIELAB. Our own K-Means (k = 3, k-means++ start, best of three attempts) then groups the pixels into three colours, and the largest group gives the colour of the object. There is one exception: if the largest group is white, gray or black and a coloured group holds at least 25 % of the pixels, we use the coloured group. The colour is named with the HSV ranges or with the nearest CIELAB reference colour. The result is a label such as "Blue Bus".

The COCO model does not know our simple test shapes. We therefore **fine-tuned** YOLO11n on 400 generated training scenes and 80 validation scenes, for 25 epochs at 416 pixels on the CPU. None of these scenes were used for testing. The colour still comes from K-Means.

## Evaluation Design (Part 3)

**Test scenes.** Each generated scene (640 × 480) contains 4–7 shapes in six colours on a gradient background. Every object has a slightly different colour and shading. The program saves the true box, colour and shape of each object, so we know the correct answer. Seven conditions are applied to the scenes ([@tab:conditions], [@fig:conditions]).

TAB tab:conditions | Simulated test conditions.

| Condition | Simulation | Condition | Simulation |
|---|---|---|---|
| normal | unchanged | colour cast | blue × 0.75, red × 1.3 |
| low light | brightness × 0.3, noise σ = 5 | noise | Gaussian noise, σ = 25 |
| bright light | × 1.5 + 50 (saturating) | cluttered | 60 lines and 25 blobs of colour |
| shadow | soft region darkened to 45 % | | |

FIG fig:conditions | ../../outputs/part3/15_condition_examples.png | 85 | The seven test conditions applied to the same synthetic scene.

**Methods.** We compared six methods:

- **RGB:** a simple baseline that accepts colours within ± 60 of the centre of each colour's range.
- **HSV:** our classical pipeline with fixed thresholds.
- **HSV + enhancement:** the same pipeline after Gray-World and CLAHE.
- **HSV improved:** the same pipeline with adaptive thresholds and the clutter filter.
- **YOLO (COCO):** YOLO11n with its original weights, judged on box and colour only.
- **YOLO fine-tuned:** YOLO11n trained on our shapes.

**Accuracy.** A detection is correct if its box overlaps the true box well (IoU of at least 0.5) and its colour is right. Precision (P) is the share of detections that are correct. Recall (R) is the share of real objects that are found. The F1 score, 2PR / (P + R), combines both. Each test uses 40 scenes per condition and is repeated on three different test sets. We report the mean ± standard deviation.

**Tracking and speed.** Tracking was tested on five generated videos of 120 frames. Six balls move in each video, and a bar hides them for a short time. We use MOTA = 1 − (misses + false positives + identity switches) / true objects, where 1 is perfect. An identity switch means that an object received a new ID by mistake. Speed is the mean of five timings on 640 × 480 frames.

## Graphical Interface (Part 4)

The Streamlit application ([@fig:gui]) has seven pages: Home, Colour Spaces, Enhancement, Colour Detection, YOLO Detection, Comparison and About. In the sidebar, the user chooses the input (sample image, upload, webcam or video) and a simulated lighting condition. The detection pages show the results in tables, the time of each step and the colour masks. They also support video and live webcam tracking with motion trails and the line counter. Results can be downloaded as CSV and MP4 files, and detection settings can be saved and loaded. If a file is damaged or no camera is found, the user sees a clear message instead of an error.

# Results and Discussion

## Colour Processing

Equalizing R, G and B separately shifted the hue by about 60° on average, which changed the colours clearly. Equalizing only V shifted it by about 0.1° ([@fig:equal]). The median filter removed almost all salt-and-pepper noise, and Gray-World removed an artificial warm tint.

Our own implementations agreed with OpenCV on every pixel within ±1 gray level, and our K-Means found the same groups as `cv2.kmeans` ([@tab:scratch]). OpenCV is faster because it is compiled C++ code that processes several pixels at once, while NumPy creates temporary arrays at every step.

FIG fig:equal | ../../outputs/part1/03_equalization.png | 72 | Equalizing R, G and B separately changes the colours (mean hue shift about 60°); equalizing only V keeps them (about 0.1°).

TAB tab:scratch | From-scratch NumPy implementations against OpenCV (640 × 480 image).

| Operation | NumPy (ms) | OpenCV (ms) | Agreement with OpenCV |
|---|---|---|---|
| RGB → grayscale | ≈ 1.5 | ≈ 0.03 | 100 % of pixels |
| RGB → HSV | ≈ 26 | ≈ 0.05 | 100 % within ±1 |
| Histogram equalization | ≈ 0.9 | ≈ 0.25 | identical |
| K-Means (1600 pixels, k = 3) | ≈ 4–5 | ≈ 0.7 | same clusters |

## Detection Examples

On a generated scene, the classical pipeline found all nine objects with the correct colour and shape ([@fig:pipeline]). On a real photograph of fruit, it found the coloured regions, but shape names such as "Yellow Pentagon" had no meaning ([@fig:classical]). The shape rules are made for flat geometric shapes, not for fruit.

YOLO11n with K-Means gave useful labels on real photographs, such as "Blue Bus" and "Orange Orange", with boxes that fit well ([@fig:yolo]). It also made typical mistakes. It called a red circle "Red Frisbee", because a frisbee is the closest class it knows. It missed several of the simple shapes, and it called a lemon "Yellow Orange", which is the right colour but the wrong fruit.

FIG fig:classical | ../../outputs/part2/10_classical_detection.png | 85 | Classical detection with colour masks, labels and counts on a synthetic scene (top) and a real photograph of fruit (bottom).

FIG fig:yolo | ../../outputs/part2/12_yolo_colour.png | 92 | YOLO11n (COCO) with the dominant colour from K-Means on real photographs and a synthetic scene.

## Accuracy under Different Conditions

[@tab:f1] and [@fig:f1] show the F1 score of each method in each condition. The standard deviation was at most 0.05, so differences larger than this are unlikely to be due to chance.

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

**HSV against RGB.** RGB scored 0.00 in both low and bright light. [@fig:hsvrgb] shows why. When an orange object is dimmed to 0.2× its brightness, all RGB values change, but its hue stays at 34°. HSV finds the whole object from 0.5× to 1.2× brightness, and RGB only from 0.9× to 1.1×. HSV also has a limit. Above 1.1×, the red channel reaches its maximum of 255, and the hue moves towards yellow (60° at 2×). This is why HSV scored 0.86 and not 1.00 in bright light. The most common colour mistake of all HSV methods was orange reported as yellow, because orange has the narrowest hue range.

FIG fig:hsvrgb | ../../outputs/part3/16_hsv_vs_rgb_brightness.png | 92 | RGB and HSV values of an orange object as brightness changes, and the brightness range in which each threshold detects it.

**Improvements.** Each improvement solved the problem it was made for. Adaptive thresholds raised the F1 in low light from 0.32 to 1.00. White balance with CLAHE raised it from 0.68 to 0.96 under a colour cast. The clutter filter raised it from 0.36 to 0.67 on busy backgrounds, because precision rose from 0.23 to 0.64.

**YOLO.** The COCO model scored 0.56 on normal scenes. Its detections were almost always right (precision 0.98), but it found only 39 % of the objects, because our shapes are not COCO classes. Under noise and clutter it scored almost zero. After fine-tuning, YOLO reached 1.00 on normal and cluttered scenes, because it recognises shape and not only colour. In low light it scored only 0.57. It still found every object, but 43 % of the dark colours were named wrongly ([@tab:naming]). In bright light it scored 0.88, which is about the same as HSV (0.86).

## Ablation Study and Colour Naming

An ablation study removes or adds one step at a time to see how much that step matters ([@tab:ablation]). Without the blur, the F1 under noise fell from 1.00 to 0.70. With a smaller area filter of 50 pixels, the F1 on cluttered scenes fell to 0.05, so the area filter is the most important step against clutter. Using all three improvements together was not the best choice everywhere (shadow 0.83, clutter 0.57). CLAHE makes texture and noise stronger, and the clutter filter then rejects some real objects. The best combination therefore depends on the condition.

TAB tab:ablation | Ablation study: effect of removing or adding one step (F1, one run of 40 scenes per condition).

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

[@tab:naming] tests colour naming alone, using the true box of each object. In low light, CIELAB was much better (94 % against 57 %), because the hue of dark pixels is not reliable. In bright light it was worse (59 % against 86 %), because pale colours are close to its white and gray references.

TAB tab:naming | Colour naming accuracy given the true box (% correct).

| Method | normal | low | bright | shadow | cast | noise | clutter |
|---|---|---|---|---|---|---|---|
| HSV hue rules | **100** | 57 | **86** | **93** | 75 | **98** | **100** |
| CIELAB distance | 87 | **94** | 59 | 90 | **81** | 87 | 91 |

## Tracking and Counting

**Kalman filter.** The Kalman tracker reduced identity switches from 30 to 13 ([@tab:tracking]). MOTA stayed at 0.87, because both trackers use the same detections and therefore have the same misses and false positives. Detecting objects only on every second frame almost doubled the speed and cost only 0.02 MOTA.

**YOLO.** With the Kalman tracker, the fine-tuned YOLO reached the same MOTA (0.87). It made far fewer false detections, but it missed more partly hidden balls, because it was trained only on fully visible shapes. ByteTrack gave the highest MOTA (0.89), since its low-confidence boxes reduced the misses from 351 to 266. However, it also had the most identity switches (35).

**Counting.** Counting depends on stable IDs. We placed the counting line near the bar that hides the balls. Of 28 crossings, the Kalman tracker counted 21, the centroid tracker 7 and ByteTrack only 1, because balls usually received a new ID after they were hidden.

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

**Speed.** The classical pipeline was about six times faster than YOLO11n at 640 pixels ([@tab:speed]). YOLO became faster with a smaller input of 320 pixels (66 FPS) or when it ran on every second frame (40 FPS). ONNX Runtime was slower than PyTorch on this CPU. The network itself takes about 85 % of YOLO's time (44 ms), and our colour step adds about 1 ms per box. A faster computer will give higher numbers, but the ratio should be similar.

TAB tab:speed | Processing speed on the CPU (640 × 480 frames, mean of five timings).

| Method | ms / frame | FPS | Method | ms / frame | FPS |
|---|---|---|---|---|---|
| Classical, 6 colours | 6.6 | 152 | YOLO11n 320 + K-Means | 15.1 | 66 |
| + Kalman tracking, drawing | 7.6 | 132 | YOLO11n 640, every 2nd frame | 25.2 | 40 |
| Classical improved | 10.8 | 92 | YOLO11n 640 + K-Means | 40.2 | 25 |
| Classical + enhancement | 21.3 | 47 | YOLO11n 640, ONNX Runtime | 47.5 | 21 |

**Noise.** We switched off the blur of the detector and tested different filters before detection. The median filter kept the F1 at 0.99 or higher at every noise level we tested. The bilateral filter failed on strong noise (F1 = 0.00 at 40 % salt-and-pepper noise), because it keeps pixels that are very different from their neighbours.

**Real photographs.** On three real photographs, adaptive thresholds kept 52 % of the objects in low light, while fixed thresholds kept none. Enhancement kept 92 % under a colour cast, against 21 % without it. YOLO kept 92–100 % of its boxes in bright light, shadow and colour cast, and 58–67 % in low light and noise, but the colour name often changed.

We also labelled one photograph by hand (7 objects). HSV reached an F1 of 0.62, YOLO 0.55 and HSV with adaptive thresholds 0.40. The boxes of YOLO fitted the objects better (mean IoU 0.89 against 0.73). One photograph is too few for a firm conclusion.

## Model Upgrade: YOLOv8n to YOLO11n

We first used YOLOv8n and later upgraded to YOLO11n [13]. We tested both on the same scenes and fine-tuned them in the same way ([@fig:upgrade], [@tab:upgrade]). YOLO11n has 17 % fewer parameters and runs at the same speed. Its COCO model finds many more of our shapes (mean F1 0.07 → 0.26) and 12 objects instead of 8 on the three real photographs.

After fine-tuning, both models have the same F1 (0.87). Both find almost every object, so the remaining errors come from the colour naming, which is the same for both. The biggest gain is in tracking: YOLO11n missed far fewer partly hidden balls (967 → 351), and MOTA rose from 0.68 to 0.87.

FIG fig:upgrade | ../../outputs/part3/28_yolo_upgrade.png | 92 | F1 of YOLOv8n and YOLO11n, pre-trained (COCO) and fine-tuned, on the same scenes.

TAB tab:upgrade | YOLOv8n against YOLO11n (one run; speed at 640 px for COCO and 416 px for fine-tuned models; MOTA with the Kalman tracker).

| Model | Parameters | ms / frame | Mean F1 | Real-photo objects | Tracking MOTA |
|---|---|---|---|---|---|
| YOLOv8n (COCO) | 3.16 M | 43.3 | 0.07 | 8 | – |
| **YOLO11n (COCO)** | **2.62 M** | 43.0 | **0.26** | **12** | – |
| YOLOv8n fine-tuned | 3.14 M | 41.2 | 0.87 | – | 0.68 |
| **YOLO11n fine-tuned** | **2.61 M** | **37.4** | 0.87 | – | **0.87** |

## Discussion

Each approach is strong where the other is weak ([@tab:summary]). The classical pipeline is fast, needs no training and is easy to explain. With the right improvement for each condition it is also very accurate. Its weak points are busy backgrounds and shape names that have no meaning for real objects. The deep-learning pipeline knows what an object is, is not confused by a background of the same colour and gives boxes that fit well. However, it knows only the classes it was trained on, misses partly hidden objects and is about six times slower on a CPU.

A practical system should therefore combine both. YOLO, trained on the real target objects, finds them. Their colour is named after white balance, with CIELAB in dark scenes. A Kalman tracker keeps their IDs, and YOLO runs only on every second frame to save time.

TAB tab:summary | Which method to use when.

| Criterion | Better method | Criterion | Better method |
|---|---|---|---|
| Speed | Classical (≈ 6× faster) | Cluttered background | Fine-tuned YOLO (1.00) |
| Low light | HSV + adaptive (1.00) | Colour names in the dark | CIELAB (94 %) |
| Colour cast | HSV + enhancement (0.96) | Keeping identities | Kalman tracker |
| No training, explainable | Classical | Object categories | YOLO only |

FIG fig:gui | gui_grid.jpg | 72 | The Streamlit interface: Home, Colour Detection, YOLO Detection and Comparison pages (taken on a busy laptop, so the times are higher than in the speed table).

# Conclusion and Future Work

In this project we built a classical system and a deep-learning system that detect and track objects by colour, and we compared them on the same tests. Both run on a normal CPU without a graphics card. The main results are:

- **HSV is much better than RGB when the light changes.** In bright light, HSV scored 0.86 and RGB 0.00.
- **Each improvement fixed one measured problem:** adaptive thresholds for low light (0.32 → 1.00), white balance with CLAHE for colour casts (0.68 → 0.96), the clutter filter for busy backgrounds (0.36 → 0.67) and the Kalman tracker for identity switches (30 → 13). They must be chosen for the condition, because using all of them together is not always best.
- **Fine-tuned YOLO is the best choice on busy backgrounds** (1.00). YOLO11n is 17 % smaller than YOLOv8n and tracks partly hidden objects much better.
- **The classical pipeline is the fastest**, with about 150 frames per second on our test CPU.

In Part 1 we also showed that equalization should be applied to brightness only, and that our own code matches OpenCV within ±1. Every function can be used in the Streamlit application.

**Limitations.** Most results come from generated scenes, and only one real photograph was labelled by hand. The fine-tuned YOLO was trained and tested on the same kind of scenes, so its scores are probably higher than they would be on real objects. We chose the colour limits by hand, and the lighting changes were simulated.

**Future work.** The next steps are to label at least 50 real photographs and train YOLO on them, to choose the enhancement steps automatically for each frame, and to learn the colour limits from data. YOLO could be made faster with OpenVINO or quantisation. Appearance features, as in DeepSORT, could help to recognise objects that were hidden for a long time.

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

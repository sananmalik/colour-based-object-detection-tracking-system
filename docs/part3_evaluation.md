# Part 3: Comparison and Evaluation

Code: `evaluation.py` (the experiments) and `run_part3_demo.py` (tables and charts).
Output: `outputs/part3/`, which holds the CSV files, `results_table.md` and figures 15–28.

> The accuracy numbers are the same on every computer, because the test set is seeded. The speed numbers (Tables 5, 6, 11 and 12) depend on the computer: they were measured on an Intel Xeon CPU at 2.3 GHz and were not measured again when the accuracy tables were last updated. To get your own, run `python run_part3_demo.py` and copy `outputs/part3/results_table.md` into the report.

---

## 1. How we evaluated (methodology)

### Test set with ground truth
We generate **40 random synthetic scenes** for each condition (about 230 objects), and repeat this on 3 independent test sets:
- 4–7 shapes per scene (circle, square, rectangle, triangle) in 6 colours (red, orange, yellow, green, blue, purple; the detector also has presets for cyan and pink, which the scenes do not contain)
- each object gets its **own random colour variation** (hue ± 4, saturation × 0.75–1.0, brightness × 0.8–1.0), vertical shading, and a gradient background

The generator also records the **true box, colour and shape** of every object, so we can measure accuracy exactly. A fixed random seed means every run gives the same scenes.

### Conditions (`15_condition_examples.png`)

| Condition | How it is simulated |
|---|---|
| normal | unchanged |
| low light | brightness × 0.3, plus sensor noise (σ = 5) |
| bright light | ×1.5 + 50, which saturates (clips) bright colours |
| shadow | a soft-edged region darkened to 45 % |
| colour cast | warm indoor light: B × 0.75, R × 1.3 |
| noise | Gaussian noise, σ = 25 |
| cluttered background | textured background with 60 random coloured lines and 25 random coloured blobs |

### Methods compared

| Method | What it does |
|---|---|
| **RGB threshold** | Baseline: the centre of each colour's HSV range, converted to BGR, ± 60 in each of B, G and R |
| **HSV threshold** | Our classical method from Part 2A |
| **HSV + enhancement** | Gray-World white balance, then CLAHE on L (from Part 1), then HSV detection |
| **HSV improved** | HSV threshold with **adaptive S/V thresholds** and the **clutter filter** (both explained below) |
| **YOLO11n + K-Means** | Our deep-learning method from Part 2B (pre-trained on COCO) |
| **YOLO11n fine-tuned** | The same network after **transfer learning** on 400 synthetic shape scenes (`train_custom_yolo.py`) |

**Fairer YOLO test.** The COCO model cannot know the class "triangle", so for it we score the box and colour only and ignore the class name. The fine-tuned model was trained on scenes made by the same generator but with **different random seeds** (training seeds 20000+, validation 30000+, test 100+), so no test image was seen during training. It is still the same *kind* of image, which favours it (see Limitations).

**Fairer colour test.** An earlier version drew every object in exactly the colour the detectors were tuned for, and gave the RGB baseline those exact colours. That flattered the RGB baseline (F1 = 1.00 on normal scenes). Now the objects vary in colour, and the RGB baseline gets the same prior knowledge as the HSV detector: only the colour ranges.

**Repeated runs.** Every accuracy experiment is run **3 times on 3 independent test sets** (seeds 100, 1100, 2100; 40 scenes per condition each). Tables show **mean ± standard deviation**, so we can see whether a difference is larger than the run-to-run variation.

### The two classical improvements
- **Adaptive thresholds** (`adaptive_sv`): instead of the fixed `S_min` and `V_min` of each colour (S 60–100, V 50–100 in `config.py`), they are computed from each frame: `V_min = clip(0.25 × 90th percentile of V, 20, 100)` and `S_min = clip(0.6 × Otsu threshold of S, 40, 110)`. A dark frame therefore gets a lower `V_min`. The factors 0.25 and 0.6 were chosen by a grid search on separate tuning scenes, not on the test set.
- **Clutter filter** (`filter_clutter`): a real object is a solid, smooth region; clutter is ragged and textured. Each detection is rejected if its **solidity** (area ÷ convex-hull area) is below 0.75 or its **texture** (mean |Laplacian| after a 9×9 Gaussian blur) is above `0.8 + 0.06 × σ_noise`, where σ_noise is estimated from the frame (Immerkær's method), so that noisy frames are not rejected as "textured".

### Metric
A detection is a **true positive (TP)** if it overlaps a real object with **IoU ≥ 0.5** *and* has the **correct colour**. Otherwise it is a **false positive (FP)**. A missed object is a **false negative (FN)**.
- **Precision** = TP / (TP + FP): "of what we detected, how much was right?"
- **Recall** = TP / (TP + FN): "of the real objects, how many did we find?"
- **F1** = 2PR / (P + R): one number that balances the two.

**IoU (Intersection over Union)** = overlap area ÷ combined area of the two boxes.

## 2. Results

All tables are copied from `outputs/part3/results_table.md` (full run).

### Table 1: F1 score by condition, mean ± std over 3 runs (`17_f1_by_condition.png`)

| Condition | RGB | HSV | HSV + enh. | HSV improved | YOLO COCO | YOLO fine-tuned |
|---|---|---|---|---|---|---|
| normal | 0.82 ± 0.01 | **1.00** ± 0.00 | **1.00** ± 0.00 | 0.97 ± 0.01 | 0.56 ± 0.02 | **1.00** ± 0.00 |
| low light | 0.00 ± 0.00 | 0.32 ± 0.01 | 0.68 ± 0.01 | **1.00** ± 0.00 | 0.04 ± 0.02 | 0.57 ± 0.02 |
| bright light | 0.00 ± 0.00 | 0.86 ± 0.02 | 0.84 ± 0.01 | 0.86 ± 0.01 | 0.49 ± 0.01 | **0.88** ± 0.02 |
| shadow | 0.37 ± 0.03 | 0.96 ± 0.01 | 0.95 ± 0.01 | **0.97** ± 0.01 | 0.49 ± 0.03 | 0.94 ± 0.01 |
| colour cast | 0.60 ± 0.03 | 0.68 ± 0.04 | **0.96** ± 0.01 | 0.63 ± 0.02 | 0.26 ± 0.00 | 0.71 ± 0.05 |
| noise | 0.83 ± 0.01 | **1.00** ± 0.00 | 0.88 ± 0.01 | 0.96 ± 0.01 | 0.03 ± 0.01 | 0.97 ± 0.01 |
| cluttered background | 0.30 ± 0.01 | 0.36 ± 0.01 | 0.34 ± 0.00 | 0.67 ± 0.02 | 0.01 ± 0.00 | **1.00** ± 0.00 |

The standard deviations are 0.00–0.05, so differences larger than about 0.05 are real and not chance. In bright light the best three methods (0.86–0.88) are therefore equally good.

### Table 2: Colour confusion (`21_colour_confusion.png`)
For every object found at the right place (IoU ≥ 0.5), the matrix shows which colour the method reported, pooled over all conditions. The most frequent errors:

| Method | Most common confusions (count) |
|---|---|
| RGB threshold | red → orange (186), orange → yellow (152), orange → red (23) |
| HSV threshold | orange → yellow (81), yellow → orange (49), orange → red (27) |
| HSV improved | orange → yellow (81), orange → red (27), yellow → orange (14) |
| HSV + enhancement | orange → yellow (87), orange → red (43) |
| YOLO11n fine-tuned (K-Means + HSV names) | orange → brown (141), purple → pink (97), purple → black (94), orange → yellow (81) |

Orange is the narrowest hue band (10–21), so it is confused most. Bright light clips at 255 and moves orange's hue from about 14 to 28 (yellow). In RGB, red and orange are close neighbours, so the ± 60 box of one catches the other. The fine-tuned YOLO model finds many more objects in dark and warm scenes, so its K-Means colour is named from dark or tinted pixels; this is where "brown", "pink" and "black" come from, and why CIELAB naming was added.

### Table 3: Ablation study, F1 (`22_ablation.png`)
We remove or add one step at a time from the HSV pipeline:

| Variant | normal | low light | bright | shadow | cast | noise | clutter |
|---|---|---|---|---|---|---|---|
| Full HSV pipeline (baseline) | 1.00 | 0.32 | 0.84 | 0.96 | 0.68 | 1.00 | 0.37 |
| No Gaussian blur | 1.00 | 0.13 | 0.84 | 0.96 | 0.68 | 0.70 | 0.35 |
| No morphology | 1.00 | 0.35 | 0.85 | 0.96 | 0.64 | 1.00 | 0.28 |
| Small area filter (50 px) | 1.00 | 0.30 | 0.84 | 0.96 | 0.67 | 0.98 | 0.05 |
| + enhancement | 1.00 | 0.69 | 0.83 | 0.95 | **0.96** | 0.86 | 0.34 |
| + adaptive S/V | 1.00 | **1.00** | 0.85 | **1.00** | 0.67 | 1.00 | 0.33 |
| + clutter filter | 1.00 | 0.29 | 0.84 | 0.95 | 0.65 | 0.99 | **0.70** |
| + adaptive + clutter | 0.97 | 1.00 | 0.84 | 0.96 | 0.64 | 0.97 | **0.70** |
| + all three | 0.93 | 0.99 | 0.84 | 0.83 | 0.92 | 0.93 | 0.57 |

- **Blur** matters in low light and noise (removing it loses 0.19 and 0.30).
- **The area filter** is the most important step against clutter: with a 50 px minimum, F1 falls to 0.05.
- **Each improvement fixes one condition.** Adaptive thresholds fix low light; the clutter filter doubles clutter F1; enhancement fixes the colour cast. **Combining all three is not best everywhere**: enhancement raises noise and texture, which makes the clutter filter reject some real objects (normal 0.93, shadow 0.83, clutter 0.57). There is no single best pipeline; the step should be chosen for the condition.

### Table 4: Colour naming, % correct given the true box (`24_colour_naming.png`)

| Condition | HSV rules | CIELAB distance |
|---|---|---|
| normal | **100** | 87 |
| low light | 57 | **94** |
| bright light | **86** | 59 |
| shadow | **93** | 90 |
| colour cast | 75 | **81** |
| noise | **98** | 87 |
| cluttered background | **100** | 91 |

CIELAB naming (nearest colour prototype, with brightness given low weight and dark colours re-scaled) is much better in **low light** (57 % → 94 %), where the hue of dark pixels becomes unreliable. It is also a little better under a colour cast (75 % → 81 %). On the other conditions it is **worse** than the HSV rules: with the colour variation, a less saturated orange or purple is often closer to the "brown" or "pink" prototype than to its own. The HSV rules only look at hue, so a paler colour keeps its name. CIELAB naming is therefore best used for dark scenes, and its prototypes would need tuning on real data.

### Table 5: Tracking on synthetic videos with an occluder (`23_tracking.png`)
5 videos × 120 frames, 6 balls each, and a grey bar that hides balls as they pass behind it. Metrics are the CLEAR-MOT metrics: **MOTA = 1 − (missed + false positives + ID switches) / ground-truth objects**.

| Method | MOTA | ID switches | missed | false pos. | FPS |
|---|---|---|---|---|---|
| Centroid tracker (original) | 0.87 | 30 | 136 | 251 | 227 |
| **Kalman tracker** | 0.87 | **13** | 136 | 251 | 209 |
| Kalman, detect every 2nd frame | 0.85 | 20 | 141 | 322 | 423 |
| Kalman, detect every 3rd frame | 0.81 | 21 | 167 | 419 | **468** |
| YOLO fine-tuned + ByteTrack | **0.89** | 35 | 266 | **37** | 28 |
| YOLO fine-tuned + Kalman | 0.87 | 28 | 351 | 41 | 31 |
| YOLO fine-tuned + Kalman, every 2nd | 0.88 | 29 | 258 | 102 | 59 |

- The **Kalman filter less than halves the identity switches** (30 → 13). MOTA is the same because both use the same detections, and misses and false positives dominate MOTA.
- **Detecting every 2nd frame** almost doubles the speed for a loss of 0.02 MOTA.
- **YOLO11n now tracks as well as the classical pipeline** (MOTA 0.87–0.89; with YOLOv8n it was 0.66–0.70). It has very few false positives, but it still **misses balls that are partly hidden** by the bar (266–351 misses against 136), because it was trained only on fully visible shapes. Colour thresholding still finds the visible half.
- **ByteTrack gives the highest MOTA (0.89).** A partly hidden ball gets a low confidence score, and ByteTrack's second matching round uses exactly those boxes (down to confidence 0.1), but only for balls it has already seen clearly. This cuts the misses from 351 to 266 without adding false positives (37 against 41). It has more identity switches (35), so the Kalman tracker is still better when IDs matter.
- With the Kalman tracker, running YOLO every 2nd frame raises MOTA slightly (0.87 → 0.88): the prediction fills some frames where YOLO missed a half-hidden ball (misses 351 → 258), at the cost of more false positives (41 → 102).

### Table 6: Speed on CPU, 640×480 frames, mean of 5 timings (`18_fps_chart.png`)

| Method | ms / frame | FPS |
|---|---|---|
| Classical: 1 colour | 2.5 | 400 |
| Classical: 6 colours | 6.6 | 152 |
| Classical: 6 colours + Kalman tracking + drawing | 7.6 | 132 |
| Classical improved (adaptive + clutter filter) | 10.8 | 92 |
| Classical + enhancement | 21.3 | 47 |
| YOLO11n 320 + K-Means | 15.1 | 66 |
| YOLO11n 640 + K-Means | 40.2 | 25 |
| YOLO11n 640 ONNX Runtime + K-Means | 47.5 | 21 |
| YOLO11n 640 + K-Means, every 2nd frame | 25.2 | 40 |

These timings were made on a cloud CPU (Intel Xeon, 2.3 GHz, 4 cores). On a faster laptop all numbers go up, but the ratio stays about the same: the classical pipeline is about 6× faster than YOLO11n at 640 px.

**ONNX Runtime was slower than PyTorch on our CPU** (47.5 against 40.2 ms). Recent PyTorch builds are already well optimised for CPUs, and our ONNX export uses a fixed 640×640 input, while PyTorch pads only to 640×480. ONNX may still help on other CPUs or with OpenVINO, so the option stays in the app. Running YOLO every 2nd frame is the speed-up that actually works here.

### Table 7: Hand-labelled real photo
`fruits.jpg` was labelled by hand with `annotate.py` (7 objects).

| Method | Precision | Recall | F1 | Mean IoU |
|---|---|---|---|---|
| HSV threshold | 0.67 | 0.57 | **0.62** | 0.73 |
| HSV + enhancement | 0.29 | 0.29 | 0.29 | 0.80 |
| HSV adaptive | 0.38 | 0.43 | 0.40 | 0.71 |
| YOLO11n + K-Means | 0.75 | 0.43 | 0.55 | **0.89** |
| YOLO11n + K-Means (LAB naming) | 0.50 | 0.29 | 0.36 | **0.89** |

**Mean IoU** is the average overlap of the objects that were found. YOLO's boxes fit much more tightly (0.89), because colour masks also include shadows and neighbouring objects of the same colour. `27_real_confusion.png` shows true against predicted colour, with a "missed" column for objects that were not found.

**One photo with 7 objects is far too small to draw conclusions.** The table shows that the pipeline works on real labels. Label 20–30 photos with `annotate.py` (see the README) and rerun to get meaningful numbers.

### Table 8: Robustness on real photos (`20_real_photo_robustness.png`)
Each method's result on the normal photo is its reference; we measure how much of it survives each condition (bus.jpg, zidane.jpg, fruits.jpg).

| Condition | HSV | HSV + enh. | HSV adaptive | YOLO (HSV names) | YOLO (LAB names) |
|---|---|---|---|---|---|
| low light: kept / same colour | 0 % / – | 8 % / 100 % | 52 % / 100 % | **67 %** / 50 % | **67 %** / 62 % |
| bright light | 42 % / 100 % | 67 % / 88 % | 69 % / 100 % | **92 %** / 36 % | **92 %** / 27 % |
| shadow | 89 % / 100 % | 92 % / 100 % | 93 % / 100 % | **100 %** / 92 % | **100 %** / 75 % |
| colour cast | 21 % / 100 % | 92 % / 100 % | 14 % / 75 % | **100 %** / 42 % | **100 %** / 50 % |
| noise | 58 % / 100 % | 58 % / 100 % | 55 % / 100 % | 58 % / 71 % | 58 % / 57 % |

### Table 9: Noise robustness, which filter to use before detection (`25_noise_filters.png`)
20 scenes per noise level. The detector's own 5×5 blur is switched **off**, so the filter applied before detection is the only smoothing.

| Noise | No filter | Gaussian 5×5 | Median 5×5 | Bilateral (d = 9) |
|---|---|---|---|---|
| Gaussian, σ = 10 | 0.96 | **1.00** | **1.00** | **1.00** |
| Gaussian, σ = 25 | 0.74 | **1.00** | **1.00** | **1.00** |
| Gaussian, σ = 40 | 0.34 | **1.00** | **1.00** | 0.93 |
| Gaussian, σ = 60 | 0.02 | 0.98 | **0.99** | 0.48 |
| Salt-and-pepper, 5 % | **1.00** | **1.00** | **1.00** | **1.00** |
| Salt-and-pepper, 20 % | 0.25 | **1.00** | **1.00** | 0.25 |
| Salt-and-pepper, 40 % | 0.00 | **1.00** | **1.00** | 0.00 |
| Salt-and-pepper, 60 % | 0.00 | 0.47 | **1.00** | 0.00 |

- **The median filter is the safest choice**: it keeps F1 ≥ 0.99 for every noise type and level. On salt-and-pepper noise its PSNR is far higher (30.3 dB against 15.9 dB for Gaussian at 40 %; Table 10 in `results_table.md`).
- **Gaussian blur is enough for Gaussian noise** and is the fastest filter (about 1.0 ms against 1.4 ms for median).
- **The bilateral filter fails on strong noise.** It only averages pixels of *similar* colour, so a noise pixel that is very different from its neighbours is kept. On salt-and-pepper noise it changes almost nothing (F1 = 0.00 at 40 %). It also takes about 5 ms per image.
- **Weak salt-and-pepper noise (5 %) does no harm even without a filter**: black and white pixels have low saturation, so they fail the `S_min` threshold, and morphological opening removes what is left.

### Table 10: Line-crossing counter (`counting.py`)
The same 5 tracking videos as Table 5. A vertical line is placed at 25 % of the width (open space) or at 50 % (often close to or behind the grey bar). The true count comes from the generator's true ball positions, also while a ball is hidden.

| Method | Line at 25 %: counted / true | Line at 50 %: counted / true |
|---|---|---|
| Centroid tracker (original) | 22 / 25 | 7 / 28 |
| **Kalman tracker** | 22 / 25 | **21 / 28** |
| Kalman, detect every 2nd frame | **23 / 25** | **21 / 28** |
| Kalman, detect every 3rd frame | **23 / 25** | 18 / 28 |
| YOLO fine-tuned + ByteTrack | 22 / 25 | 1 / 28 |
| YOLO fine-tuned + Kalman | 22 / 25 | 9 / 28 |
| YOLO fine-tuned + Kalman, every 2nd | 22 / 25 | 15 / 28 |

- In open space all trackers count **88–92 %** of the crossings. We did not analyse every missed crossing one by one.
- **Behind the bar, only trackers that keep identities through occlusion can count.** A ball disappears on one side of the bar and reappears on the other. If it keeps its ID, the change of side is seen and counted (Kalman: 21 of 28). If it gets a new ID, nothing is counted (centroid: 7 of 28).
- YOLO misses the partly hidden balls (Table 5), so it counts poorly at 50 %. ByteTrack has the highest MOTA but counts only 1 of 28 here: a ball that comes out from behind the bar usually gets a new ID, and MOTA hardly notices that.

### Table 11: Time per pipeline stage (`26_stage_timing.png`)
Mean of 20 scenes of 640×480 pixels.

| Pipeline | Stage | ms |
|---|---|---|
| Classical (6 colours) | Blur + HSV conversion | 0.94 |
| | Thresholding (6 colours) | 1.74 |
| | Morphology (6 masks) | **2.17** |
| | Contours + shape | 0.45 |
| Classical improved | + adaptive thresholds (in "Blur + HSV") | 2.54 |
| | + clutter filter | 2.75 |
| YOLO11n 640 + K-Means | Pre-processing (resize, normalise) | 1.08 |
| | **Network (inference)** | **43.79** |
| | Post-processing (NMS) | 1.03 |
| | K-Means colour | 5.57 |

- In the classical pipeline, **morphology is the slowest stage** because it runs on one mask per colour. Detecting fewer colours makes it proportionally faster.
- In YOLO, **the network takes about 85 % of the time**. Our K-Means colour step (NumPy, k-means++ with 3 attempts) costs about 1 ms per box; YOLO11n finds about 5 boxes in these scenes, so it adds about 5.6 ms. The only real speed-ups are a smaller input size or running the network on fewer frames.

### Table 12: Model upgrade, YOLOv8n against YOLO11n (`28_yolo_upgrade.png`)
We replaced YOLOv8n with **YOLO11n** (Ultralytics, 2024) and ran both on the same test scenes (one run, seed 100). Both fine-tuned models were trained the same way (400 scenes, 25 epochs, 416 px).

| Condition | YOLOv8n (COCO) | YOLO11n (COCO) | YOLOv8n fine-tuned | YOLO11n fine-tuned |
|---|---|---|---|---|
| normal | 0.12 | **0.55** | 1.00 | 1.00 |
| low light | 0.01 | 0.04 | 0.55 | 0.55 |
| bright light | 0.13 | **0.48** | 0.86 | 0.86 |
| shadow | 0.09 | **0.46** | 0.93 | 0.93 |
| colour cast | 0.03 | **0.26** | 0.75 | 0.75 |
| noise | 0.00 | 0.03 | 0.98 | 0.98 |
| cluttered background | **0.13** | 0.01 | 1.00 | 1.00 |

| Model | Parameters | Input | ms / frame | FPS | Mean F1 | Objects found on the 3 real photos |
|---|---|---|---|---|---|---|
| YOLOv8n (COCO) | 3.16 M | 640 | 43.3 | 23 | 0.07 | 8 |
| **YOLO11n (COCO)** | **2.62 M** | 640 | 43.0 | 23 | **0.26** | **12** |
| YOLOv8n fine-tuned | 3.14 M | 416 | 41.2 | 24 | 0.87 | – |
| **YOLO11n fine-tuned** | **2.61 M** | 416 | **37.4** | **27** | 0.87 | – |

- **YOLO11n is smaller (17 % fewer parameters) and just as fast** on the CPU.
- **The pre-trained COCO model is much better**: mean F1 0.07 → 0.26, and it finds 12 objects on the real photos instead of 8. It still is not good on our shapes, because "circle" and "triangle" are not COCO classes.
- **The fine-tuned models give the same F1** (to two decimals). Both find practically every object, so almost all their remaining errors are colour-naming errors, and the colour step (K-Means + HSV names) is the same for both. The upgrade does not change accuracy here; it changes size and how well partly hidden objects are found (tracking MOTA 0.68 → 0.87 with the Kalman tracker, Table 5).

## 3. Discussion: what the results show

1. **HSV handles lighting much better than RGB** (`16_hsv_vs_rgb_brightness.png`). When an object gets darker, all three RGB values change but the hue does not. In the brightness test an orange object keeps its hue (34°) from 0.2× to 1.1× brightness, and the HSV threshold finds it from 0.5× to 1.2×, the RGB threshold only from 0.9× to 1.1×. Above that the red channel clips at 255 and the hue moves to yellow (60° at 2×), so HSV has a limit in over-exposed images too. RGB scores F1 = 0.00 in low light and bright light, against 0.32 and 0.86 for HSV. Even in normal light RGB reaches only 0.82, because the objects' colours vary.

2. **Adaptive thresholds solve low light on synthetic scenes** (0.32 → 1.00) and on real photos (0 % → 52 % of objects kept). They make colour cast slightly worse (0.68 → 0.63), because a lower `S_min` lets more shifted colours through.

3. **The clutter filter roughly doubles F1 on cluttered backgrounds** (0.36 → 0.67 in "HSV improved"; 0.70 alone in the ablation), by rejecting ragged, textured regions. It costs a few percent elsewhere because it occasionally rejects a real object.

4. **Enhancement (Gray-World + CLAHE) is still the best fix for colour casts** (0.68 → 0.96), but it amplifies noise. The ablation shows the steps interact, so a real system should choose them per scene (for example, enhance only when the mean V is low or the channel means are unbalanced).

5. **CIELAB colour naming beats HSV rules in low light (57 % → 94 %)** on synthetic objects, and it is slightly better under a colour cast, but it is worse in the other conditions, because paler colours land nearer the wrong prototype. On the three real photos it did **not** help: the K-Means cluster of a real object mixes object and background pixels, and a perceptual distance does not fix a wrong cluster. This is an honest negative result.

6. **Fine-tuning makes YOLO the best method on our shapes**: F1 0.56 → 1.00 on normal scenes and 0.01 → 1.00 on cluttered backgrounds. The COCO model finds only some shapes (it sees circles as a frisbee or a sports ball, for example). After fine-tuning it scores 1.00 on normal scenes and 1.00 on cluttered backgrounds, where colour methods fail, because it has learned what the objects look like. It is weaker in low light (0.57) and colour cast (0.71), because the K-Means colour is named from dark or tinted pixels, while the boxes are still correct. Because it was trained on the same kind of synthetic images, these numbers are optimistic; on real objects it would need real training photos.

7. **The Kalman filter keeps identities better** (13 against 30 ID switches) at almost the same speed. ByteTrack with YOLO has the highest MOTA (0.89) but more ID switches (35). Detecting less often helps speed: frame skipping with Kalman prediction nearly doubles the frame rate.

8. **Filter choice matters more than filter strength.** The median filter handles both kinds of noise; the bilateral filter, often called the "best" edge-preserving filter, fails on strong noise because it keeps pixels that differ a lot from their neighbours.

9. **Counting depends on tracking quality.** A counter is only as good as the track IDs: the Kalman tracker counts 3 times more crossings than the centroid tracker when the line is near the occluding bar.

10. **Speed:** the classical pipeline is about **6× faster** than YOLO11n at 640 px (152 against 25 FPS on our test CPU). YOLO at 320 px or every 2nd frame reaches 40–66 FPS.

11. **Upgrading to YOLO11n was worth it**: a smaller model at the same speed, a much better pre-trained model, and better tracking of partly hidden objects. Accuracy after fine-tuning is the same, because colour naming, not detection, limits it.

### Summary

| Criterion | Better method |
|---|---|
| Speed | Classical (≈150 FPS against ≈25) |
| Known colours, plain background | Classical or fine-tuned YOLO (F1 = 1.00) |
| Low light | HSV with adaptive thresholds |
| Colour cast | HSV + enhancement |
| Bright light | Fine-tuned YOLO (0.88) or HSV (0.86): no real difference |
| Cluttered background | Fine-tuned YOLO (1.00); classical with clutter filter (0.67) |
| Naming colours | CIELAB distance in dark or tinted scenes; HSV rules elsewhere |
| Keeping identities | Kalman tracker |
| Object categories (car, bottle) | YOLO only |
| No training, explainable | Classical |

**Best practical system: a hybrid.** YOLO (fine-tuned on the real target objects) finds *what* the object is; its colour is named in CIELAB after white balance; a Kalman tracker keeps identities and lets YOLO run only every 2nd frame.

## 4. Limitations

- **Synthetic test set:** the main accuracy numbers come from generated shapes. The fine-tuned YOLO model was trained on the same kind of images, so its scores are optimistic.
- **Only one hand-labelled real photo** (7 objects). Its numbers are indicative only.
- **Fixed colour boundaries:** HSV ranges and CIELAB prototypes were chosen by us. Different cameras need re-tuning (the click-to-pick tool helps).
- **Improvements interact:** no single combination of enhancement, adaptive thresholds and clutter filter is best in every condition.
- **The shape classifier** only works for flat, man-made shapes.
- **YOLO misses partly hidden objects**, and the COCO model knows only 80 classes.
- **ONNX Runtime was not faster** on our CPU.
- **Simulated lighting:** our conditions are pixel operations; real cameras also change exposure and white balance on their own.

## 5. Future work

1. **Label 50+ real photos** with `annotate.py` and report precision, recall and mAP on them.
2. **Fine-tune YOLO on real photos** of the target objects, including partly hidden and dark examples.
3. **Choose enhancement steps automatically** per frame (for example, from mean brightness and channel balance).
4. **Learn the colour boundaries from data**, for example a small classifier on CIELAB values.
5. **OpenVINO or INT8 quantisation** for faster CPU inference.
6. **Appearance features (DeepSORT)** to re-identify objects after long occlusions.

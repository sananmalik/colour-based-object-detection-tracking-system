# Part 3: Comparison and Evaluation

Code: `evaluation.py` (the experiments) and `run_part3_demo.py` (tables and charts).
Output: `outputs/part3/`, which holds the CSV files, `results_table.md` and figures 15–24.

> The numbers below come from our test machine (CPU only). Run `python run_part3_demo.py` on your own laptop, then copy `outputs/part3/results_table.md` into the report. The accuracy numbers will be the same (the test set is seeded). Only the FPS numbers depend on the computer.

---

## 1. How we evaluated (methodology)

### Test set with ground truth
We generate **40 random synthetic scenes** for each condition (about 230 objects), and repeat this on 3 independent test sets:
- 4–7 shapes per scene (circle, square, rectangle, triangle) in 6 colours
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
| **YOLOv8n + K-Means** | Our deep-learning method from Part 2B (pre-trained on COCO) |
| **YOLOv8n fine-tuned** | The same network after **transfer learning** on 400 synthetic shape scenes (`train_custom_yolo.py`) |

**Fairer YOLO test.** The COCO model cannot know the class "triangle", so for it we score the box and colour only and ignore the class name. The fine-tuned model was trained on scenes made by the same generator but with **different random seeds** (training seeds 20000+, validation 30000+, test 100+), so no test image was seen during training. It is still the same *kind* of image, which favours it (see Limitations).

**Fairer colour test.** An earlier version drew every object in exactly the colour the detectors were tuned for, and gave the RGB baseline those exact colours. That flattered the RGB baseline (F1 = 1.00 on normal scenes). Now the objects vary in colour, and the RGB baseline gets the same prior knowledge as the HSV detector: only the colour ranges.

**Repeated runs.** Every accuracy experiment is run **3 times on 3 independent test sets** (seeds 100, 1100, 2100; 40 scenes per condition each). Tables show **mean ± standard deviation**, so we can see whether a difference is larger than the run-to-run variation.

### The two classical improvements
- **Adaptive thresholds** (`adaptive_sv`): instead of fixed `S_min` and `V_min`, they are computed from each frame: `V_min = clip(0.25 × 90th percentile of V, 20, 100)` and `S_min = clip(0.6 × Otsu threshold of S, 40, 110)`. A dark frame therefore gets a lower `V_min`. The factors 0.25 and 0.6 were chosen by a grid search on separate tuning scenes, not on the test set.
- **Clutter filter** (`filter_clutter`): a real object is a solid, smooth region; clutter is ragged and textured. Each detection is rejected if its **solidity** (area ÷ convex-hull area) is below 0.75 or its **texture** (mean |Laplacian| after a 9×9 Gaussian blur) is above `0.8 + 0.06 × σ_noise`, where σ_noise is estimated from the frame (Immerkær's method), so that noisy frames are not rejected as "textured".

### Metric
A detection is a **true positive (TP)** if it overlaps a real object with **IoU ≥ 0.5** *and* has the **correct colour**. Otherwise it is a **false positive (FP)**. A missed object is a **false negative (FN)**.
- **Precision** = TP / (TP + FP): "of what we detected, how much was right?"
- **Recall** = TP / (TP + FN): "of the real objects, how many did we find?"
- **F1** = 2PR / (P + R): one number that balances the two.

**IoU (Intersection over Union)** = overlap area ÷ combined area of the two boxes.

## 2. Results

All tables are copied from `outputs/part3/results_table.md` (full run, our CPU laptop).

### Table 1: F1 score by condition, mean ± std over 3 runs (`17_f1_by_condition.png`)

| Condition | RGB | HSV | HSV + enh. | HSV improved | YOLO COCO | YOLO fine-tuned |
|---|---|---|---|---|---|---|
| normal | 0.82 ± 0.01 | **1.00** ± 0.00 | **1.00** ± 0.00 | 0.97 ± 0.01 | 0.11 ± 0.01 | **1.00** ± 0.00 |
| low light | 0.00 ± 0.00 | 0.32 ± 0.01 | 0.68 ± 0.01 | **1.00** ± 0.00 | 0.01 ± 0.01 | 0.56 ± 0.02 |
| bright light | 0.00 ± 0.00 | **0.86** ± 0.02 | 0.84 ± 0.01 | **0.86** ± 0.01 | 0.14 ± 0.00 | 0.82 ± 0.02 |
| shadow | 0.37 ± 0.03 | 0.96 ± 0.01 | 0.95 ± 0.01 | **0.97** ± 0.01 | 0.09 ± 0.01 | 0.94 ± 0.01 |
| colour cast | 0.60 ± 0.03 | 0.68 ± 0.04 | **0.96** ± 0.01 | 0.63 ± 0.02 | 0.05 ± 0.01 | 0.71 ± 0.05 |
| noise | 0.83 ± 0.01 | **1.00** ± 0.00 | 0.88 ± 0.01 | 0.96 ± 0.01 | 0.00 ± 0.01 | 0.97 ± 0.01 |
| cluttered background | 0.30 ± 0.01 | 0.36 ± 0.01 | 0.34 ± 0.00 | 0.67 ± 0.02 | 0.11 ± 0.02 | **1.00** ± 0.00 |

The standard deviations are 0.00–0.05, so differences larger than about 0.05 are real and not chance.

### Table 2: Colour confusion (`21_colour_confusion.png`)
For every object found at the right place (IoU ≥ 0.5), the matrix shows which colour the method reported, pooled over all conditions. The most frequent errors:

| Method | Most common confusions (count) |
|---|---|
| RGB threshold | red → orange (186), orange → yellow (152), orange → red (23) |
| HSV threshold | orange → yellow (81), yellow → orange (49), orange → red (27) |
| HSV improved | orange → yellow (81), orange → red (27), yellow → orange (14) |
| HSV + enhancement | orange → yellow (87), orange → red (43) |
| YOLOv8n fine-tuned (K-Means + HSV names) | orange → brown (144), purple → pink (115), purple → black (94), orange → yellow (83) |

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
| low light | 54 | **93** |
| bright light | **80** | 59 |
| shadow | **93** | 90 |
| colour cast | 75 | **80** |
| noise | **97** | 86 |
| cluttered background | **100** | 91 |

CIELAB naming (nearest colour prototype, with brightness given low weight and dark colours re-scaled) is much better in **low light** (54 % → 93 %), where the hue of dark pixels becomes unreliable. On the other conditions it is now **worse** than the HSV rules: with the colour variation, a less saturated orange or purple is often closer to the "brown" or "pink" prototype than to its own. The HSV rules only look at hue, so a paler colour keeps its name. CIELAB naming is therefore best used for dark scenes, and its prototypes would need tuning on real data.

### Table 5: Tracking on synthetic videos with an occluder (`23_tracking.png`)
5 videos × 120 frames, 6 balls each, and a grey bar that hides balls as they pass behind it. Metrics are the CLEAR-MOT metrics: **MOTA = 1 − (missed + false positives + ID switches) / ground-truth objects**.

| Method | MOTA | ID switches | missed | false pos. | FPS |
|---|---|---|---|---|---|
| Centroid tracker (original) | 0.87 | 30 | 136 | 251 | 262 |
| **Kalman tracker** | 0.87 | **13** | 136 | 251 | 255 |
| Kalman, detect every 2nd frame | 0.85 | 20 | 141 | 322 | **479** |
| Kalman, detect every 3rd frame | 0.81 | 21 | 167 | 419 | 718 |
| YOLO fine-tuned + ByteTrack | 0.66 | 32 | 1029 | 6 | 49 |
| YOLO fine-tuned + Kalman | 0.68 | 35 | 967 | 6 | 54 |
| YOLO fine-tuned + Kalman, every 2nd | 0.70 | 27 | 860 | 59 | 105 |

- The **Kalman filter less than halves the identity switches** (30 → 13). MOTA is the same because both use the same detections, and misses and false positives dominate MOTA.
- **Detecting every 2nd frame** almost doubles the speed for a loss of 0.02 MOTA.
- **YOLO misses balls that are partly hidden** by the bar (about 1000 misses), because it was trained only on fully visible shapes. Colour thresholding still finds the visible half.

### Table 6: Speed on CPU, 640×480 frames, mean of 5 timings (`18_fps_chart.png`)

| Method | ms / frame | FPS |
|---|---|---|
| Classical: 1 colour | 2.1 | 479 |
| Classical: 6 colours | 5.1 | 197 |
| Classical: 6 colours + Kalman tracking + drawing | 6.4 | 156 |
| Classical improved (adaptive + clutter filter) | 8.6 | 116 |
| Classical + enhancement | 15.1 | 66 |
| YOLOv8n 320 + K-Means | 13.5 | 74 |
| YOLOv8n 640 + K-Means | 31.1 | 32 |
| YOLOv8n 640 ONNX Runtime + K-Means | 36.7 | 27 |
| YOLOv8n 640 + K-Means, every 2nd frame | 20.1 | 50 |

**ONNX Runtime was slower than PyTorch on our CPU** (36.7 against 31.1 ms). Recent PyTorch builds are already well optimised for CPUs, and our ONNX export uses a fixed 640×640 input, while PyTorch pads only to 640×480. ONNX may still help on other CPUs or with OpenVINO, so the option stays in the app. Running YOLO every 2nd frame is the speed-up that actually works here.

### Table 7: Hand-labelled real photo
`fruits.jpg` was labelled by hand with `annotate.py` (7 objects).

| Method | Precision | Recall | F1 |
|---|---|---|---|
| HSV threshold | 0.67 | 0.57 | **0.62** |
| HSV + enhancement | 0.29 | 0.29 | 0.29 |
| HSV adaptive | 0.43 | 0.43 | 0.43 |
| YOLOv8n + K-Means | 1.00 | 0.29 | 0.44 |
| YOLOv8n + K-Means (LAB naming) | 0.50 | 0.14 | 0.22 |

**One photo with 7 objects is far too small to draw conclusions.** The table shows that the pipeline works on real labels. Label more photos with `annotate.py` and rerun to get meaningful numbers.

### Table 8: Robustness on real photos (`20_real_photo_robustness.png`)
Each method's result on the normal photo is its reference; we measure how much of it survives each condition (bus.jpg, zidane.jpg, fruits.jpg).

| Condition | HSV | HSV + enh. | HSV adaptive | YOLO (HSV names) | YOLO (LAB names) |
|---|---|---|---|---|---|
| low light: kept / same colour | 0 % / – | 8 % / 100 % | 54 % / 100 % | **88 %** / 43 % | **88 %** / 57 % |
| bright light | 42 % / 100 % | 67 % / 88 % | 68 % / 100 % | **100 %** / 38 % | **100 %** / 38 % |
| shadow | 89 % / 100 % | 92 % / 100 % | **93 %** / 100 % | 88 % / 100 % | 88 % / 71 % |
| colour cast | 21 % / 100 % | **92 %** / 100 % | 14 % / 75 % | 88 % / 71 % | 88 % / 71 % |
| noise | 58 % / 100 % | 58 % / 100 % | 57 % / 100 % | **62 %** / 80 % | **62 %** / 40 % |

## 3. Discussion: what the results show

1. **HSV handles lighting much better than RGB** (`16_hsv_vs_rgb_brightness.png`). When an object gets darker, all three RGB values change but the hue does not. RGB scores F1 = 0.00 in low light and bright light, against 0.32 and 0.86 for HSV. Even in normal light RGB reaches only 0.82, because the objects' colours vary.

2. **Adaptive thresholds solve low light on synthetic scenes** (0.32 → 1.00) and on real photos (0 % → 54 % of objects kept). They make colour cast slightly worse (0.68 → 0.63), because a lower `S_min` lets more shifted colours through.

3. **The clutter filter roughly doubles F1 on cluttered backgrounds** (0.36 → 0.67 in "HSV improved"; 0.70 alone in the ablation), by rejecting ragged, textured regions. It costs a few percent elsewhere because it occasionally rejects a real object.

4. **Enhancement (Gray-World + CLAHE) is still the best fix for colour casts** (0.68 → 0.96), but it amplifies noise. The ablation shows the steps interact, so a real system should choose them per scene (for example, enhance only when the mean V is low or the channel means are unbalanced).

5. **CIELAB colour naming beats HSV rules in low light (54 % → 93 %)** on synthetic objects, but it is worse in most other conditions, because paler colours land nearer the wrong prototype. On the three real photos it did **not** help: the K-Means cluster of a real object mixes object and background pixels, and a perceptual distance does not fix a wrong cluster. This is an honest negative result.

6. **Fine-tuning YOLO changes it from useless to the best method on our shapes**: F1 0.11 → 1.00 on normal scenes and 1.00 on cluttered backgrounds, where colour methods fail, because it has learned what the objects look like. It is weaker in low light (0.56) and colour cast (0.71), which was not in its training data. Because it was trained on the same kind of synthetic images, these numbers are optimistic; on real objects it would need real training photos.

7. **The Kalman filter keeps identities better** (13 against 30 ID switches) at the same speed, and frame skipping with Kalman prediction nearly doubles the frame rate.

8. **Speed:** the classical pipeline is about **6× faster** than YOLOv8n at 640 px (197 against 32 FPS). YOLO at 320 px or every 2nd frame reaches 50–74 FPS on a laptop CPU.

### Summary

| Criterion | Better method |
|---|---|
| Speed | Classical (≈195 FPS against ≈32) |
| Known colours, plain background | Classical or fine-tuned YOLO (F1 = 1.00) |
| Low light | HSV with adaptive thresholds |
| Colour cast | HSV + enhancement |
| Cluttered background | Fine-tuned YOLO (1.00); classical with clutter filter (0.67) |
| Naming colours in dark scenes | CIELAB distance (HSV rules elsewhere) |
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

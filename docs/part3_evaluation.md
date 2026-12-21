# Part 3: Comparison and Evaluation

Code: `evaluation.py` (the experiments) and `run_part3_demo.py` (tables and charts).
Output: `outputs/part3/`, which holds the CSV files, `results_table.md` and figures 15–20.

> The numbers below come from our test machine (CPU only). Run `python run_part3_demo.py` on your own laptop, then copy `outputs/part3/results_table.md` into the report. The accuracy numbers will be the same (the test set is seeded). Only the FPS numbers depend on the computer.

---

## 1. How we evaluated (methodology)

### Test set with ground truth
We generate **40 random synthetic scenes** for each condition, with **234 objects in total**:
- 4–7 shapes per scene (circle, square, rectangle, triangle) in 6 colours
- slight shading on each object, and a gradient background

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
| **RGB threshold** | Baseline: nominal colour ± 60 in each of B, G and R |
| **HSV threshold** | Our classical method from Part 2A |
| **HSV + enhancement** | Gray-World white balance, then CLAHE on L (from Part 1), then HSV detection |
| **YOLOv8n + K-Means** | Our deep-learning method from Part 2B |

### Metric
A detection is a **true positive (TP)** if it overlaps a real object with **IoU ≥ 0.5** *and* has the **correct colour**. Otherwise it is a **false positive (FP)**. A missed object is a **false negative (FN)**.
- **Precision** = TP / (TP + FP): "of what we detected, how much was right?"
- **Recall** = TP / (TP + FN): "of the real objects, how many did we find?"
- **F1** = 2PR / (P + R): one number that balances the two.

**IoU (Intersection over Union)** = overlap area ÷ combined area of the two boxes.

## 2. Results

### Table 1: F1 score by condition (`17_f1_by_condition.png`)

| Condition | RGB threshold | HSV threshold | HSV + enhancement | YOLOv8n + K-Means |
|---|---|---|---|---|
| normal | **1.00** | **1.00** | **1.00** | 0.12 |
| low light | 0.00 | 0.54 | **0.78** | 0.03 |
| bright light | 0.03 | **0.82** | **0.82** | 0.12 |
| shadow | 0.66 | **1.00** | 0.97 | 0.16 |
| colour cast | 0.94 | 0.81 | **0.97** | 0.03 |
| noise | **1.00** | **1.00** | 0.91 | 0.00 |
| cluttered background | **0.66** | 0.37 | 0.34 | 0.11 |

### Table 2: Speed on CPU, 640×480 frames (`18_fps_chart.png`)

| Method | ms / frame | FPS |
|---|---|---|
| Classical: 1 colour | 2.2 | ~460 |
| Classical: 6 colours | 6.2 | ~160 |
| Classical: 6 colours + tracking + drawing | 6.9 | ~145 |
| Classical + enhancement (WB + CLAHE) | 18.1 | ~55 |
| YOLOv8n, 320 px input, + K-Means | 19.6 | ~51 |
| YOLOv8n, 640 px input, + K-Means | 36–44 | ~23–28 |

On these test frames YOLO found almost nothing, so K-Means had almost no boxes to process. The "with colour" and "no colour" YOLO rows therefore differ only by timing noise. K-Means costs about 1–2 ms per detected object.

### Table 3: Real photos (`20_real_photo_robustness.png`)
Real photos (bus.jpg, zidane.jpg, fruits.jpg) have no hand-made ground truth. Instead, each method's result on the normal photo is its reference, and we measure how much of that result survives each condition. This measures **robustness**, not absolute accuracy.

| Condition | Method | Objects still found | Colour label unchanged |
|---|---|---|---|
| low light | HSV | 0 % | n/a |
| low light | HSV + enhancement | 8 % | 100 % |
| low light | YOLO + K-Means | **88 %** | 57 % |
| bright light | HSV | 42 % | 100 % |
| bright light | YOLO + K-Means | **100 %** | 38 % |
| shadow | HSV / HSV + enh. / YOLO | 89 / 92 / 88 % | 100 / 100 / 86 % |
| colour cast | HSV | 21 % | 100 % |
| colour cast | HSV + enhancement | **92 %** | 100 % |
| colour cast | YOLO + K-Means | 88 % | 57 % |
| noise | HSV / YOLO | 58 / 62 % | 100 / 80 % |

## 3. Discussion: what the results show

1. **HSV handles lighting much better than RGB** (`16_hsv_vs_rgb_brightness.png`).
   - When a red object gets darker or brighter, **all three RGB values change**, so a fixed RGB box only works between 0.7× and 2× brightness.
   - In HSV, **only V changes and the hue stays at exactly 0°**, so the HSV threshold works from 0.3× upward.
   - In the test set, RGB thresholding scores F1 = 0.00 in low light and 0.03 in bright light, against 0.54 and 0.82 for HSV. Under shadow, RGB drops to 0.66 while HSV stays at 1.00.

2. **HSV is not perfect.**
   - *Low light:* V falls below `V_min` and hue becomes noisy when pixels are dark, so recall drops to 38 %.
   - *Bright light:* clipping at 255 changes the R:G:B ratio, which **does** change hue (orange moves from H = 14 to 28, which reads as yellow).
   - *Colour cast:* shifts hue too (purple moves from H = 142 to 162, which reads as pink), so F1 falls to 0.81.

3. **Part 1 enhancement fixes several of these problems.**
   - Gray-World white balance removes the colour cast: F1 goes from 0.81 to **0.97**, and on real photos objects kept go from 21 % to **92 %**.
   - CLAHE recovers dark objects: low-light F1 goes from 0.54 to **0.78**.
   - The price is that CLAHE also **amplifies noise** (noise F1 drops from 1.00 to 0.91), and it makes processing about 3× slower. So enhancement should be used only when the lighting is bad, not always.

4. **Clutter is the classical method's biggest weakness.**
   - The random coloured blobs in the background *are* red, green or blue, so colour alone cannot tell them from real objects. HSV precision falls to **0.24** (586 false positives).
   - RGB does a little better here only because its narrow range rejects more of the random colours.
   - Without knowing *what* an object is, colour detection cannot solve clutter.

5. **YOLO is the opposite.**
   - On real photos it **keeps finding the objects** (88–100 %) when lighting changes. The CNN learned shape and texture features from 118k COCO images, so it doesn't depend on one exact colour.
   - On our synthetic shapes it finds almost nothing (recall 6 %), because "red triangle" is not one of the 80 COCO classes. What it does report is usually correct (precision 1.00), but it calls a red circle a "frisbee".
   - The **K-Means colour name is the weak part**: under bright light only 38 % of colour labels stay the same. K-Means clusters raw RGB pixels, so it inherits RGB's sensitivity to lighting.

6. **Speed:** the classical pipeline is about **6× faster** than YOLOv8n at 640 px (160 against roughly 25 FPS). Even with tracking and drawing it stays above 140 FPS. YOLO at 640 px is only just real-time on a laptop CPU. Lowering the input to 320 px doubles its speed, but it then misses small objects.

### Summary

| Criterion | Better method |
|---|---|
| Speed | Classical (≈160 FPS against ≈25) |
| Known colours, plain background | Classical (F1 = 1.00) |
| Lighting changes (finding objects) | YOLO on real photos; HSV + enhancement on colour targets |
| Lighting changes (naming colours) | Classical HSV (100 % stable) |
| Cluttered background | YOLO (precision 1.00 against 0.24) |
| Object categories (car, bottle) | YOLO only |
| No training, explainable | Classical |

**Best practical system: a hybrid.** YOLO finds *what* the object is. The colour is then named in HSV/LAB with white balance applied first, instead of from raw RGB clusters. Or, for speed, the classical method can propose colour regions and YOLO can verify only those regions.

## 4. Limitations

- **Synthetic test set:** the accuracy numbers come from generated shapes, not real labelled photos. The real-photo test measures only *stability*, and it uses just 3 images.
- **Fixed HSV ranges:** the ranges were tuned by hand on our images. Different cameras or white balance settings need re-tuning with the sliders.
- **Colour names are approximate:** the boundaries between colours (orange/brown, purple/pink) are human judgements, and dark or desaturated objects get named black or gray.
- **The simple tracker** matches by nearest centroid only. It can swap IDs when same-coloured objects cross, and it loses objects during occlusion.
- **The shape classifier** only works for flat, man-made shapes. Real objects get labels like "pentagon".
- **YOLO's vocabulary** is limited to the 80 COCO classes. Its K-Means colour is sensitive to lighting, and on a CPU it runs at about 25 FPS at 640 px.
- **Simulated lighting:** our low-light and bright-light conditions are pixel operations. Real cameras also change exposure, white balance and noise processing on their own.

## 5. Future work

1. **Adaptive thresholds:** choose `V_min` and `S_min` automatically from the frame's histogram, for example with Otsu's method on the S channel. Or run CLAHE only when the mean V is low.
2. **Better colour naming for YOLO:** run K-Means in **LAB** space after Gray-World white balance, or train a small colour classifier.
3. **Better tracking:** a Kalman filter to predict motion, and SORT/DeepSORT, which uses Hungarian matching and appearance features.
4. **Fine-tune YOLO** on our own objects (coloured shapes, a lab's equipment) with a small labelled dataset using Ultralytics' training API.
5. **Real labelled evaluation:** label 100+ real photos (for example with Roboflow or CVAT) and report mAP@0.5.
6. **Speed-ups:** export YOLO to ONNX or OpenVINO for faster CPU inference, and run YOLO every N frames with the classical tracker in between.
7. **More colour spaces:** compare HSV with LAB thresholding and with the illumination-invariant *rg chromaticity* (r = R/(R+G+B)).

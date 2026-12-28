# Ten Tough Viva Questions

These questions go beyond "what is HSV?". An examiner who has read our results tables could ask them. Each one has four parts:
- **Why it is hard:** the trap in the question.
- **Answer:** a model answer, using our own numbers.
- **Follow-up:** the question that may come next.

The basic questions are in [`viva_guide.md`](viva_guide.md) (90 questions) and [`viva_questions.md`](viva_questions.md). The five advanced parts are explained in [`advanced_parts.md`](advanced_parts.md).

---

### 1. "Your fine-tuned YOLO scores F1 = 1.00. Isn't that just testing on your training data?"

**Why it is hard:** a perfect score usually means a mistake, and you must not sound defensive.

**Answer:** The training and test images are different images: training uses seeds 20000 and up, testing uses seeds 100, 1100 and 2100. So it is not the *same* data. But it is the *same distribution*: the same generator, shapes, sizes and backgrounds. So F1 = 1.00 shows that the network learned this task. It does **not** show real-world accuracy. We say this in the README and the report. The honest real-world test is the hand-labelled photos, and we have labelled only one so far, so we call those numbers indicative.

The fine-tuned model is also not perfect everywhere: low light 0.57 and colour cast 0.71, and in tracking it misses more partly hidden objects than colour thresholding (351 against 136 misses with the Kalman tracker, 266 with ByteTrack).

**Follow-up:** *"How would you test it properly?"* Label 30 or more real photos taken in different places and lighting, and never use them for training or tuning. Report precision, recall and IoU on them, with a confusion matrix. `annotate.py` and Table 7 already do this; we only need more photos.

---

### 2. "The Kalman and centroid trackers both have MOTA 0.87. So is the Kalman tracker better at all?"

**Why it is hard:** it looks as if our improvement did nothing.

**Answer:** MOTA = 1 − (misses + false positives + ID switches) / ground-truth objects.
- Centroid: 1 − (136 + 251 + 30) / 3150 = 0.868
- Kalman: 1 − (136 + 251 + 13) / 3150 = 0.873

Misses and false positives come from the **detector**, and both trackers get exactly the same detections. The only thing a tracker changes is the ID switches, and those fell from **30 to 13 (−57 %)**. In 3150 objects that moves MOTA by only 0.005. So MOTA is the wrong metric to compare *trackers* that share a detector; the ID-switch count (or IDF1) is the right one.

It matters in practice: the line counter needs stable IDs, and near the occluder it counted 21 of 28 crossings with Kalman against 7 with the centroid tracker.

**Follow-up:** *"Why does the gate grow by 10 px for every missed frame?"* While an object is hidden, the uncertainty about its position grows, because any error in its velocity adds up every frame. A wider gate lets it be matched again when it reappears a little away from the prediction.

---

### 3. "YOLO + Kalman on every 2nd frame has a higher MOTA (0.88) than on every frame (0.87). How can doing less work give a better result?"

**Why it is hard:** it sounds like a bug.

**Answer:** It comes from what the tracker *outputs*.
- **Every frame:** `update()` returns only the real detections. If YOLO misses an object in a frame (it often does for partly hidden objects), that frame has no box for it, which counts as a miss.
- **Every 2nd frame:** on the skipped frames, `predict_only()` outputs a predicted box for every track that was seen recently (missing ≤ 2 frames), *including* objects YOLO just missed. Those predicted boxes fill gaps.

The numbers match this: misses fell from 351 to 258, false positives rose from 41 to 102 (predictions for objects that had really left), and ID switches stayed about the same (28 → 29). The fine-tuned YOLO misses many half-hidden objects, so filling gaps helps a little more than the extra false positives hurt. The gain is small (0.01). With the older YOLOv8n, which missed far more (967), the gain was bigger (0.68 → 0.70).

With the classical detector, which rarely misses, skipping frames *lowers* MOTA (0.87 → 0.85). So the effect depends on the detector.

**Follow-up:** *"So should you show predicted boxes on every frame?"* Yes, it would probably help this detector: draw coasting tracks for 1–2 frames even when detection runs. That is a cheap change worth testing. ByteTrack solves the same problem in another way: it uses the low-confidence boxes of half-hidden objects, which cuts the misses to 266 and gives the highest MOTA (0.89), but with 35 ID switches.

---

### 4. "In low light, fine-tuned YOLO has precision = recall = 0.57. Explain exactly why they are equal."

**Why it is hard:** you must reason from the definitions, not memorise.

**Answer:** A detection is a true positive only if its box overlaps a real object with IoU ≥ 0.5 **and** its colour is correct.
- The fine-tuned network finds every object in dark images, because shape survives darkness, and it makes no extra boxes. So the number of predictions = the number of real objects.
- When the colour is wrong, the detection is a false positive *and* the real object is a false negative.

Precision = TP / predictions and recall = TP / real objects. With equal denominators, precision = recall.

The 0.57 matches Table 5: HSV naming is correct for only **57 %** of objects in low light. So the problem is the **K-Means colour naming**, not the detector. With CIELAB naming, low-light naming rises to 94 %.

**Follow-up:** *"Why is hue unreliable in the dark?"* See question 8.

---

### 5. "Enhancement, adaptive thresholds and the clutter filter each help. But using all three gets worse (shadow 0.96 → 0.83, clutter 0.70 → 0.57). Why don't improvements add up?"

**Why it is hard:** it asks you to admit a weakness and explain it with DIP reasoning.

**Answer:** They change the same image statistics and interact:
- **CLAHE raises local contrast everywhere, including in texture and noise.** The clutter filter's texture measure then rises too, so it rejects real objects (clutter 0.70 → 0.57).
- **CLAHE also brightens shadows unevenly.** Adaptive V_min is computed from the whole image's 90th percentile. Our likely explanation is that after enhancement it is too high for the parts still in shadow (shadow 0.96 → 0.83). We did not test this separately.
- **Gray-World** assumes the scene averages to gray. On a scene full of saturated objects it shifts colours that were already correct.

Each improvement was designed for one problem. An ablation study shows exactly this kind of interaction, which is why we ran one.

**Follow-up:** *"So what would you deploy?"* Adaptive thresholds + clutter filter ("HSV improved") as the default, and enhancement only when a colour cast is detected (for example, when the mean a* or b* of LAB is far from 0). Better still, choose the setting automatically from simple image statistics.

---

### 6. "Your NumPy K-Means does the same thing as `cv2.kmeans`, yet it is about 7 times slower. Why? And why did you need k-means++?"

**Why it is hard:** it is two questions, one on performance and one on the algorithm.

**Answer, speed:** Our K-Means takes about 4–5 ms per box; `cv2.kmeans` takes about 0.7 ms.
- OpenCV is compiled C++ that uses SIMD instructions (one instruction on several numbers) and works in place.
- NumPy runs each step (matrix product, argmin, bincount) as a separate call and creates a temporary array for each, so data goes through memory several times.
- Both run 3 attempts with k-means++ starts, so the work is the same; the difference is the implementation.

We already vectorised it: |p − c|² = |p|² − 2 p·c + |c|² turns all distances into one matrix product, and `np.bincount` computes the means without a Python loop. That halved the time. It is still small next to the network's ≈ 44 ms per frame.

**Answer, k-means++:** K-Means only finds a *local* minimum, so the result depends on the starting centres. With plain random starts, two centres sometimes began in the same colour, and two real colours were merged into one cluster. Our scratch-vs-OpenCV test caught this: one colour was split into two clusters (84 and 116 pixels) while two other colours were merged into one cluster of 400. k-means++ picks each new starting centre with probability ∝ D², the squared distance to the nearest centre so far, so the starts are spread out. Keeping the best of 3 attempts (lowest inertia) gave 0 failures in 200 trials.

**Follow-up:** *"What is the complexity?"* O(n · k · d · iterations) = 1600 pixels × 3 clusters × 3 channels × up to 20 rounds × 3 attempts. That is small because we resize the crop to 40 × 40.

---

### 7. "Otsu's method assumes a histogram with two peaks. What does `adaptive_sv` do with a completely gray image, or one that is all one colour?"

**Why it is hard:** it tests whether you know the method's assumptions and the edge cases.

**Answer:** In both cases the S histogram has only one peak, so Otsu's threshold is not meaningful. We protect against this in two ways:
1. **Clipping:** S_min is clipped to 40–110 and V_min to 20–100.
    - A gray image has S ≈ 0, so Otsu gives about 0 and S_min becomes 40. All the gray pixels are below 40, so **nothing is detected**, which is correct.
    - In an image that is all red, S is the same everywhere, so Otsu also returns about 0 and S_min becomes 40. The red pixels (S ≈ 205) pass, so the whole image becomes one red region. That is also correct: everything *is* red.
2. **Tests:** `test_adaptive_thresholds_on_one_peak_images` in `tests/test_detection.py` checks both cases (a noisy gray image gives S_min = 40 and no detections; an all-red image gives one red region). Other tests check adaptive thresholds on dark and normal scenes.

We also never use Otsu's threshold directly: S_min = 0.6 × Otsu, so slightly less saturated objects are kept.

**Follow-up:** *"Why the 90th percentile of V and not the mean?"* The mean depends on how much of the image is background. The 90th percentile follows the light on the brightest part of the scene, and ignores the top 10 %, so a few highlights do not move it.

---

### 8. "Why does hue become unreliable in low light? Show it with the formula."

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

### 9. "In bright light even HSV only reaches 0.86. Isn't hue supposed to be independent of brightness?"

**Why it is hard:** it attacks our main claim.

**Answer:** Hue is independent of brightness only for a **multiplicative** change without clipping. If every channel is multiplied by the same factor, the ratios stay the same and so does the hue. Our bright-light condition does two other things:
1. **It adds a constant (+50).** That lowers saturation, S = (max − min) / max, so pale objects fall below S_min.
2. **It clips at 255.** An orange (255, 140, 0) becomes (255, 255, 50) after ×1.5 + 50, which is yellow. Clipping changes the channel ratios, and so it changes the hue.

The confusion matrix agrees: for every classical method the most common colour error is orange → yellow, followed by orange → red. Orange has the narrowest hue band, so a small hue shift moves it into a neighbour. So the claim "HSV is robust to lighting" holds for dimming and shadows (shadow 0.96, against 0.37 for RGB), and it is weaker for over-exposure. RGB scored 0.00 in bright light, so HSV is still far better.

**Follow-up:** *"How would you fix over-exposure?"* Over-exposure loses information that cannot be restored after capture: once a channel is clipped, the original value is gone. The fix is at capture: lower the camera's exposure, or take several exposures and merge them (HDR).

---

### 10. "You ran each test 3 times. Is that enough to claim one method is better than another?"

**Why it is hard:** it tests statistical honesty.

**Answer:** It depends on the size of the difference.
- Each run has 40 scenes, about 220 objects per condition, and the 3 runs use different seeds. The standard deviation between runs is at most 0.05, and usually 0.01–0.02.
- **Large differences are clearly real:** low light 0.32 against 1.00, or clutter 0.36 against 0.67. They are more than 10 standard deviations apart.
- **Small differences are not significant:** shadow 0.96 (HSV) against 0.97 (HSV improved), noise 0.96 against 0.97, or bright light 0.86 (HSV) against 0.88 (fine-tuned YOLO). We do not claim a winner there.

A proper test would be a paired comparison over the same scenes, for example a paired t-test or a bootstrap confidence interval on the per-scene F1. We did not run one, and we say so.

Also, all of this is on **synthetic** scenes, so it measures robustness to the conditions we simulated, not to every real situation.

**Follow-up:** *"Why synthetic scenes at all?"* Because we know the exact ground truth (boxes and colours), we can control one condition at a time, and every run can be repeated with the same seeds. Real photos are the next step, and the tools for them are ready.

---

## How to answer any tough question

1. **Agree with what is true first.** For example: "Yes, 1.00 is optimistic."
2. **Give the reason, using a definition or formula.**
3. **Give our number.**
4. **Say what we would do next.**

Never claim more than the data shows. "We did not measure that, but we would test it by …" is a strong answer.

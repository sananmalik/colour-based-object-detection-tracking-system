# 22 Likely Viva Questions, with Short Answers

Answer in 2–4 sentences, and wherever you can, point to a figure or a number from *our own* results. That is what impresses examiners.

---

**1. Why did you use HSV instead of RGB for colour detection?**
HSV separates *colour* (H, S) from *brightness* (V). When lighting changes, all three RGB values change together, but hue stays almost the same. Our brightness sweep (`outputs/part3/16_hsv_vs_rgb_brightness.png`) shows that an orange object's hue stays at 34° from 0.2× to 1.1× brightness. The HSV threshold finds it from 0.5× to 1.2×, the RGB threshold only from 0.9× to 1.1×. Above that the red channel clips at 255 and the hue moves towards yellow, so HSV is not perfect in over-exposed images. In bright light, RGB detection scored F1 = 0.00 and HSV scored 0.86.

**2. Why does red need two ranges in HSV?**
Hue is an angle on a circle, and red sits at 0°/360°. OpenCV stores hue as 0–179, so red pixels have values near **0 and near 179**. We OR two masks together (0–9 and 170–179). In our sliders, if H min > H max, the range "wraps around" automatically.

**3. What is histogram equalization, and why did equalizing RGB channels separately distort the colours?**
Equalization spreads intensities over 0–255 using the cumulative histogram (CDF) as the mapping, which increases contrast. If R, G and B are equalized separately, each channel gets a different curve, so the R:G:B ratio, and therefore the hue, changes. We measured about a 60° average hue shift that way, against 0.1° when we equalized only the V channel of HSV.

**4. What is the difference between histogram equalization and CLAHE?**
Global equalization uses one mapping for the whole image, so it can over-brighten some areas and amplify noise. CLAHE divides the image into tiles and equalizes each one (adaptive, giving better local contrast). It also clips the histogram at a limit so noise isn't amplified. We applied it to the L channel of LAB so colours stay the same.

**5. Which filter is best for salt-and-pepper noise, and why?**
The **median filter**. Salt-and-pepper pixels are extreme values (0 or 255), and an extreme value is almost never the median of its neighbourhood, so it gets replaced. Averaging filters like Gaussian only spread the noise around. The bilateral filter is best when we want to smooth while keeping edges sharp.

**6. Explain erosion, dilation, opening and closing. Why did you use opening followed by closing?**
- Erosion shrinks white regions; dilation grows them.
- Opening (erosion then dilation) removes small white specks but keeps the object's size.
- Closing (dilation then erosion) fills small black holes, for example from reflections, but keeps the size.

We first remove noise with opening and then fill holes with closing, which gives one clean blob per object (`outputs/part2/09_morphology.png`).

**7. How do you find the centre of an object?**
With **image moments**. M00 is the area, and the centroid is (M10/M00, M01/M00), the blob's centre of mass. It is more accurate than the centre of the bounding box for irregular shapes. The tracker also uses it.

**8. How does your shape detection work?**
`approxPolyDP` (the Douglas–Peucker algorithm) simplifies the contour into a polygon, with a tolerance of 4 % of the perimeter.
- 3 vertices: triangle.
- 4 vertices: square or rectangle (decided by the width/height ratio).
- Many vertices with circularity 4πA/P² above 0.8: circle.

It was 100 % correct on our synthetic shapes, but it gives meaningless labels on natural objects like fruit.

**9. How does your tracker work, and when does it fail?**
Each frame, every detection is matched to the nearest existing track of the same colour, within 80 px. Unmatched detections get a new ID, and tracks missing for more than 10 frames are deleted. Each track keeps its recent centroids, and drawing them gives the motion trail. It fails when two same-coloured objects cross or when an object is hidden for a long time. Our Kalman tracker (question 18) fixes most of that: ID switches fell from 30 to 13.

**10. What is YOLO, and why did you choose YOLO11n?**
YOLO is a single-stage CNN detector: one pass through the network predicts all the boxes and classes, so it is fast. We chose the *nano* version (about 2.6 M parameters, 5.4 MB) because it runs on a laptop CPU, at about 25 FPS at 640 px on our test CPU. YOLO11n replaced YOLOv8n: it is 17 % smaller, just as fast, and its pre-trained model finds more objects. It is pre-trained on COCO's 80 classes, so we didn't need to train it.

**11. How do you find the colour of an object detected by YOLO?**
We take the central 60 % of the box (to avoid background), resize it to 40×40 pixels and run **K-Means with k = 3**, written in NumPy. The largest cluster is the dominant colour. We convert its centre to HSV and name it from hue, saturation and value. If the largest cluster is gray or black (windows, tyres) and a coloured cluster holds at least 25 % of the pixels, we report the coloured one.

**12. Which method is better, classical or YOLO?**
It depends on the job.
- **Classical** is about **6× faster** (≈150 vs ≈25 FPS on our test CPU). It needs no training and finds *any* object of a chosen colour, with F1 = 1.00 on clean scenes. But clutter fools it (F1 = 0.36).
- **YOLO** knows *what* things are and kept finding 58–100 % of objects in real photos when lighting changed. But it knows only the 80 COCO classes (it finds only about 40 % of our circles and triangles), and its colour labels change with lighting.

The best system is a hybrid: YOLO for *what*, HSV with white balance for *colour*.

**13. How did you measure accuracy? What are IoU, precision, recall and F1?**
We generated 40 synthetic scenes per condition with known object positions (ground truth). A detection is correct if its **IoU** (overlap area ÷ combined area) with a true object is at least 0.5 *and* the colour is right.
- **Precision** = correct detections ÷ all detections.
- **Recall** = correct detections ÷ all real objects.
- **F1** is the harmonic mean of the two.

We used F1 to compare 6 methods under 7 conditions, repeating the test on 3 independent test sets and reporting mean ± standard deviation.

**14. What did you implement from scratch, and how did it compare with OpenCV?**
We wrote RGB→HSV, RGB→Gray, histogram equalization, K-Means and a heat-map colour map using only NumPy. The outputs match OpenCV on 100 % of pixels (within ±1). OpenCV is much faster: about 500× for HSV conversion and about 4× for equalization. It is optimised C++ using SIMD instructions and multiple threads, while our NumPy version creates many temporary arrays.

**15. What are the main limitations, and what would you do next?**
- Most accuracy numbers come from synthetic scenes; only one real photo is hand-labelled.
- The fine-tuned YOLO model was trained and tested on the same kind of synthetic images, so its scores are optimistic.
- Colour boundaries are chosen by hand, and no single combination of our improvements is best in every condition.
- ONNX Runtime did not speed up YOLO on our CPU.

Next steps:
- Label 50+ real photos with `annotate.py` and report mAP.
- Fine-tune YOLO on real photos, including partly hidden and dark objects.
- Choose the enhancement steps automatically for each frame.

**16. How do the adaptive thresholds work?**
Instead of a fixed `V_min`, we take the 90th percentile of V in the frame and use 25 % of it (limited to 20–100). A dark frame gets a low `V_min`, so dark objects are still found. `S_min` is 60 % of the **Otsu** threshold of the S channel, which separates gray background from coloured objects. Low-light F1 went from 0.32 to 1.00.

**17. What does the clutter filter measure?**
Two region features for each blob: **solidity** = area ÷ convex-hull area (a real object is solid, clutter is ragged) and **texture** = mean |Laplacian| after blurring (a real object is smooth). The texture limit rises with the estimated noise level, so noisy images are not rejected. F1 on cluttered backgrounds roughly doubled (0.36 → 0.67).

**18. What is a Kalman filter, and why is it better than the centroid tracker?**
It keeps a **state** (x, y, vx, vy) for each object. Each frame it **predicts** where the object will be from its velocity, then **corrects** the prediction with the measured centroid, weighting the two by their uncertainties. Matching uses the predicted position, and the **Hungarian algorithm** finds the best one-to-one assignment. During occlusion the prediction keeps moving the track, so the same ID is kept when the object reappears: identity switches fell from 30 to 13.

**19. What is MOTA?**
Multiple Object Tracking Accuracy = 1 − (missed + false positives + ID switches) ÷ number of ground-truth objects. It counts both detection errors and identity errors in one number.

**20. How did you fine-tune YOLO?**
**Transfer learning**: we started from the COCO weights and trained for 25 epochs on 400 synthetic images labelled with our four shapes (YOLO format: class, centre x, centre y, width, height, all normalised). The early layers already detect edges and textures, so a small dataset is enough. Validation mAP@0.5 was 1.00; F1 on cluttered test scenes went from 0.01 (COCO model) to 1.00.

**21. Why name colours in CIELAB?**
CIELAB is **perceptually uniform**, so the distance between two colours matches how different they look. We name a colour by its nearest prototype, giving lightness L a low weight so that a dark red is still close to red. In low light this was correct for 94 % of objects against 57 % for the HSV rules. It was also slightly better under a colour cast (81 % against 75 %). In the other conditions the HSV rules were better, because paler colours land nearer the wrong prototype.

**22. Did ONNX make YOLO faster?**
No. On our CPU it was 47.5 ms per frame against 40 ms for PyTorch. Modern PyTorch is already well optimised for CPUs, and our ONNX export uses a fixed 640×640 input. Running YOLO only every 2nd frame (with the Kalman filter predicting in between) gave a real speed-up: 40 instead of 25 FPS.

---

### Quick-fire follow-ups (one-line answers)

| Question | Answer |
|---|---|
| Why does OpenCV use BGR? | Historical: early camera and Windows bitmap formats stored pixels as BGR. |
| Why must the kernel size be odd? | So the kernel has a centre pixel. |
| What does gamma > 1 do (our formula)? | Brightens dark regions: out = 255·(in/255)^(1/γ). |
| What is the Gray-World assumption? | The average colour of a scene is gray, so channel means should be equal. |
| What is PSNR? | 10·log10(255²/MSE) in dB; higher means closer to the original. |
| Why pseudo-colour? | People see thousands of colours but only about 30 gray levels. |
| What is NMS? | It removes overlapping duplicate boxes, keeping the most confident one. |
| What is a LUT? | A precomputed table of 256 outputs, one per input value; very fast point operations. |
| Why blur before thresholding? | It removes single noisy pixels that would become false blobs. |
| What is the colour of a pixel with S = 0? | Gray (or white/black depending on V); its hue is undefined. |

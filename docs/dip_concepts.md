# Every DIP Concept in This Project, in Simple Words

This is the one-page viva guide. Each concept has three parts: **what it is**, **why we used it**, and **where it is in the code**. Longer explanations with figures are in [part1_concepts.md](part1_concepts.md), [part2_concepts.md](part2_concepts.md) and [part3_evaluation.md](part3_evaluation.md).

---

## A. Image basics

**1. Digital image.** A grid of pixels. A grayscale image is a 2-D array; a colour image is a 3-D array (height × width × 3). We use 8-bit values from **0 (dark) to 255 (bright)**, stored as `uint8`.

**2. BGR vs RGB.** OpenCV stores channels in the order **B, G, R**, while Matplotlib and Streamlit expect **R, G, B**. If we forget to convert, red and blue swap places. We convert only when displaying (`utils.bgr_to_rgb`).

**3. Look-up table (LUT).** For an 8-bit image there are only 256 possible input values. So we compute the output for each value once, store it in a 256-entry table, and replace each pixel with `table[pixel]`. This is very fast. Gamma correction, equalization and pseudo-colour all use LUTs.

## B. Colour models (Part 1)

**4. RGB.** An additive model: the amount of red, green and blue light. It is natural for cameras and screens. Its problem is that **brightness is mixed into all three channels**, so a shadow changes R, G and B together.

**5. HSV.** **Hue** is which colour, as an angle on the colour wheel. **Saturation** is how pure the colour is, from gray to vivid. **Value** is brightness, equal to max(R, G, B).
- OpenCV stores hue as **0–179** (degrees ÷ 2) so it fits in one byte.
- **Red sits at both ends** (0 and 179), so detecting red needs two ranges.
- Lighting mostly changes V, so **H stays stable**. This is why we detect colours in HSV.
- Code: `colour_processing.convert_colour_spaces`, and `bgr_to_hsv_scratch` (our own version).

**6. LAB (CIELAB).** L is lightness, a goes from green to red, and b goes from blue to yellow. It is **perceptually uniform**: equal numeric differences look like equal colour differences to people. We enhance only **L**, so colours (a, b) don't change.

**7. YCrCb.** Y is luma (brightness), Cr is the red difference and Cb is the blue difference. JPEG and video store Cr and Cb at lower resolution because the eye is less sensitive to colour detail. It is also popular for skin detection.

**8. Grayscale.** One brightness channel: **Y = 0.299R + 0.587G + 0.114B**. The weights match the eye's sensitivity, which is highest for green and lowest for blue.

## C. Histograms (Part 1)

**9. Histogram.** A count of how many pixels have each intensity value.
- Dark image: counts crowded on the left.
- Bright image: counts on the right.
- Low contrast: a narrow peak.

**10. Histogram equalization.** It spreads the intensities over 0–255 using the **CDF** (cumulative histogram) as the mapping:
`new(k) = round((cdf(k) − cdf_min) / (N − cdf_min) × 255)`.
The result has an approximately flat histogram and higher contrast. We implemented it from scratch, and it matches OpenCV exactly.

**11. Why not equalize R, G and B separately?** Each channel gets a *different* mapping curve, so the R:G:B ratio changes, and that ratio *is* the hue. We measured an average **hue shift of about 60°** this way, against **0.1°** when equalizing only V of HSV.

**12. CLAHE (Contrast Limited Adaptive Histogram Equalization).**
- **Adaptive:** the image is split into tiles (8×8 grid) and each tile is equalized on its own, which improves *local* contrast.
- **Contrast limited:** histogram bins are clipped at `clipLimit` so noise in flat regions is not amplified.
- We apply it to the **L of LAB** only.

## D. Enhancement (Part 1)

**13. Gamma correction.** A power-law transform: `out = 255 · (in/255)^(1/γ)`. γ > 1 brightens dark areas and γ < 1 darkens. It is non-linear, so it affects shadows more than highlights.

**14. Contrast stretching.** A linear transform that maps the range [low, high] to [0, 255]. We take low and high as the **2nd and 98th percentiles**, so a few extreme pixels don't spoil the result.

**15. White balance (Gray-World).** This assumes the average colour of a scene is gray. So we multiply each channel by `mean_of_all / mean_of_that_channel`. This removes colour casts, such as the yellow tint from indoor lights.

## E. Filtering / noise (Part 1)

**16. Noise types.**
- **Gaussian noise:** small random changes to every pixel, like grain.
- **Salt-and-pepper noise:** random pure black and white pixels.

**17. Gaussian filter.** A weighted average where nearby pixels count more (a bell-shaped kernel). It reduces Gaussian noise but **blurs edges**.

**18. Median filter.** Takes the median of the neighbourhood (a non-linear filter). It is the **best choice for salt-and-pepper noise**, because an extreme value is never the median, and it keeps edges.

**19. Bilateral filter.** Weights each neighbour by **distance *and* colour similarity**. Pixels across an edge have very different colours, so they barely count, and edges stay sharp while flat areas are smoothed.

**20. Kernel size must be odd** (3, 5, 7…) so the kernel has a centre pixel.

**21. PSNR (Peak Signal-to-Noise Ratio).** `10·log10(255² / MSE)`, in dB. Higher means closer to the clean image. We use it to score the filters.

## F. Pseudo-colour (Part 1)

**22. Pseudo-colouring.** Maps each gray level to a colour (a heat map). People can tell apart only about 30 gray shades but thousands of colours, so hidden detail becomes visible. It is used in thermal cameras, CT/MRI scans and depth maps. A colour map is just **three LUTs** (one for B, one for G, one for R); our `pseudo_colour_scratch` builds a heat map by hand.

## G. Classical detection (Part 2A)

**23. Segmentation by thresholding.** `cv2.inRange(hsv, lower, upper)` produces a **binary mask**: white where a pixel's H, S and V are all inside the range. `S_min` rejects grayish pixels, where hue is meaningless; `V_min` rejects dark pixels.

**24. Pre-blurring.** A small Gaussian blur before thresholding removes single noisy pixels that would otherwise become tiny false blobs.

**25. Morphological operations.** These work on binary masks with a **structuring element** (we use a 5×5 ellipse).
- **Erosion** shrinks white regions and removes specks.
- **Dilation** grows white regions and fills gaps.
- **Opening** (erosion then dilation) removes small noise while keeping object size.
- **Closing** (dilation then erosion) fills small holes while keeping object size.

Our detector runs opening, then closing.

**26. Contours.** `cv2.findContours` traces the outer boundary of each white blob. We drop blobs below a **minimum area** as noise.

**27. Bounding box.** The smallest upright rectangle around a contour (`cv2.boundingRect`).

**28. Image moments and centroid.** M00 is the area. The centroid is `cx = M10/M00` and `cy = M01/M00`, the blob's centre of mass.

**29. Shape detection.** `approxPolyDP` (the **Douglas–Peucker** algorithm) simplifies the contour into a polygon with tolerance ε = 4 % of the perimeter.
- 3 vertices: triangle.
- 4 vertices: square or rectangle, decided by the aspect ratio of the **rotated** bounding box (`cv2.minAreaRect`), so a tilted rectangle is not mistaken for a square.
- Many vertices with **circularity = 4πA/P² > 0.8**: circle.

**30. Counting and labelling.** Each detection gets the colour of the mask it came from, plus its shape, for example "Red Circle". We then count detections per colour.

**31. Centroid tracking.** Each frame, new detections are matched to the **nearest existing track of the same colour** (if closer than 80 px).
- An unmatched detection starts a new ID.
- A track missing for more than 10 frames is deleted.
- Each track stores its last N centroids in a deque; drawing lines between them gives the **motion trail**.

## H. Deep learning (Part 2B)

**32. CNN object detection.** A convolutional neural network learns features (edges, textures, parts) from many labelled images instead of using hand-made rules.

**33. YOLO ("You Only Look Once").** A **single-stage** detector: one forward pass predicts all the boxes, classes and confidences, which makes it fast. **YOLO11n** (nano) has about 2.6 M parameters, a 6 MB file, and is pre-trained on **COCO** (80 classes).
- **Confidence threshold:** boxes scoring below it (we use 0.35) are dropped.
- **NMS (non-maximum suppression):** removes duplicate overlapping boxes, keeping the most confident one.

**34. K-Means clustering (for dominant colour).** We take the central 60 % of each box, resize it to 40×40 pixels and convert it to CIELAB. K-Means then groups the pixels into k = 3 colour clusters (in LAB, distance matches how different two colours look, so the lit and shaded parts of one object stay in the same cluster):
1. Pick k starting centres that are spread out (k-means++: each new centre is chosen far from the ones already picked).
2. Assign each pixel to its nearest centre.
3. Move each centre to the mean of its pixels.
4. Repeat until the centres stop moving.
5. Run it three times from different starts and keep the tightest result (smallest total squared distance), as `cv2.kmeans` does.

The **largest cluster** is the dominant colour. We wrote it in NumPy (`kmeans_numpy`).

**35. Naming a colour.** The cluster's centre is converted to HSV.
- Low V: **black**. Low S: **white** or **gray**.
- Otherwise the hue range decides: red, orange, yellow, green, cyan, blue, purple or pink.

The ranges are the same `COLOUR_RANGES` in `config.py` that the classical detector uses, so both pipelines give a hue the same name. Dark orange (V below 140) is called **brown**.

Code: `utils.hsv_to_colour_name`.

## I. Evaluation (Part 3)

**36. IoU (Intersection over Union).** Overlap area ÷ combined area of two boxes. We count a detection as correct if **IoU ≥ 0.5 and the colour is right**.

**37. TP, FP and FN.**
- **True positive:** a correct detection.
- **False positive:** a detection where there is no object, or with the wrong colour.
- **False negative:** a real object that was missed.

**38. Precision, recall and F1.**
- **Precision** = TP/(TP+FP): how many of our detections are right.
- **Recall** = TP/(TP+FN): how many of the real objects we found.
- **F1** = 2PR/(P+R): one balanced score.

**39. FPS (frames per second).** 1000 ÷ milliseconds per frame. About 25 FPS or more feels real-time.

**40. Ground truth from synthetic data.** We generate scenes ourselves, so we know exactly where every object is. This allows exact accuracy measurement without hand-labelling.

**41. Confusion matrix.** A table with the true colour in rows and the predicted colour in columns. The diagonal holds the correct answers; off-diagonal cells show *which* colours are mixed up (for us mostly orange → yellow, caused by clipping in bright light).

**42. Ablation study.** Remove (or add) one step of the pipeline at a time and measure the change. It shows which step is responsible for which part of the result.

**43. Mean ± standard deviation over repeated runs.** We repeat each test on 3 independent random test sets. A difference smaller than the standard deviation could be chance.

## I2. Improvements

**44. Adaptive thresholds.** Thresholds computed from each image instead of fixed: `V_min` from the 90th percentile of V, `S_min` from **Otsu's method** on S (Otsu chooses the threshold that best separates the histogram into two groups by maximising the between-class variance).

**45. Region features for the clutter filter.** **Solidity** = area ÷ convex-hull area. **Texture** = mean absolute **Laplacian** (second derivative) after smoothing. The noise level is estimated with **Immerkær's method**, a Laplacian-like kernel whose response on flat regions is pure noise.

**46. CIELAB colour naming.** Distance between colours in LAB (ΔE) approximates how different they look. We name a colour by the nearest prototype, with lightness given a low weight.

**47. Kalman filter.** A predictor–corrector for a state (x, y, vx, vy) under a constant-velocity model. **Predict:** x' = F·x. **Correct:** blend prediction and measurement using the **Kalman gain**, which depends on how much we trust each. It keeps tracks alive through short occlusions.

**48. Hungarian algorithm.** Finds the one-to-one assignment of tracks to detections with the smallest total distance (we use the `lap` library's Jonker–Volgenant version).

**49. ByteTrack.** A tracker built into Ultralytics that also matches **low-confidence** boxes in a second round, so partly hidden objects keep their track. In our test it gave the highest MOTA (0.89), but more ID switches than the Kalman tracker.

**50. MOTA.** 1 − (missed + false positives + ID switches) ÷ ground-truth objects.

**51. Transfer learning / fine-tuning.** Start from weights learned on a big dataset (COCO) and continue training on a small dataset of our own. The early layers (edges, textures) are reused.

**52. ONNX and frame skipping.** ONNX is a standard model file that ONNX Runtime can execute without PyTorch. Frame skipping runs the detector only every N frames and lets the Kalman filter predict the boxes in between.

## J. GUI (Part 4)

**41. Streamlit.** It turns a Python script into a web app. Every slider change **re-runs the script from the top** with the new values, which gives live updates. Results that are expensive to load (the YOLO model) are kept in memory with `@st.cache_resource`.

---

### The three sentences to remember
1. **We detect in HSV because hue stays almost unchanged when brightness changes**, while all three RGB values change together. Our tests show this clearly: in bright light RGB scores F1 = 0.00 and HSV scores 0.86.
2. **The classical method is fast (about 150 FPS on our test CPU) and explainable but knows only colour**, so same-coloured clutter fools it (the clutter filter halves that problem). **YOLO knows *what* objects are**, and after fine-tuning it scores 1.00 on cluttered scenes, but it is about 6× slower.
3. **Each improvement fixes a specific failure**: adaptive thresholds fix low light (0.32 → 1.00), white balance + CLAHE fix colour casts (0.68 → 0.96), and the Kalman filter halves identity switches. This links Part 1 processing to Part 2 detection.

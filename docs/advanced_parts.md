# The Five Most Advanced Parts, Explained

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

## 1. Kalman filter + Hungarian assignment (`tracking.py`)

### The problem
The original centroid tracker gives a detection the ID of the track whose **last** position is nearest. That fails in two cases:
- An object hides behind something for a few frames. When it comes back it has moved, so it is nearer to nothing and gets a **new ID**.
- Two objects of the same colour pass close to each other, and their IDs **swap**.

### The idea
Do not compare with where the object *was*. Compare with where it *should be now*.

A Kalman filter keeps, for every object, its position and its velocity, and how sure it is about both. Every frame it runs two steps:

1. **Predict:** move the object by its velocity. Uncertainty grows.
2. **Correct:** if the object was detected, move the estimate towards the detection. Uncertainty shrinks.

While the object is hidden, only the predict step runs, so the track keeps moving behind the occluder.

With many objects we must decide which detection belongs to which track. The **Hungarian algorithm** finds the one-to-one pairing with the smallest total distance. It never gives one detection to two tracks.

### The code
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

### Worked example
A ball moves 10 px per frame to the right: x = 100, 110, 120. Then it hides for 3 frames and reappears at x = 160.
- **Centroid tracker:** the last position is 120, 40 px away. With other balls nearby, a wrong match or a new ID is likely.
- **Kalman tracker:** it predicted 130, 140, 150 and 160 during and after the gap, so the distance is about 0. It keeps the same ID.

### The formulas
- Predict: x' = F x, P' = F P Fᵀ + Q
- Gain: K = P' Hᵀ (H P' Hᵀ + R)⁻¹
- Correct: x = x' + K (z − H x'), P = (I − K H) P'

If R is large compared to P', the detection is noisy, so K is small and we trust the prediction. If R is small, K is large and we trust the detection.

### Result
On 5 synthetic videos with an occluding bar (3150 ground-truth objects):

| Tracker | MOTA | ID switches |
|---|---|---|
| Centroid | 0.87 | 30 |
| Kalman | 0.87 | **13** |

The line counter depends on IDs. It counted **21 of 28** crossings near the occluder with Kalman, against **7** with the centroid tracker.

MOTA is the same because it is dominated by misses and false positives, which come from the *detector*. Both trackers get the same detections.

### Limits
- The constant-velocity model is wrong for sudden turns or bounces. The gate must then be wide enough.
- Q and R were set by hand, not learned.
- Two same-colour objects that cross *while both are hidden* can still swap. Appearance features (as in DeepSORT) would be the next step.

---

## 2. Adaptive S/V thresholds (`adaptive_sv` in `classical_detection.py`)

### The problem
HSV thresholding needs minimum saturation (S_min) and brightness (V_min). Each colour has its own fixed values in `config.py` (S 60–100, V 50–100), which work in normal light. At 30 % brightness the V of most objects falls below its limit, so **most objects are missed**: low-light recall was 0.20 and F1 0.32.

### The idea
Let the image set its own limits.
- **V_min:** look at how bright the bright pixels are (the 90th percentile of V) and take a quarter of that. A dark image gives a low limit and a bright image gives a high one.
- **S_min:** use **Otsu's method** on the S histogram. Otsu tries every threshold and keeps the one that best splits the pixels into two groups ("grayish" and "coloured"), that is, the one with the largest *between-class variance*. We take 60 % of it so weakly coloured objects are kept.
- Both values are clipped (V_min to 20–100 and S_min to 40–110), so a strange image cannot push them to 0.

### The code
```python
def adaptive_sv(hsv, v_ratio=0.25, s_ratio=0.60):
    v_min = int(np.clip(v_ratio * np.percentile(hsv[..., 2], 90), 20, 100))
    otsu, _ = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    s_min = int(np.clip(s_ratio * otsu, 40, 110))
    return s_min, v_min
```

### Worked example
- **Normal light** (test scene 100): the 90th percentile of V is 240, so V_min = 0.25 × 240 = 60, which is within the range of our fixed values (50–100).
- **Low light** (image at 30 % brightness, test scene 100): the 90th percentile is 77, so V_min = 0.25 × 77 ≈ 19, which is clipped to **20**. With the fixed limits of 50–100, most of the darkened objects are rejected; with 20 they pass.

### Why a percentile and not the mean?
The mean depends on how much background there is. A big dark background lowers the mean even when the objects are bright. The 90th percentile measures "how bright is the brightest part of the scene", which follows the lighting, and it ignores the top 10 % so a few specular highlights do not move it.

### Result
| Condition | Fixed thresholds | Adaptive |
|---|---|---|
| Low light | 0.32 | **1.00** |
| Shadow | 0.96 | 0.97 |
| Normal | 1.00 | 0.97 (with the clutter filter) |

The ratios 0.25 and 0.60 were chosen on separate **tuning scenes** (seeds 5000 and up), not on the test scenes (seeds 100, 1100 and 2100).

### Limits
- Otsu assumes the S histogram has two peaks. In an image that is almost all coloured, or almost all gray, there is only one peak and the threshold is less meaningful. The clipping limits protect us.
- Adaptive thresholds fix **brightness** only. A **colour cast** moves the hue itself, so they do not help there (0.68 → 0.63). White balance (Gray-World) does (0.96).

---

## 3. Clutter filter (`filter_clutter`, `noise_sigma`)

### The problem
On a busy background (leaves, carpet, posters), small patches have the same hue as our target colour. HSV thresholding finds them all, so precision drops to 0.23 and F1 to 0.36.

### The idea
A real object is a **solid** blob with a **smooth** surface. Clutter is ragged and textured. We measure both and reject regions that fail.

1. **Solidity** = contour area ÷ convex-hull area. The convex hull is the "rubber band" around the shape. A disc or square has solidity about 1. A star, a branch or a scribble has much less. We keep regions with solidity ≥ 0.75.
2. **Texture** = the mean absolute **Laplacian** inside the region, after a 9 × 9 Gaussian blur. The Laplacian is the second derivative. It is near 0 on flat colour and large where the intensity changes quickly (fine detail). We erode the region by 7 px first, so the object's own outline is not counted as texture.
3. **Noise-aware limit.** Image noise also makes the Laplacian large, so on a noisy photo *every* object would look textured. We therefore estimate the noise level σ with **Immerkær's method** and raise the limit: max texture = 0.8 + 0.06 × σ.

### Immerkær's noise estimate
A 3 × 3 kernel that is the difference of two Laplacians:

```
 1 -2  1
-2  4 -2
 1 -2  1
```

It gives 0 on flat areas, ramps and even smooth curves, so what remains is mostly noise. σ = √(π/2) × sum(|response|) / (6 (W−2)(H−2)).

### The code
```python
max_texture = texture_base + texture_per_noise * noise_sigma(gray)        # 0.8 + 0.06 * sigma
smooth_lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (9, 9), 0), cv2.CV_32F))
for d in detections:
    f = region_features(d["contour"], smooth_lap)       # solidity and texture
    if f["solidity"] >= min_solidity and f["texture"] <= max_texture:
        kept.append(d)
```

### Result
| Condition | Plain HSV | + clutter filter (ablation) | HSV improved (adaptive + filter, 3 runs) |
|---|---|---|---|
| Cluttered background | 0.36 (precision 0.23) | **0.70** | 0.67 (precision 0.64) |
| Noise (σ = 25) | 1.00 | 0.99 | 0.96 |

Without the noise term, the filter would reject real objects in noisy images.

### Limits
- A textured real object (a patterned shirt) or a non-convex one (a hand, a banana seen from the side) can be rejected.
- Recall falls a little (0.81 → 0.71 for "HSV improved") because some real objects touch clutter of the same colour and merge into one ragged blob.
- The ablation shows the improvements interact: "enhancement + adaptive + clutter filter" all together scores only 0.57 on clutter, because CLAHE boosts texture. So we choose per condition.

---

## 4. K-Means in CIELAB for the colour of a YOLO box (`dominant_colour`, `kmeans_numpy`)

### The problem
YOLO tells us *what* an object is ("car") and *where* it is, but not its colour. The box also contains background, windows, tyres and shadows, so the average colour of the box is a muddy mix.

### The idea
Find the main colour groups inside the box and report the biggest one.

1. **Crop the central 60 %** of the box. The corners are usually background.
2. **Resize the crop to 40 × 40** (1600 pixels), so it is fast on a CPU.
3. **Convert to CIELAB.** In LAB, the straight-line distance between two colours roughly matches how different they *look*. A lit and a shaded part of the same red car are close in LAB, so they fall into one group.
4. **K-Means with k = 3** (our NumPy implementation). The groups are usually object colour, highlight/shadow and leftover background.
5. **Biggest cluster wins**, with one rule: if it is white, gray or black but a coloured cluster has at least 25 % of the pixels, report the coloured one ("Red Car", not "Gray Car" because of the windows).
6. **Name the colour:** by HSV hue bands, or by the nearest CIELAB reference colour (ΔE, the Euclidean distance in LAB).

### K-Means, step by step
1. Choose k starting centres with **k-means++**. The first centre is a random pixel. Each next centre is chosen with probability proportional to D², its squared distance to the nearest centre already chosen. So the starting centres are spread out.
2. Give every pixel to its nearest centre.
3. Move every centre to the mean of its pixels.
4. Repeat steps 2–3 until the centres move less than 0.5 or 20 rounds have passed.
5. Do all this **3 times** and keep the result with the smallest **inertia** (the sum of squared distances to the centres).

Our scratch-vs-OpenCV test found that with plain random starts, two centres sometimes landed in the same colour, which merged two real colours into one cluster. k-means++ with 3 attempts fixed this: 0 failures in 200 trials.

### The code (the vectorised part)
```python
d2 = (p**2).sum(1)[:, None] - 2 * pixels @ centres.T + (c**2).sum(1)[None, :]   # |p-c|² for all pairs
labels = d2.argmin(axis=1)
counts = np.bincount(labels, minlength=k)
sums = np.stack([np.bincount(labels, weights=pixels[:, c], minlength=k) for c in range(3)], axis=1)
centres = sums / counts[:, None]
```

|p − c|² = |p|² − 2 p·c + |c|² turns the distance computation into one matrix product, which NumPy runs in optimised C code. Our K-Means takes about **4–5 ms** per box, against 0.7 ms for `cv2.kmeans`, and gives the same clusters (tested on 10 data sets).

### Result
Colour naming accuracy when the true box is given (Table 5):

| Condition | HSV hue rules | CIELAB distance |
|---|---|---|
| Normal | **100 %** | 87 % |
| Low light | 57 % | **94 %** |
| Bright light | **86 %** | 59 % |
| Colour cast | 75 % | **81 %** |

So **neither naming method is best everywhere**. In the dark, hue becomes unreliable (as V and S drop, hue is computed from tiny differences), but LAB still separates colours. In bright light, colours get washed out towards white, and LAB distance then calls pale colours "white" or "gray".

### Limits
- k = 3 is fixed. A striped or multi-coloured object gets only its biggest colour.
- The CIELAB reference colours are hand-picked. Learning them from labelled photos would be better.
- The "central 60 %" rule fails for thin objects (a bicycle frame), where the centre is mostly background.

---

## 5. Transfer learning: fine-tuning YOLO11n (`train_custom_yolo.py`)

### The problem
The pre-trained YOLO11n knows the 80 COCO classes (person, car, cup, ...). Our synthetic test scenes contain coloured **circles, squares, triangles and rectangles**, which are not COCO classes. So the COCO model finds only some of them (normal scenes: precision 0.98 but recall 0.39, F1 0.56) and almost nothing in noise or clutter (F1 0.03 and 0.01).

### The idea
Training a detector from zero needs hundreds of thousands of labelled images and a GPU. But the early layers of a trained network detect general things (edges, corners, colour blobs, textures) that are useful for *any* images. So we **keep the trained weights and continue training on our own small data set**: transfer learning.

### How
1. Generate **400 training and 80 validation** synthetic scenes with known boxes, from seeds 20000 and up (separate from the test seeds). Write them in YOLO format: one `.txt` line per object, `class cx cy w h`, normalised to 0–1.
2. Start from `yolo11n.pt` (COCO weights) and train for **25 epochs** at 416 px, batch 16, on the **CPU** (about 15–30 minutes).
3. Save the result as `models/yolo11n_shapes.pt` (5.5 MB). The GUI and the evaluation can use either model.

```python
model = YOLO("yolo11n.pt")                 # start from COCO weights
model.train(data="shapes.yaml", epochs=25, imgsz=416, batch=16, device="cpu")
```

The class names come from the shapes. The **colour still comes from K-Means**, so the network does not need a class for every colour–shape pair.

### Result
| Condition | YOLO (COCO) | YOLO fine-tuned | HSV improved |
|---|---|---|---|
| Normal | 0.56 | **1.00** | 0.97 |
| Cluttered background | 0.01 | **1.00** | 0.67 |
| Low light | 0.04 | 0.57 | **1.00** |
| Bright light | 0.49 | **0.88** | 0.86 |
| Colour cast | 0.26 | 0.71 | 0.63 (0.96 with enhancement) |

On clutter, the network uses *shape and context*, not colour alone, so it ignores same-coloured background patches that fool HSV thresholding.

In low light, the fine-tuned model has precision = recall = 0.57. It finds every box, but the K-Means colour is wrong, because the HSV naming is right for only 57 % of dark objects (Table 5). The problem is the colour step, not the detector.

### Limits (say these yourself in the viva)
- The model was trained and tested on the **same kind** of synthetic images (different seeds, same generator). F1 = 1.00 measures learning *this* task, not real-world accuracy.
- It knows only four shapes. For real objects we use the COCO model.
- It misses more partly hidden objects than colour thresholding (351 against 136 misses in the tracking test), although its MOTA is the same (0.87) because it makes far fewer false positives. ByteTrack lowers the misses to 266 (MOTA 0.89).
- Upgrading from YOLOv8n to YOLO11n did not change the fine-tuned F1 (both 0.87 on average), because the remaining errors are colour-naming errors. It did make the model 17 % smaller and cut tracking misses from 967 to 351.
- The next step is to fine-tune on 50+ real labelled photos, which `annotate.py` can produce.

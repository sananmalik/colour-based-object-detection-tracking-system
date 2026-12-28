# Part 2: Object Detection, Concepts in Simple Words

Code: `classical_detection.py` (Part A) and `yolo_detection.py` (Part B). Figures are in `outputs/part2/`.

---

## A) Classical DIP approach

### The pipeline (`08_classical_pipeline.png`)
```
frame → Gaussian blur → HSV → inRange mask → opening → closing → contours
      → area filter → bounding box + centroid + shape → label & count → tracker
```

### 1. HSV thresholding (`threshold_hsv`, `colour_mask`)
- `cv2.inRange(hsv, lower, upper)` returns a **binary mask**. A pixel is white (255) if all three of its H, S and V values fall inside the range, and black (0) otherwise.
- **Hue** picks the colour. **S_min** rejects grayish pixels (on those, hue is random noise). **V_min** rejects very dark pixels.
- **Red wraps around** the hue circle (0–9 *and* 170–179), so we OR two masks together. Our sliders handle this automatically: if H min > H max, the range wraps.
- Default ranges (OpenCV units, H = degrees ÷ 2):

| Colour | Hue range |
|---|---|
| red | 0–9 and 170–179 |
| orange | 10–21 |
| yellow | 22–34 |
| green | 35–85 |
| cyan | 86–94 |
| blue | 95–128 |
| purple | 129–160 |
| pink | 161–169 |

- **Why blur first?** Single noisy pixels would pass the threshold and create tiny false blobs.

### 2. Morphological operations (`morph`, `09_morphology.png`)
A small shape called a **structuring element** (kernel) slides over the mask. We use a 5×5 ellipse.

| Operation | Rule | Effect |
|---|---|---|
| **Erosion** | Keep a white pixel only if the *whole* kernel fits inside white | Shrinks objects, deletes specks |
| **Dilation** | Turn a pixel white if *any* pixel under the kernel is white | Grows objects, fills gaps |
| **Opening** | Erosion → dilation | Removes small noise; object size stays about the same |
| **Closing** | Dilation → erosion | Fills small holes (from reflections or highlights); size stays about the same |
| **Gradient** | Dilation − erosion | Gives the outline |

Our detector runs **opening first, then closing**: remove the specks, then fill the holes.

### 3. Contours, area filter, centroid (`find_objects`)
- `cv2.findContours(..., RETR_EXTERNAL, ...)` returns the outer boundary of each white blob.
- **Area filter:** blobs smaller than `min_area` (default 500 px) are treated as noise.
- **Bounding box:** `cv2.boundingRect`, the smallest upright rectangle around the contour.
- **Centroid** from **image moments**: `M00` = area, `cx = M10/M00`, `cy = M01/M00`. This is the blob's "centre of mass".

### 4. Shape detection (`classify_shape`)
- `cv2.approxPolyDP` (the **Douglas–Peucker** algorithm) simplifies the contour into a polygon. Its tolerance ε is 4 % of the perimeter.
- The number of vertices gives the shape:

| Vertices | Shape |
|---|---|
| 3 | triangle |
| 4 | square if the sides of the rotated box (`cv2.minAreaRect`) are about equal, otherwise rectangle |
| 5 | pentagon |
| many, with circularity > 0.8 | circle |

- **Circularity** = 4πA / P². It equals 1 for a perfect circle and is about 0.785 for a square.
- **Limitation:** this works on clean, man-made shapes. Real objects such as fruit get labels like "Yellow Pentagon" (see `10_classical_detection.png`). That is an honest weakness to mention.

### 5. Counting and labelling
Each detection gets a colour (from whichever mask found it) and a shape, giving labels like "Red Circle". `count_by_colour` counts the detections of each colour, for example `{red: 2, blue: 2, ...}`.

### 6. Tracking with motion trails (`CentroidTracker`, `11_tracking.png`)
- Each frame, every new detection is matched to the **nearest existing track of the same colour**, if the distance is under 80 px (greedy nearest-neighbour matching).
- A detection with no match starts a new track with a new **ID**.
- A track that is unseen for more than 10 frames is deleted.
- Each track stores its last *N* centroids in a `deque`. Drawing lines between them gives the **motion trail**, which gets thinner for older points.
- Test result: 3 balls over 150 frames gave exactly **3 IDs**, with no ID switches.
- It is simple and fast, but it can mix up IDs when two same-coloured objects cross. The Kalman tracker in `tracking.py` is the upgrade: 13 ID switches instead of 30 in the Part 3 test.

### 6b. Line-crossing counter (`counting.py`)
- A line is drawn across the video (vertical or horizontal, position set in the app).
- For every tracked object we compute on which **side** of the line its centroid lies, with the sign of the 2-D cross product: `(B.x - A.x)(P.y - A.y) - (B.y - A.y)(P.x - A.x)`.
- When the side of the **same track ID** changes between two frames, the object has crossed the line. The new sign gives the direction (for a vertical line: left to right or right to left).
- Each track is counted **at most once per direction**, so an object that wobbles on the line is not counted again and again.
- Counting needs track IDs. Without them we cannot know that the object left of the line in one frame is the same object right of it in the next frame.
- The counts per colour and every crossing (frame, track ID, colour, direction) can be downloaded as CSV.

## B) Deep-learning approach

### 7. YOLO11n (`YOLODetector`)
- **YOLO = "You Only Look Once".** One forward pass of a CNN predicts every box and class at once. That makes it a **single-stage detector**, faster than two-stage detectors like Faster R-CNN.
- **11n = "nano"**: about 2.6 M parameters and a 6 MB file, small enough to run on a laptop CPU. It is pre-trained on **COCO**, which has 80 classes (person, car, bus, bottle, orange, …).
- The output for each object is a **class**, a **confidence** score (0–1) and a **box**. Boxes with confidence below `conf` (0.35) are dropped. **NMS** (non-maximum suppression) removes duplicate overlapping boxes.
- On our CPU it took about **30–60 ms per image**. On your laptop, see Part 3.

### 8. Dominant colour with K-Means (`dominant_colour`, `kmeans_numpy`)
- Only the **central 60 %** of the box is kept, because the corners are usually background. It is resized to 40×40, giving 1600 pixels, and converted to **CIELAB**, where distance matches how different two colours look.
- **K-Means (k = 3)** groups the pixels into 3 colour clusters:
  1. Pick 3 starting centres with **k-means++**: the first is a random pixel; each next one is a random pixel chosen with probability proportional to its squared distance from the nearest centre so far. The starting centres are therefore spread over different colours.
  2. Assign every pixel to its nearest centre.
  3. Move each centre to the mean of its pixels.
  4. Repeat until the centres stop moving.
  5. Do steps 1–4 **three times** from different starts and keep the result with the smallest total squared distance (inertia). `cv2.kmeans` does the same (`attempts=3`, `KMEANS_PP_CENTERS`).
- Why steps 1 and 5 matter: with plain random starts, two centres can begin inside the same colour. K-Means then splits that colour in two and merges two other colours. Our test (`tests/test_scratch_vs_opencv.py`) found this happening; with k-means++ and three attempts it did not happen in 200 of 200 trials.
- The **largest cluster** gives the dominant colour. Its centre is converted back to BGR, then to HSV, and named with hue rules (`hsv_to_colour_name` in `utils.py`). Low saturation means white, gray or black.
- If the largest cluster is white, gray or black (windows, tyres, shadows) and a *coloured* cluster holds at least 25 % of the pixels, we report the coloured one. That is why a red car with dark windows is still "Red Car".
- We wrote K-Means **from scratch in NumPy** (about 4–5 ms per box with 3 attempts) and also wired in `cv2.kmeans` (about 0.7 ms) for comparison. `12b_kmeans_palettes.png` shows the 3 clusters found in each box.

### 9. Colour filtering (`filter_detections`, `13_colour_filter.png`)
After labelling, we keep only the detections whose colour is in the user's list, for example "show me only blue objects". YOLO can also be restricted to certain classes (`classes=[...]`).

## Classical vs. YOLO: first observations (measured properly in Part 3)

| | Classical HSV | YOLO11n + K-Means |
|---|---|---|
| What it finds | *Any* object of a chosen colour | Only the 80 COCO classes |
| Knows *what* the object is | No | Yes (car, bottle, person) |
| Speed on CPU | Very fast (~5 ms/frame for 6 colours) | Slower (~30–60 ms/frame) |
| Training / data needed | None, only threshold tuning | Pre-trained on 118k COCO images |
| Weak points | Lighting, shadows, same-coloured background | Unknown objects ("Red Frisbee" for a red circle), small objects |
| Explainability | Every step is visible | Black box |

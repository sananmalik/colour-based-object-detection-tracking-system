# Project Report Structure

Suggested length: **15–25 pages**, plus an appendix. Number every figure and table and refer to them in the text ("as shown in Fig. 5…"). All figures and tables already exist in `outputs/`.

---

## Front matter
- **Title page:** project title, course (Digital Image Processing), class (CS 5A), team names and roll numbers, instructor's name, university, date
- **Declaration / acknowledgement** (optional; follow your department's format)
- **Table of contents**, list of figures, list of tables

## Abstract (150–250 words, one paragraph)
Cover four things, in this order:
1. **Problem:** detecting and tracking objects by colour is sensitive to lighting.
2. **Method:** a classical DIP pipeline (HSV thresholding with adaptive thresholds, morphology, contours, moments, a clutter filter and a Kalman tracker) and a deep-learning pipeline (YOLO11n, pre-trained and fine-tuned, + K-Means dominant colour named in CIELAB), plus a colour-processing module with from-scratch implementations and a Streamlit GUI.
3. **Results, with numbers:**
   - HSV keeps F1 = 0.86 in bright light, where RGB thresholding drops to 0.00.
   - Adaptive thresholds raise low-light F1 from 0.32 to 1.00; Gray-World + CLAHE raise colour-cast F1 from 0.68 to 0.96.
   - The clutter filter roughly doubles F1 on cluttered backgrounds (0.36 → 0.67); fine-tuned YOLO reaches 1.00 there.
   - The Kalman tracker halves identity switches (30 → 13).
   - Classical runs about 6× faster than YOLO11n on a CPU (about 150 against 25 FPS).
4. **Conclusion:** the two are complementary, so a hybrid is recommended.

**Keywords:** colour image processing, HSV, morphological operations, object tracking, YOLO11, K-Means.

## 1. Introduction (1.5–2 pages)
- 1.1 **Background:** why colour matters (robotics, industrial sorting, traffic, sports analytics), and the lighting problem.
- 1.2 **Problem statement:** one paragraph.
- 1.3 **Objectives:** the five numbered objectives (Part 1 to Part 4 plus the comparison).
- 1.4 **Scope:** CPU-only, 8 preset colours (6 in the test scenes), COCO classes, synthetic plus real test images.
- 1.5 **Report organisation:** one sentence per chapter.

## 2. Literature Review (2–3 pages)
Summarise each topic in 1–2 paragraphs and cite it:
- 2.1 **Colour models:** RGB, HSV [Smith 1978], CIELAB, YCrCb; why HSV/LAB suit segmentation [Gonzalez & Woods].
- 2.2 **Contrast enhancement:** histogram equalization, AHE/CLAHE [Pizer 1987; Zuiderveld 1994], gamma correction, colour constancy and Gray-World [Buchsbaum 1980].
- 2.3 **Noise filtering:** Gaussian, median, bilateral [Tomasi & Manduchi 1998].
- 2.4 **Colour segmentation and morphology:** thresholding, mathematical morphology [Serra 1982], contour following [Suzuki & Abe 1985], polygon approximation [Douglas & Peucker 1973].
- 2.5 **Object tracking:** centroid / nearest-neighbour tracking, Kalman filter, SORT [Bewley 2016].
- 2.6 **Deep-learning detection:** two-stage vs one-stage detectors, YOLO [Redmon 2016], YOLO11 [Jocher 2024], the COCO dataset [Lin 2014].
- 2.7 **Clustering for colour:** K-Means [MacQueen 1967; Lloyd 1982].
- 2.8 **Research gap / our contribution:** a side-by-side, *measured* comparison of classical and deep approaches on the same conditions, with every DIP step implemented and explained.

## 3. Methodology (5–7 pages)
- 3.1 **System overview:** a block diagram of the four parts and the module/file structure.
- 3.2 **Tools:** Python 3, OpenCV, NumPy, Matplotlib, Streamlit, Ultralytics; laptop CPU specification.
- 3.3 **Colour image processing module**, giving the formula for each operation:
  - 3.3.1 Colour-space conversion (include the RGB→HSV formula)
  - 3.3.2 Histograms and equalization (CDF formula; RGB vs V-channel)
  - 3.3.3 Enhancement (gamma, contrast stretching, CLAHE, Gray-World)
  - 3.3.4 Filtering (Gaussian, median, bilateral; PSNR)
  - 3.3.5 Pseudo-colouring
  - 3.3.6 From-scratch implementations and how they were verified
- 3.4 **Classical detection and tracking:** pipeline figure (Fig: `08_classical_pipeline.png`), HSV range table (hue range and S/V minimums of each colour), morphology, contours and area filter, moments and centroid, shape classification rules, tracker algorithm (pseudo-code).
- 3.5 **Deep-learning detection:** YOLO11n settings (confidence 0.35, input 640, CPU), the dominant-colour algorithm (K-Means pseudo-code, centre crop, chromatic preference) and colour naming rules.
- 3.6 **Evaluation design:**
  - synthetic scene generator and its ground truth
  - the 7 conditions (table)
  - the 6 methods, including the two classical improvements and the fine-tuned YOLO model (how the training data was generated)
  - 3 repeated runs (mean ± std)
  - metrics (IoU, precision, recall, F1, confusion matrix, MOTA, FPS)
  - the tracking videos with an occluder
  - the hand-labelled photo (`annotate.py`)
  - the real-photo robustness protocol
- 3.7 **GUI design:** the pages and their features, with screenshots.

## 4. Results and Discussion (5–7 pages)
- 4.1 **Colour processing results:** Figs 01–07; the hue-shift numbers; the from-scratch vs OpenCV table (speed and agreement).
- 4.2 **Classical detection results:** Figs 08–11; counts on the test image; tracking IDs.
- 4.3 **YOLO results:** Figs 12, 12b and 13; example labels; failure cases ("Red Frisbee", "Yellow Orange" for a lemon).
- 4.4 **Comparison:**
  - Table 1 (F1 by condition) with Fig 17
  - detection counts (Fig 19)
  - speed (Table 2, Fig 18)
  - HSV vs RGB stability (Fig 16)
  - real-photo robustness (Table 8, Fig 20) and the hand-labelled photo (Table 7)
  - colour confusion (Fig 21) and colour naming HSV vs CIELAB (Table 5, Fig 24)
  - ablation study (Table 4, Fig 22)
  - tracking: MOTA and ID switches (Table 6, Fig 23)
- 4.5 **Discussion:** why each method wins or loses (copy and adapt the points in `docs/part3_evaluation.md` §3), and the summary "which method when" table.
- 4.6 **GUI:** screenshots of the seven pages.

## 5. Conclusion and Future Work (1–1.5 pages)
- 5.1 **Conclusion:** answer each objective in one or two sentences, with numbers.
- 5.2 **Limitations:** see `docs/part3_evaluation.md` §4.
- 5.3 **Future work:** see `docs/part3_evaluation.md` §5.

## References
These are suggested references (IEEE style). Check each against your department's required style before submitting.

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
2. A. R. Smith, "Color gamut transform pairs," *ACM SIGGRAPH Computer Graphics*, vol. 12, no. 3, pp. 12–19, 1978.
3. S. M. Pizer *et al.*, "Adaptive histogram equalization and its variations," *Computer Vision, Graphics, and Image Processing*, vol. 39, no. 3, pp. 355–368, 1987.
4. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. Academic Press, 1994, pp. 474–485.
5. G. Buchsbaum, "A spatial processor model for object colour perception," *Journal of the Franklin Institute*, vol. 310, no. 1, pp. 1–26, 1980.
6. C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 1998, pp. 839–846.
7. J. Serra, *Image Analysis and Mathematical Morphology*. Academic Press, 1982.
8. S. Suzuki and K. Abe, "Topological structural analysis of digitized binary images by border following," *Computer Vision, Graphics, and Image Processing*, vol. 30, no. 1, pp. 32–46, 1985.
9. D. H. Douglas and T. K. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line or its caricature," *Cartographica*, vol. 10, no. 2, pp. 112–122, 1973.
10. J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symp. Mathematical Statistics and Probability*, 1967, pp. 281–297.
11. S. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.
12. J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 779–788.
13. G. Jocher and J. Qiu, *Ultralytics YOLO11*, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics
14. T.-Y. Lin *et al.*, "Microsoft COCO: Common objects in context," in *Proc. European Conf. Computer Vision (ECCV)*, 2014, pp. 740–755.
15. A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, "Simple online and realtime tracking," in *Proc. IEEE Int. Conf. Image Processing (ICIP)*, 2016, pp. 3464–3468.
16. G. Bradski, "The OpenCV library," *Dr. Dobb's Journal of Software Tools*, 2000.

## Appendices
- **A. Installation and user guide:** copy the README "Setup" and "How to run" sections.
- **B. Key code listings:** `bgr_to_hsv_scratch`, `histogram_equalization_scratch`, `kmeans_numpy`, `detect_colours`, `CentroidTracker.update` (short extracts, not whole files).
- **C. Full results tables:** paste `outputs/part3/results_table.md`.
- **D. Viva questions:** optional; see `docs/viva_questions.md`.

---

### Writing tips
- Use the **real numbers from your own run** of `run_part3_demo.py` (the FPS numbers will differ on your laptop).
- Every figure needs a caption that says *what to notice*. For example: "Fig. 7: Equalizing R, G, B separately shifts hue by about 60°; equalizing only V preserves colours."
- Be honest about failures (clutter, "Red Frisbee"). Discussing limitations with evidence earns marks.

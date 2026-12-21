# Part 1: Colour Image Processing, Concepts in Simple Words

Each heading matches a function in `colour_processing.py`. The figures are in `outputs/part1/`.

---

## 1. Colour spaces (`convert_colour_spaces`) → `01_colour_spaces.png`

A **colour space** is a way of describing a colour with numbers. The same pixel can be written in several colour spaces.

| Space | Channels | Simple meaning | Where it's used |
|---|---|---|---|
| **RGB** | R, G, B | How much red, green and blue light the pixel has | Cameras, screens |
| **HSV** | Hue, Saturation, Value | *Which* colour, *how pure*, *how bright* | Colour detection (our Part 2) |
| **LAB** | L, a, b | Lightness, green↔red, blue↔yellow | Enhancement, colour distance |
| **YCrCb** | Y, Cr, Cb | Brightness plus two "colour difference" signals | JPEG, video, skin detection |
| **Gray** | one channel | Brightness only: 0.299R + 0.587G + 0.114B | Edges, shapes, thresholding |

**Key points for the viva:**
- **OpenCV loads images as BGR, not RGB.** We convert to RGB only for display.
- In RGB, **colour and brightness are mixed together**. If a shadow falls on a red ball, R, G and B *all* drop, so a fixed RGB threshold stops working.
- In HSV, the shadow mainly lowers **V**. **H (hue) stays almost the same**, so a hue range for "red" still works. This is why we detect colours in HSV.
- OpenCV stores Hue as **0–179** (degrees ÷ 2) so it fits in 8 bits. Red sits at **both ends** (0–10 and 170–179), so red needs **two ranges**.
- The weights 0.299/0.587/0.114 come from the eye's sensitivity: we are most sensitive to green and least to blue.
- In the figure, LAB and YCrCb look "weird" in the first column on purpose. Their numbers are being shown as if they were RGB. Each channel on its own (shown in gray) is what matters.

## 2. Histograms and equalization → `02_histograms.png`, `03_equalization.png`

- A **histogram** counts how many pixels have each intensity (0–255).
  - Dark image: bars crowded on the left.
  - Bright image: bars on the right.
  - Low contrast: bars squeezed into a narrow band.
- **Histogram equalization** spreads the intensities over the full 0–255 range, which raises contrast. It uses the **CDF** (cumulative histogram) as the mapping:
  `new = round((cdf(old) − cdf_min) / (N − cdf_min) × 255)`
- **Why equalizing R, G, B separately is wrong:** each channel gets a *different* mapping curve, so the ratio R:G:B changes, and that ratio *is* the hue. Our figure measures this. The **mean hue shift is about 60°** for RGB-separate (colours turn bluish or purple) against **about 0.1°** when only V is equalized.
- **The correct way:** convert to HSV (or LAB/YCrCb), equalize only the brightness channel (V, L or Y), then convert back.

## 3. Colour enhancement → `04_enhancement.png`

| Technique | Formula / idea | Effect |
|---|---|---|
| **Gamma correction** | `out = 255·(in/255)^(1/γ)` | γ > 1 brightens dark areas, γ < 1 darkens. Non-linear, so it affects shadows more than highlights. Done with a **LUT** (look-up table of 256 values), which makes it very fast. |
| **Contrast stretching** | `out = (in − low)·255/(high − low)` | Linear. Stretches the used range [low, high] to [0, 255]. We use the **2nd and 98th percentiles** so a few outlier pixels don't spoil it. Applied to V, so colours stay the same. |
| **CLAHE on L of LAB** | Equalize small tiles (8×8 grid) separately and clip each histogram at `clipLimit` | Improves *local* contrast. Clipping stops noise from being amplified in flat areas. Applied on L only, so colour (a, b) is not changed. |
| **Gray-World white balance** | Assume the average scene colour is gray. Gain for each channel = `mean_gray / mean_channel` | Removes colour casts (yellow indoor light, blue shade). We add a warm cast on purpose, then remove it. |

**Global HE vs CLAHE:** global HE uses one curve for the whole image, so it can over-brighten some areas and make noise worse. CLAHE adapts to each region and limits the amplification.

## 4. Filtering → `05_filters.png`

| Filter | How it works | Best for | Edges |
|---|---|---|---|
| **Gaussian** | Weighted average; nearby pixels weigh more (bell curve) | Gaussian (grainy) noise | Blurred |
| **Median** | Takes the *median* of the neighbourhood (a non-linear filter) | **Salt-and-pepper** noise. Extreme values are never the median. | Mostly kept |
| **Bilateral** | Weight = spatial closeness × **colour similarity** | Smoothing while **keeping edges** | Kept well |

- The kernel size must be **odd** (3, 5, 7…) so there is a centre pixel.
- **PSNR** (Peak Signal-to-Noise Ratio, in dB) measures how close the filtered image is to the clean original. Higher is better. Our results: median wins on salt-and-pepper noise; Gaussian and bilateral do well on Gaussian noise.
- Why this matters for detection: smoothing before HSV thresholding gives cleaner masks with fewer speckles.

## 5. Pseudo-colouring → `06_pseudocolour.png`

- People can tell apart only about 30 shades of gray but thousands of colours. **Pseudo-colouring** maps each gray level to a colour so small intensity differences become visible.
- A colour map is just **3 look-up tables** (B, G and R values for each of the 256 gray levels). `pseudo_colour_scratch()` builds a "heat" map by hand: black → red → yellow → white.
- Used in thermal cameras, medical imaging (CT/MRI), depth maps and weather maps.
- **JET** is popular but not perceptually uniform. **VIRIDIS** and **INFERNO** are perceptually uniform and readable for colour-blind people.

## 6. From-scratch implementations → `07_scratch_vs_opencv.png`

We wrote three operations using **NumPy only** and compared them with OpenCV:

| Operation | Our NumPy (ms) | OpenCV (ms) | OpenCV faster by | Matches OpenCV |
|---|---|---|---|---|
| RGB → Grayscale | ~1.5 | ~0.03 | ~50× | 100 % |
| RGB → HSV | ~26 | ~0.05 | ~500× | 100 % within ±1 |
| Histogram equalization | ~0.9 | ~0.25 | ~4× | 100 % (identical) |

*(These timings come from our test machine. Re-run `python run_part1_demo.py` on your laptop and paste your own numbers into the report.)*

**Why is OpenCV faster?** It is written in optimised C++ and uses **SIMD** instructions (one CPU instruction processes many pixels at once) and multi-threading. It also uses integer look-up tables for HSV. Our NumPy version creates many temporary float arrays.

**Why do it from scratch, then?** To prove we understand the maths. The outputs match OpenCV almost exactly, so the formulas are correct.

The RGB→HSV steps (R, G, B scaled to 0–1):
`V = max(R,G,B)`, `C = V − min(R,G,B)`, `S = C/V`. Then H depends on which channel is the max:
- R is max: `H = 60·(G−B)/C`
- G is max: `H = 60·(B−R)/C + 120`
- B is max: `H = 60·(R−G)/C + 240`

Add 360 if H is negative, then divide by 2 for OpenCV's 0–179 range.

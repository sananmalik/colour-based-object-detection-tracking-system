"""
colour_processing.py
--------------------
PART 1 - Colour Image Processing module.

Sections
  1. Colour-space conversion (RGB, HSV, LAB, YCrCb, Grayscale) + channel notes
  2. Histograms and histogram equalization (RGB-separately vs HSV V-channel)
  3. Colour enhancement (gamma, contrast stretching, CLAHE on L, Gray-World WB)
  4. Filtering (Gaussian, median, bilateral)
  5. Pseudo-colouring (grayscale -> heat map)
  6. FROM-SCRATCH NumPy implementations (RGB->HSV, RGB->Gray, histogram
     equalization) and a speed / accuracy comparison with OpenCV

All functions take BGR uint8 images (OpenCV convention) and return uint8
images unless stated otherwise. Nothing here needs a GPU.
"""

from __future__ import annotations

import cv2
import numpy as np

from utils import ensure_uint8, time_function

# ===========================================================================
# 1. COLOUR SPACES
# ===========================================================================
# Short, viva-friendly explanation of every channel we display.
CHANNEL_INFO = {
    "RGB": {
        "R": "Red intensity (0-255). Bright where the pixel has a lot of red light.",
        "G": "Green intensity (0-255). The human eye is most sensitive to green.",
        "B": "Blue intensity (0-255). Sky and shadows are usually high in blue.",
        "_about": "Additive model used by cameras and screens. Colour and brightness "
                  "are mixed in all three channels, so a shadow changes R, G and B together.",
    },
    "HSV": {
        "H": "Hue - the colour 'type' as an angle on the colour wheel. OpenCV stores "
             "0-179 (degrees / 2): red ~0/179, yellow ~30, green ~60, blue ~120.",
        "S": "Saturation (0-255) - colour purity. 0 = gray/white, 255 = vivid colour.",
        "V": "Value (0-255) - brightness = max(R, G, B). Lighting changes mostly affect V.",
        "_about": "Separates colour (H, S) from brightness (V), which is why colour "
                  "thresholding is done in HSV: a shadow changes V but barely changes H.",
    },
    "LAB": {
        "L": "Lightness (0-255 in OpenCV, 0-100 in theory). Pure brightness channel.",
        "A": "Green (low) <-> Red/Magenta (high) axis. 128 = neutral.",
        "B": "Blue (low) <-> Yellow (high) axis. 128 = neutral.",
        "_about": "Perceptually uniform: equal numeric distances look like equal colour "
                  "differences to humans. Great for enhancing brightness (L) without "
                  "touching colour (a, b).",
    },
    "YCrCb": {
        "Y": "Luma - weighted brightness: 0.299R + 0.587G + 0.114B.",
        "Cr": "Red-difference chroma (R - Y). Skin tones form a tight cluster here.",
        "Cb": "Blue-difference chroma (B - Y).",
        "_about": "Used in JPEG and video compression: the eye is less sensitive to "
                  "chroma, so Cr/Cb can be stored at lower resolution.",
    },
    "Gray": {
        "Gray": "Single intensity channel = 0.299R + 0.587G + 0.114B (same as Y).",
        "_about": "Removes all colour information; used for edges, shapes, thresholding.",
    },
}


def convert_colour_spaces(img_bgr: np.ndarray) -> dict:
    """Convert a BGR image into all colour spaces used in the project.

    Returns a dict:  space_name -> {"image": converted image,
                                    "channels": {channel_name: 2-D array}}
    The RGB entry holds the RGB image (for display); the others hold the raw
    converted arrays (which look strange if displayed directly as RGB).
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    def split(img: np.ndarray, names: str) -> dict:
        """One entry per channel: {name: channel image}."""
        return {n: img[:, :, i] for i, n in enumerate(names)}

    return {
        "RGB": {"image": rgb, "channels": split(rgb, ["R", "G", "B"])},
        "HSV": {"image": hsv, "channels": split(hsv, ["H", "S", "V"])},
        "LAB": {"image": lab, "channels": split(lab, ["L", "A", "B"])},
        "YCrCb": {"image": ycrcb, "channels": split(ycrcb, ["Y", "Cr", "Cb"])},
        "Gray": {"image": gray, "channels": {"Gray": gray}},
    }


def hue_channel_visual(img_bgr: np.ndarray) -> np.ndarray:
    """Display-friendly hue: every pixel at full S and V so only the hue shows. Returns BGR."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ===========================================================================
# 2. HISTOGRAMS AND HISTOGRAM EQUALIZATION
# ===========================================================================
def compute_histograms(img: np.ndarray, bins: int = 256, value_range: tuple = (0, 256)) -> list[np.ndarray]:
    """Histogram of every channel. Works for 2-D (gray) or 3-D images.

    Returns a list of 1-D float arrays (one per channel), each of length `bins`.
    """
    if img.ndim == 2:
        img = img[:, :, None]
    hists = []
    for c in range(img.shape[2]):
        h = cv2.calcHist([img], [c], None, [bins], list(value_range))
        hists.append(h.ravel())
    return hists


def equalize_gray(img_bgr: np.ndarray) -> np.ndarray:
    """Standard histogram equalization on the grayscale image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)


def equalize_rgb_separately(img_bgr: np.ndarray) -> np.ndarray:
    """WRONG WAY (for colour): equalize B, G and R independently.

    Each channel gets its own, different mapping curve, so the ratio
    between R, G and B changes -> hue changes -> colours look unnatural.
    """
    channels = cv2.split(img_bgr)
    return cv2.merge([cv2.equalizeHist(c) for c in channels])


def equalize_hsv_v(img_bgr: np.ndarray) -> np.ndarray:
    """RIGHT WAY: equalize only the V (brightness) channel of HSV.

    H and S are untouched, so colours stay the same; only contrast improves.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def mean_hue_shift(original_bgr: np.ndarray, processed_bgr: np.ndarray, min_saturation: int = 40,
                   min_value: int = 40) -> float:
    """Average hue change (in degrees, 0-180) between two images.

    Measures *colour distortion*. Only reasonably coloured pixels (not gray,
    not black) are counted because hue is meaningless for gray pixels.
    Hue is circular (red is both 0 and 360 deg) so we take the shorter angle.
    """
    h1 = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV)
    h2 = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2HSV)
    mask = (h1[:, :, 1] >= min_saturation) & (h1[:, :, 2] >= min_value)
    if not np.any(mask):
        return 0.0
    d = np.abs(h1[:, :, 0].astype(np.int16) - h2[:, :, 0].astype(np.int16))
    d = np.minimum(d, 180 - d)          # circular difference in OpenCV units
    return float(d[mask].mean() * 2.0)  # OpenCV hue unit = 2 degrees


# ===========================================================================
# 3. COLOUR ENHANCEMENT
# ===========================================================================
def gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Power-law transform:  out = 255 * (in / 255) ** (1 / gamma).

    gamma > 1 brightens dark regions, gamma < 1 darkens the image.
    Implemented with a 256-entry look-up table (LUT) -> very fast.
    """
    gamma = max(gamma, 1e-3)
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)])
    return cv2.LUT(img, ensure_uint8(np.round(lut)))


def contrast_stretching(img_bgr: np.ndarray, low_pct: float = 2, high_pct: float = 98,
                        preserve_colour: bool = True) -> np.ndarray:
    """Linear contrast stretching (min-max normalisation with percentiles).

    Maps the `low_pct` percentile to 0 and the `high_pct` percentile to 255.
    Percentiles (instead of true min/max) ignore a few outlier pixels.

    preserve_colour=True  -> stretch only the V channel of HSV (no colour shift)
    preserve_colour=False -> stretch each B, G, R channel separately
    """
    def stretch(ch: np.ndarray) -> np.ndarray:
        """Stretch one channel between its low and high percentile."""
        lo, hi = np.percentile(ch, [low_pct, high_pct])
        if hi - lo < 1:
            return ch.copy()
        out = (ch.astype(np.float32) - lo) * 255.0 / (hi - lo)
        return ensure_uint8(out)

    if img_bgr.ndim == 2:
        return stretch(img_bgr)
    if preserve_colour:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = stretch(hsv[:, :, 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.merge([stretch(c) for c in cv2.split(img_bgr)])


def clahe_on_lab(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE (Contrast Limited Adaptive Histogram Equalization) on L of LAB.

    - Adaptive: the image is split into tile_grid x tile_grid tiles and each
      tile is equalized separately -> local contrast improves.
    - Contrast limited: histogram bins are clipped at clip_limit so noise in
      flat regions is not amplified.
    - Applied to L only, so a and b (colour) are unchanged.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    """Gray-World white balance.

    Assumption: on average, a natural scene is gray, i.e. mean(R)=mean(G)=mean(B).
    If one channel's mean is higher (e.g. yellow indoor light boosts R), we
    scale every channel by  gray_mean / channel_mean  to remove the colour cast.
    """
    img = img_bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)           # [mean_B, mean_G, mean_R]
    gray_mean = means.mean()
    gains = gray_mean / np.maximum(means, 1e-6)
    return ensure_uint8(img * gains)


def add_colour_cast(img_bgr: np.ndarray, b: float = 0.8, g: float = 0.95, r: float = 1.25) -> np.ndarray:
    """Simulate a warm (yellow/orange) light by scaling channels - used to demo WB."""
    return ensure_uint8(img_bgr.astype(np.float32) * np.array([b, g, r], np.float32))


def adjust_brightness(img_bgr: np.ndarray, factor: float) -> np.ndarray:
    """Multiply intensities by `factor` (0.3 = low light, 1.6 = bright light)."""
    return ensure_uint8(img_bgr.astype(np.float32) * factor)


# ===========================================================================
# 4. FILTERING (noise reduction)
# ===========================================================================
def add_gaussian_noise(img: np.ndarray, sigma: float = 20, seed: int = 0) -> np.ndarray:
    """Add zero-mean Gaussian noise (to demonstrate the filters)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, img.shape)
    return ensure_uint8(img.astype(np.float32) + noise)


def add_salt_pepper_noise(img: np.ndarray, amount: float = 0.03, seed: int = 0) -> np.ndarray:
    """Set a fraction `amount` of pixels to pure black or white."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def _odd(k: int) -> int:
    """Kernel sizes must be odd (so the kernel has a centre pixel)."""
    k = int(k)
    return k if k % 2 == 1 else k + 1


def gaussian_filter(img: np.ndarray, ksize: int = 5, sigma: float = 0) -> np.ndarray:
    """Weighted average with a Gaussian kernel. Good for Gaussian noise, blurs edges."""
    k = _odd(ksize)
    return cv2.GaussianBlur(img, (k, k), sigma)


def median_filter(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Replace each pixel by the median of its neighbourhood.
    Best for salt-and-pepper noise; keeps edges better than averaging."""
    return cv2.medianBlur(img, _odd(ksize))


def bilateral_filter(img: np.ndarray, d: int = 9, sigma_colour: float = 75,
                     sigma_space: float = 75) -> np.ndarray:
    """Edge-preserving smoothing: neighbours are weighted by BOTH spatial
    distance (sigma_space) AND colour difference (sigma_colour), so pixels
    across an edge (very different colour) contribute almost nothing."""
    return cv2.bilateralFilter(img, int(d), float(sigma_colour), float(sigma_space))


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio in dB (higher = closer to the reference)."""
    mse = np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


# ===========================================================================
# 5. PSEUDO-COLOURING
# ===========================================================================
COLORMAPS = {
    "JET": cv2.COLORMAP_JET,
    "HOT": cv2.COLORMAP_HOT,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    "TURBO": cv2.COLORMAP_TURBO,
    "RAINBOW": cv2.COLORMAP_RAINBOW,
    "OCEAN": cv2.COLORMAP_OCEAN,
    "BONE": cv2.COLORMAP_BONE,
}


def pseudo_colour(img: np.ndarray, cmap: str = "JET") -> np.ndarray:
    """Map gray levels to colours (heat map). Input may be gray or BGR.

    Humans can tell apart only ~30 gray shades but thousands of colours, so
    mapping intensity -> colour makes small intensity differences visible
    (used in thermal cameras, medical scans, depth maps).
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, COLORMAPS[cmap])


def pseudo_colour_scratch(gray: np.ndarray) -> np.ndarray:
    """Simple 'heat' colour map built by hand with NumPy (for explanation).

    intensity 0 -> black, then red, then yellow, then 255 -> white.
    Shows that a colour map is just three look-up tables (one per channel).
    """
    x = np.arange(256, dtype=np.float32)
    r = np.clip(x * 3, 0, 255)
    g = np.clip(x * 3 - 255, 0, 255)
    b = np.clip(x * 3 - 510, 0, 255)
    lut = np.stack([b, g, r], axis=1).astype(np.uint8)  # 256 x 3, BGR order
    return lut[gray]                                    # fancy-indexing = LUT


# ===========================================================================
# 6. FROM-SCRATCH IMPLEMENTATIONS (NumPy only) + comparison with OpenCV
# ===========================================================================
def rgb_to_gray_scratch(img_bgr: np.ndarray) -> np.ndarray:
    """Grayscale from scratch: Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601)."""
    img = img_bgr.astype(np.float32)
    gray = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
    return ensure_uint8(np.round(gray))


def bgr_to_hsv_scratch(img_bgr: np.ndarray) -> np.ndarray:
    """RGB -> HSV from scratch, vectorised with NumPy.

    Output uses the same 8-bit convention as OpenCV:
        H in [0, 179]  (degrees / 2),  S in [0, 255],  V in [0, 255]

    Formulas (R, G, B in 0..1):
        V   = max(R, G, B)
        C   = V - min(R, G, B)                       ("chroma")
        S   = C / V                (0 if V == 0)
        H   = 60 * (G - B) / C            if V == R
              60 * (B - R) / C + 120      if V == G
              60 * (R - G) / C + 240      if V == B
        H   = H + 360 if H < 0;   H = 0 if C == 0
    """
    img = img_bgr.astype(np.float32) / 255.0
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    v = np.max(img, axis=2)
    c = v - np.min(img, axis=2)

    s = np.where(v > 0, c / np.maximum(v, 1e-12), 0.0)

    safe_c = np.where(c == 0, 1.0, c)            # avoid divide-by-zero
    h = np.zeros_like(v)
    # Order matters when two channels tie for max: R first, then G, then B
    # (this matches OpenCV's behaviour).
    is_r = v == r
    is_g = (v == g) & ~is_r
    is_b = ~is_r & ~is_g
    h = np.where(is_r, 60.0 * (g - b) / safe_c, h)
    h = np.where(is_g, 60.0 * (b - r) / safe_c + 120.0, h)
    h = np.where(is_b, 60.0 * (r - g) / safe_c + 240.0, h)
    h = np.where(h < 0, h + 360.0, h)
    h = np.where(c == 0, 0.0, h)

    h8 = np.round(h / 2.0) % 180                  # 0..179 like OpenCV
    s8 = np.round(s * 255.0)
    v8 = np.round(v * 255.0)
    return np.stack([h8, s8, v8], axis=2).astype(np.uint8)


def histogram_equalization_scratch(gray: np.ndarray) -> np.ndarray:
    """Histogram equalization from scratch (NumPy only).

    Steps:
      1. hist[k]  = number of pixels with intensity k            (k = 0..255)
      2. cdf[k]   = hist[0] + ... + hist[k]   (cumulative distribution)
      3. new[k]   = round( (cdf[k] - cdf_min) / (N - cdf_min) * 255 )
         where N = total pixels, cdf_min = first non-zero cdf value.
      4. Apply the mapping as a look-up table: out = new[gray].
    The result has an approximately flat (uniform) histogram -> more contrast.
    """
    if gray.ndim != 2:
        raise ValueError("histogram_equalization_scratch expects a grayscale image")
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    n = gray.size
    if n == cdf_min:                       # constant image: nothing to equalize
        return gray.copy()
    lut = np.round((cdf - cdf_min) / (n - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]


def compare_scratch_vs_opencv(img_bgr: np.ndarray, repeats: int = 5) -> list[dict]:
    """Time and compare our NumPy implementations against OpenCV.

    Returns a list of dicts (one row per operation) with:
      time_scratch_ms, time_opencv_ms, speedup (how many times OpenCV is faster),
      mean_abs_diff, pct_pixels_within_1 (agreement within +/-1 gray level).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    tests = [
        ("RGB -> Grayscale", rgb_to_gray_scratch, lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), img_bgr, False),
        ("RGB -> HSV", bgr_to_hsv_scratch, lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2HSV), img_bgr, True),
        ("Histogram Equalization", histogram_equalization_scratch, cv2.equalizeHist, gray, False),
    ]
    rows = []
    for name, f_scratch, f_cv, inp, is_hsv in tests:
        out_s, t_s = time_function(f_scratch, inp, repeats=repeats)
        out_c, t_c = time_function(f_cv, inp, repeats=repeats)
        diff = np.abs(out_s.astype(np.int16) - out_c.astype(np.int16))
        if is_hsv:  # hue is circular: 0 and 179 are neighbours
            diff[:, :, 0] = np.minimum(diff[:, :, 0], 180 - diff[:, :, 0])
        rows.append({
            "operation": name,
            "time_scratch_ms": t_s,
            "time_opencv_ms": t_c,
            "speedup": t_s / max(t_c, 1e-9),
            "mean_abs_diff": float(diff.mean()),
            "pct_pixels_within_1": float((diff <= 1).mean() * 100.0),
            "scratch_output": out_s,
            "opencv_output": out_c,
        })
    return rows

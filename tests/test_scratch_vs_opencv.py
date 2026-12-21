"""Our from-scratch (NumPy) functions must give the same result as OpenCV.

Every test runs our function and the OpenCV function on the same input and
compares the outputs. A difference of 1 grey level is allowed where the two
round differently (OpenCV uses fixed-point arithmetic internally).

Functions checked:
    rgb_to_gray_scratch            vs cv2.cvtColor(..., COLOR_BGR2GRAY)
    bgr_to_hsv_scratch             vs cv2.cvtColor(..., COLOR_BGR2HSV)
    histogram_equalization_scratch vs cv2.equalizeHist
    pseudo_colour_scratch          vs cv2.applyColorMap with the same look-up table
    kmeans_numpy                   vs cv2.kmeans (through kmeans_opencv)
"""
import cv2
import numpy as np
import pytest

import colour_processing as cp
from utils import make_test_image
from yolo_detection import kmeans_numpy, kmeans_opencv

RNG = np.random.default_rng(0)

# Colour test images: a scene, random noise, flat images and pure colours (edge cases)
COLOUR_IMAGES = {
    "test scene": make_test_image(),
    "random noise": RNG.integers(0, 256, (60, 80, 3), dtype=np.uint8),
    "black": np.zeros((8, 8, 3), np.uint8),
    "white": np.full((8, 8, 3), 255, np.uint8),
    "grey": np.full((8, 8, 3), 128, np.uint8),
    # BGR: red, green, blue, yellow, magenta, cyan, and two reds on both sides of hue 0
    "pure colours": np.array([[[0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 255, 255],
                               [255, 0, 255], [255, 255, 0], [1, 0, 255], [255, 0, 254]]], np.uint8),
}

GRAY_IMAGES = {
    "random noise": RNG.integers(0, 256, (60, 80), dtype=np.uint8),
    "low contrast": RNG.integers(100, 140, (60, 80), dtype=np.uint8),  # the case equalization is for
    "dark": RNG.integers(0, 40, (60, 80), dtype=np.uint8),
    "constant": np.full((8, 8), 77, np.uint8),                       # only one grey level
    "two levels": np.array([[0, 255], [0, 255]], np.uint8),
}


@pytest.mark.parametrize("name", COLOUR_IMAGES)
def test_gray_scratch_matches_opencv(name):
    img = COLOUR_IMAGES[name]
    ours = cp.rgb_to_gray_scratch(img)
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert ours.shape == ref.shape and ours.dtype == np.uint8
    assert np.abs(ours.astype(int) - ref.astype(int)).max() <= 1


@pytest.mark.parametrize("name", COLOUR_IMAGES)
def test_hsv_scratch_matches_opencv(name):
    img = COLOUR_IMAGES[name]
    ours = cp.bgr_to_hsv_scratch(img).astype(int)
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    assert ours.shape == ref.shape
    dh = np.abs(ours[..., 0] - ref[..., 0])
    dh = np.minimum(dh, 180 - dh)  # hue is a circle: 179 and 0 are neighbours
    assert dh.max() <= 1
    assert np.abs(ours[..., 1:] - ref[..., 1:]).max() <= 1


def test_hsv_scratch_value_range():
    """OpenCV 8-bit HSV: H in 0..179, S and V in 0..255."""
    hsv = cp.bgr_to_hsv_scratch(COLOUR_IMAGES["random noise"])
    assert hsv[..., 0].max() <= 179
    assert hsv[..., 1:].max() <= 255 and hsv.min() >= 0


@pytest.mark.parametrize("name", GRAY_IMAGES)
def test_histogram_equalization_scratch_matches_opencv(name):
    gray = GRAY_IMAGES[name]
    ours = cp.histogram_equalization_scratch(gray)
    ref = cv2.equalizeHist(gray)
    assert ours.shape == ref.shape and ours.dtype == np.uint8
    assert np.abs(ours.astype(int) - ref.astype(int)).max() <= 1


def test_histogram_equalization_spreads_low_contrast():
    """After equalization a low-contrast image uses (almost) the full 0..255 range."""
    out = cp.histogram_equalization_scratch(GRAY_IMAGES["low contrast"])
    assert out.min() == 0 and out.max() == 255


def test_histogram_equalization_rejects_colour_image():
    with pytest.raises(ValueError):
        cp.histogram_equalization_scratch(COLOUR_IMAGES["test scene"])


def test_pseudo_colour_scratch_matches_opencv_lut():
    """Our 'heat' map is a look-up table; OpenCV's applyColorMap with the same table must agree exactly."""
    gray = GRAY_IMAGES["random noise"]
    x = np.arange(256, dtype=np.float32)
    lut = np.stack([np.clip(x * 3 - 510, 0, 255), np.clip(x * 3 - 255, 0, 255), np.clip(x * 3, 0, 255)],
                   axis=1).astype(np.uint8)  # B, G, R columns, as in pseudo_colour_scratch
    ours = cp.pseudo_colour_scratch(gray)
    assert np.array_equal(ours, cv2.applyColorMap(gray, lut.reshape(256, 1, 3)))
    # black stays black, white becomes white
    assert cp.pseudo_colour_scratch(np.array([[0, 255]], np.uint8)).tolist() == [[[0, 0, 0], [255, 255, 255]]]


def three_colour_clusters(seed):
    """600 pixels in three tight clusters (blue-ish, red-ish, green-ish), 200 each."""
    rng = np.random.default_rng(seed)
    centres = ([20, 20, 200], [200, 30, 30], [40, 180, 60])
    return np.vstack([rng.normal(c, 3, (200, 3)) for c in centres]).astype(np.float32)


def sort_rows(a):
    """Cluster numbering is arbitrary, so compare centres after sorting them."""
    return a[np.lexsort(a.T[::-1])]


@pytest.mark.parametrize("seed", range(10))
def test_kmeans_numpy_matches_opencv(seed):
    pts = three_colour_clusters(seed)
    c_np, labels_np, n_np = kmeans_numpy(pts, k=3, seed=seed)
    c_cv, labels_cv, n_cv = kmeans_opencv(pts, k=3)
    assert sorted(n_np) == sorted(n_cv) == [200, 200, 200]
    assert np.abs(sort_rows(c_np) - sort_rows(c_cv)).max() < 1.0
    assert len(labels_np) == len(pts)


def test_kmeans_numpy_restarts_avoid_bad_start():
    """With a single random start K-Means can merge two clusters; k-means++ and restarts prevent it."""
    bad = sum(sorted(kmeans_numpy(three_colour_clusters(s), k=3, seed=s)[2]) != [200, 200, 200]
              for s in range(50))
    assert bad == 0


def test_kmeans_numpy_edge_cases():
    same = np.full((50, 3), 7, np.float32)  # all pixels identical
    centres, labels, counts = kmeans_numpy(same, k=3)
    assert counts.sum() == 50 and np.allclose(centres[labels[0]], 7)
    two = np.array([[0, 0, 0], [255, 255, 255]], np.float32)  # fewer pixels than k
    centres, _, counts = kmeans_numpy(two, k=3)
    assert len(centres) == 2 and counts.tolist() == [1, 1]


def test_compare_table_reports_agreement():
    """The table shown on the Home page and in Part 1: >= 99 % of pixels within +-1."""
    rows = cp.compare_scratch_vs_opencv(make_test_image(), repeats=1)
    assert {r["operation"] for r in rows} == {"RGB -> Grayscale", "RGB -> HSV", "Histogram Equalization"}
    for r in rows:
        assert r["pct_pixels_within_1"] >= 99.0

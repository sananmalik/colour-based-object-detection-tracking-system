"""Classical HSV detection, shape classification and the clutter / adaptive extensions."""
import cv2
import numpy as np

import classical_detection as cd
import evaluation as ev
from utils import make_test_image


def test_detects_all_objects_in_test_image():
    dets, masks = cd.detect_colours(make_test_image(), min_area=500)
    counts = cd.count_by_colour(dets)
    assert counts.get("red") == 2
    assert counts.get("blue") == 2
    assert counts.get("green") == 2
    assert counts.get("yellow") == 1
    assert counts.get("orange") == 1
    assert counts.get("purple") == 1
    assert set(masks) >= {"red", "green", "blue"}


def test_red_hue_wraps_around():
    """Red sits at both ends of the hue circle (0-10 and 170-179); both must be found."""
    img = np.full((200, 400, 3), 230, np.uint8)
    hsv = np.zeros((1, 2, 3), np.uint8)
    hsv[0, 0] = (2, 220, 220)
    hsv[0, 1] = (176, 220, 220)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
    cv2.circle(img, (100, 100), 50, tuple(int(c) for c in bgr[0]), -1)
    cv2.circle(img, (300, 100), 50, tuple(int(c) for c in bgr[1]), -1)
    dets, _ = cd.detect_colours(img, colours=["red"])
    assert len(dets) == 2


def _contour(draw):
    mask = np.zeros((300, 300), np.uint8)
    draw(mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea)


def test_shape_classification():
    assert cd.classify_shape(_contour(lambda m: cv2.circle(m, (150, 150), 80, 255, -1))) == "circle"
    assert cd.classify_shape(_contour(lambda m: cv2.rectangle(m, (50, 50), (250, 250), 255, -1))) == "square"
    assert cd.classify_shape(_contour(lambda m: cv2.rectangle(m, (20, 100), (280, 200), 255, -1))) == "rectangle"
    tri = np.array([[150, 30], [40, 260], [260, 260]], np.int32)
    assert cd.classify_shape(_contour(lambda m: cv2.fillPoly(m, [tri], 255))) == "triangle"


def test_noise_sigma_estimate():
    flat = np.full((200, 200), 128, np.uint8)
    noisy = np.clip(flat + np.random.default_rng(0).normal(0, 10, flat.shape), 0, 255).astype(np.uint8)
    assert cd.noise_sigma(flat) < 1
    assert 7 < cd.noise_sigma(noisy) < 13


def test_adaptive_thresholds_drop_in_low_light():
    img = make_test_image()
    bright = cd.adaptive_sv(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    dark = cd.adaptive_sv(cv2.cvtColor((img * 0.3).astype(np.uint8), cv2.COLOR_BGR2HSV))
    assert dark[1] < bright[1]  # V_min follows the scene brightness
    assert 20 <= dark[1] <= 100 and 40 <= dark[0] <= 110


def test_adaptive_finds_objects_in_low_light():
    img = (make_test_image() * 0.25).astype(np.uint8)
    fixed = len(cd.detect_colours(img)[0])
    adaptive = len(cd.detect_colours(img, adaptive=True)[0])
    assert adaptive >= fixed
    assert adaptive >= 7


def test_clutter_filter_keeps_clean_objects_and_reduces_clutter():
    img = make_test_image()
    assert len(cd.detect_colours(img, clutter_filter=True)[0]) == len(cd.detect_colours(img)[0])
    plain, filtered = 0, 0
    for seed in range(3):
        scene, _ = ev.make_scene(seed, clutter=True)
        plain += len(cd.detect_colours(scene, min_area=300)[0])
        filtered += len(cd.detect_colours(scene, min_area=300, clutter_filter=True)[0])
    assert filtered <= plain


def test_improved_method_on_synthetic_scene():
    img, gt = ev.make_scene(1)
    tp, fp, fn, _ = ev.match(ev.detect_hsv_improved(img), gt)
    assert ev.prf(tp, fp, fn)[2] > 0.9


def test_adaptive_thresholds_on_one_peak_images():
    """Otsu needs two peaks; the clipping limits keep adaptive_sv sensible without them."""
    rng = np.random.default_rng(0)
    gray = np.clip(128 + rng.normal(0, 5, (240, 320, 3)), 0, 255).astype(np.uint8)
    s_min, _ = cd.adaptive_sv(cv2.cvtColor(gray, cv2.COLOR_BGR2HSV))
    assert s_min == 40                                    # lower clip limit
    assert cd.detect_colours(gray, adaptive=True)[0] == []  # nothing coloured -> nothing found
    red = np.zeros((240, 320, 3), np.uint8)
    red[:] = (40, 40, 200)
    dets = cd.detect_colours(red, adaptive=True)[0]
    assert [d["colour"] for d in dets] == ["red"]         # the whole frame is one red region

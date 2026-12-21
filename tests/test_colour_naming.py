"""Colour naming (HSV rules and CIELAB nearest prototype) and NumPy K-Means.

yolo_detection imports ultralytics only inside YOLODetector, so kmeans_numpy
is testable without it."""
import numpy as np
import pytest

from utils import bgr_to_colour_name, lab_colour_name

CASES = [((40, 40, 220), "red"), ((60, 180, 60), "green"), ((200, 90, 30), "blue"),
         ((30, 220, 240), "yellow"), ((20, 130, 250), "orange"), ((160, 50, 130), "purple")]


@pytest.mark.parametrize("bgr,name", CASES)
@pytest.mark.parametrize("method", ["hsv", "lab"])
def test_named_colours(bgr, name, method):
    assert bgr_to_colour_name(bgr, method) == name


@pytest.mark.parametrize("bgr,name", [((255, 255, 255), "white"), ((10, 10, 10), "black"),
                                      ((128, 128, 128), "gray")])
def test_achromatic(bgr, name):
    assert lab_colour_name(bgr) == name


@pytest.mark.parametrize("bgr,name", CASES[:4])
def test_lab_naming_survives_low_light(bgr, name):
    dark = tuple(int(c * 0.35) for c in bgr)
    assert lab_colour_name(dark) == name


def test_kmeans_numpy_finds_two_clusters():
    from yolo_detection import kmeans_numpy
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(20, 2, (100, 3)), rng.normal(200, 2, (60, 3))]).astype(np.float32)
    centres, labels, counts = kmeans_numpy(pts, k=2)
    assert sorted(counts.tolist()) == [60, 100]
    assert sorted(np.round(centres[:, 0], -1).tolist()) == [20, 200]

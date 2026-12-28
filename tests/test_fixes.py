"""Regression tests: gap-free hue ranges, one set of colour names, settings files, ByteTrack confidence."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import classical_detection as cd
import config
from utils import hsv_to_colour_name, resize_keep_aspect


def test_every_hue_belongs_to_exactly_one_colour():
    for h in range(180):
        names = [c for c, ranges in config.COLOUR_RANGES.items() if any(lo[0] <= h <= up[0] for lo, up in ranges)]
        assert len(names) == 1, (h, names)
        assert hsv_to_colour_name(h, 220, 220) == names[0]  # YOLO's colour names agree with the classical ones


@pytest.mark.parametrize("hue, name", [(90, "cyan"), (165, "pink")])
def test_cyan_and_pink_are_detected(hue, name):
    img = np.full((240, 320, 3), 225, np.uint8)
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    cv2.circle(img, (160, 120), 50, tuple(int(c) for c in bgr), -1)
    assert [d["colour"] for d in cd.detect_colours(img)[0]] == [name]


def test_resize_without_limit_keeps_the_image():
    img = np.zeros((50, 80, 3), np.uint8)
    assert resize_keep_aspect(img, None).shape == img.shape


# ---- settings file of the Colour Detection page ----------------------------------
def test_saved_settings_can_be_loaded_again():
    page = pytest.importorskip("app_pages.colour_detection")
    values = page.parse_settings(json.dumps(page.CL_DEFAULTS).encode())
    assert {k: tuple(v) if isinstance(page.CL_DEFAULTS[k], tuple) else v for k, v in values.items()} == page.CL_DEFAULTS
    assert page.CL_DEFAULTS["cl_area"] == config.MIN_AREA


def test_old_settings_file_keeps_its_sv_minimums():
    page = pytest.importorskip("app_pages.colour_detection")
    assert page.parse_settings(b'{"cl_smin": 120}') == {"cl_smin": 120, "cl_sv_manual": True}


@pytest.mark.parametrize("data", [b"{not json", b"\xff\xfe\x00", b"[1, 2]", b"{}", b'{"cl_s": 5}', b'{"cl_smin": 999}',
                                  b'{"cl_colours": ["pinkish"]}', b'{"cl_blur": 4}', b'{"cl_mode": []}'])
def test_bad_settings_file_gives_a_clear_error(data):
    page = pytest.importorskip("app_pages.colour_detection")
    with pytest.raises(ValueError):
        page.parse_settings(data)


# ---- ByteTrack needs the low-confidence boxes ------------------------------------
def test_track_keeps_low_confidence_boxes_of_known_objects_only():
    from yolo_detection import TRACK_LOW_CONF, YOLODetector
    det = YOLODetector.__new__(YOLODetector)  # no weights needed
    det.conf, det.imgsz, det._confirmed = 0.35, 416, set()
    asked = []
    det.model = SimpleNamespace(track=lambda *a, **kw: asked.append(kw["conf"]) or [None])
    frames = iter([[{"track_id": 1, "conf": 0.8}, {"track_id": 2, "conf": 0.3}],
                   [{"track_id": 1, "conf": 0.15}, {"track_id": 2, "conf": 0.3}, {"conf": 0.2}]])
    det._to_dets = lambda *a: next(frames)
    img = np.zeros((10, 10, 3), np.uint8)
    assert [d["track_id"] for d in det.track(img)] == [1]
    assert [d.get("track_id") for d in det.track(img)] == [1]  # partly hidden, but known
    assert asked == [TRACK_LOW_CONF] * 2
    det.reset_tracker()
    assert det._confirmed == set()

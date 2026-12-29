"""Phase 4: settings in config.py and the error handling for bad input."""
import json
import logging
import time

import cv2
import numpy as np
import pytest

import classical_detection as cd
import config
import evaluation as ev
from utils import ThreadedCapture, load_image, load_image_from_bytes, make_test_image, read_frame


def png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


# ---- config.py is the single source of the settings ---------------------------
def test_modules_use_config_values():
    assert cd.COLOUR_RANGES is config.COLOUR_RANGES
    assert cd.CLUTTER_DEFAULTS is config.CLUTTER_DEFAULTS
    assert ev.SAMPLE_DIR == config.SAMPLE_DIR


def test_colour_ranges_are_valid_opencv_hsv():
    for colour, ranges in config.COLOUR_RANGES.items():
        for lower, upper in ranges:
            assert 0 <= lower[0] <= upper[0] <= 179, colour
            assert all(0 <= lo <= up <= 255 for lo, up in zip(lower[1:], upper[1:])), colour


# ---- invalid uploads --------------------------------------------------------------
def test_valid_upload_is_decoded_and_resized():
    img = load_image_from_bytes(png_bytes(make_test_image(640, 480)), max_side=320)
    assert img.shape == (240, 320, 3)


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"this is not an image", "not a valid image"),
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, "not a valid image"),  # PNG header, broken content
])
def test_invalid_upload_raises_clear_error(data, message):
    with pytest.raises(ValueError, match=message):
        load_image_from_bytes(data)


def test_tiny_image_is_refused():
    with pytest.raises(ValueError, match="too small"):
        load_image_from_bytes(png_bytes(np.zeros((10, 10, 3), np.uint8)))


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")


# ---- camera not found / camera sends nothing -----------------------------------
def test_missing_video_source_is_reported_not_opened(tmp_path):
    cap = ThreadedCapture(str(tmp_path / "missing.mp4"))
    assert not cap.isOpened()
    assert read_frame(cap) == (False, None)  # returns at once, does not wait for the timeout
    cap.release()


def test_read_frame_gives_up_when_camera_sends_nothing():
    class SilentCamera(ThreadedCapture):
        """Opened, 'running', but never delivers a frame (camera used by another program)."""
        def __init__(self):
            self._running = True

        def read(self):
            return False, None

    t0 = time.perf_counter()
    assert read_frame(SilentCamera(), timeout=0.2) == (False, None)
    assert time.perf_counter() - t0 < 1.0


def test_read_frame_from_video_file(tmp_path):
    from utils import make_test_video
    path = make_test_video(tmp_path / "v.mp4", n_frames=3)
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = read_frame(cap)
        if not ok:
            break
        frames.append(frame)
    cap.release()
    assert len(frames) == 3


# ---- empty detections ----------------------------------------------------------
def test_blank_image_gives_empty_detections_not_an_error():
    dets, masks = cd.detect_colours(np.full((200, 200, 3), 128, np.uint8))
    assert dets == [] and set(masks) == set(config.COLOUR_RANGES)
    assert cd.count_by_colour(dets) == {}


# ---- broken label files are skipped with a warning ------------------------------
def test_broken_label_files_are_skipped(tmp_path, monkeypatch, caplog):
    labels = tmp_path / "labels"
    labels.mkdir()
    cv2.imwrite(str(tmp_path / "good.png"), make_test_image(320, 240))
    (labels / "good.json").write_text(json.dumps(
        {"image": "good.png", "objects": [{"bbox": [10, 10, 50, 50], "colour": "red"}]}))
    (labels / "broken.json").write_text("{not json")
    (labels / "no_objects_key.json").write_text(json.dumps({"image": "good.png"}))
    (labels / "missing_photo.json").write_text(json.dumps({"image": "gone.png", "objects": []}))
    monkeypatch.setattr(ev, "LABEL_DIR", labels)
    monkeypatch.setattr(ev, "SAMPLE_DIR", tmp_path)
    with caplog.at_level(logging.WARNING):
        photos = ev.load_labelled_photos()
    assert [name for name, _, _ in photos] == ["good.png"]
    assert "broken.json" in caplog.text and "no_objects_key.json" in caplog.text and "gone.png" in caplog.text


def test_resize_rejects_invalid_limits():
    img = np.zeros((40, 60, 3), np.uint8)
    for limit in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            from utils import resize_keep_aspect
            resize_keep_aspect(img, limit)


def test_resize_rejects_empty_or_invalid_arrays():
    from utils import resize_keep_aspect
    with pytest.raises(ValueError, match="non-empty"):
        resize_keep_aspect(np.empty((0, 10, 3), np.uint8))
    with pytest.raises(ValueError, match="non-empty"):
        resize_keep_aspect(None)


def test_save_image_creates_parent_directory_and_round_trips(tmp_path):
    from utils import load_image, save_image
    image = make_test_image(320, 240)
    target = tmp_path / "nested" / "saved.png"
    assert save_image(image, target) == target
    restored = load_image(target, max_side=None)
    assert np.array_equal(restored, image)


def test_save_image_reports_write_failure(tmp_path, monkeypatch):
    from utils import save_image
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)
    with pytest.raises(OSError, match="Could not write image"):
        save_image(np.zeros((10, 10, 3), np.uint8), tmp_path / "bad.png")


def test_png_export_round_trips_grayscale_and_colour_images():
    from utils import image_to_png_bytes
    colour = make_test_image(160, 120)
    restored_colour = cv2.imdecode(np.frombuffer(image_to_png_bytes(colour), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(restored_colour, colour)

    gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
    restored_gray = cv2.imdecode(np.frombuffer(image_to_png_bytes(gray), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(restored_gray, gray)

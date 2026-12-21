"""YOLO tests: skipped automatically when ultralytics or the weights are not available."""
import pytest

pytest.importorskip("ultralytics")

import evaluation as ev  # noqa: E402
from yolo_detection import CUSTOM_MODEL, FrameSkipper, YOLODetector, filter_detections  # noqa: E402

needs_custom = pytest.mark.skipif(not CUSTOM_MODEL.exists(), reason="fine-tuned weights not found")


@needs_custom
def test_finetuned_model_finds_shapes():
    det = YOLODetector(str(CUSTOM_MODEL), conf=0.35, imgsz=416)
    img, gt = ev.make_scene(3)
    dets = det.detect(img)
    assert len(dets) >= len(gt) - 1
    assert all(d["class_name"] in ev.SHAPES for d in dets)


@needs_custom
def test_frame_skipper_returns_predictions_between_detections():
    det = YOLODetector(str(CUSTOM_MODEL), conf=0.35, imgsz=416)
    frames, _ = ev.make_tracking_sequence(seed=7, n_frames=4)
    step = FrameSkipper(det.detect, every=2)
    out = [step(f) for f in frames]
    assert out[0] and all("track_id" in d for d in out[0])
    assert all(d.get("predicted") for d in out[1])


def test_filter_detections():
    dets = [{"colour": "red", "class_name": "car", "conf": 0.9},
            {"colour": "blue", "class_name": "car", "conf": 0.2}]
    assert len(filter_detections(dets, colours=["red"])) == 1
    assert len(filter_detections(dets, min_conf=0.5)) == 1
    assert len(filter_detections(dets, classes=["bus"])) == 0

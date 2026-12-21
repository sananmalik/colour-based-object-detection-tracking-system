"""IoU, matching, precision/recall/F1 and the CLEAR-MOT metrics."""
import pytest

import evaluation as ev


def test_iou():
    assert ev.iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert ev.iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert ev.iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_match_requires_same_colour():
    gts = [{"bbox": (0, 0, 10, 10), "colour": "red"}]
    assert ev.match([{"bbox": (0, 0, 10, 10), "colour": "red"}], gts)[:3] == (1, 0, 0)
    assert ev.match([{"bbox": (0, 0, 10, 10), "colour": "blue"}], gts)[:3] == (0, 1, 1)
    assert ev.match([{"bbox": (0, 0, 10, 10), "colour": "blue"}], gts, check_colour=False)[:3] == (1, 0, 0)


def test_match_is_one_to_one():
    gts = [{"bbox": (0, 0, 10, 10), "colour": "red"}]
    dets = [{"bbox": (0, 0, 10, 10), "colour": "red"}, {"bbox": (1, 1, 10, 10), "colour": "red"}]
    tp, fp, fn, _ = ev.match(dets, gts)
    assert (tp, fp, fn) == (1, 1, 0)


def test_prf():
    assert ev.prf(8, 2, 2) == pytest.approx((0.8, 0.8, 0.8))
    assert ev.prf(0, 0, 0) == (0.0, 0.0, 0.0)


def _gt(i, x):
    return {"id": i, "bbox": (x, 0, 10, 10), "colour": "red"}


def test_mot_perfect_tracking():
    gts = [[_gt(0, 0), _gt(1, 50)], [_gt(0, 2), _gt(1, 52)]]
    outs = [[{"bbox": (0, 0, 10, 10), "track_id": 7}, {"bbox": (50, 0, 10, 10), "track_id": 8}],
            [{"bbox": (2, 0, 10, 10), "track_id": 7}, {"bbox": (52, 0, 10, 10), "track_id": 8}]]
    m = ev.mot_metrics(outs, gts)
    assert m["MOTA"] == pytest.approx(1.0) and m["ID switches"] == 0


def test_mot_counts_id_switch_miss_and_false_positive():
    gts = [[_gt(0, 0)], [_gt(0, 2)], [_gt(0, 4)]]
    outs = [[{"bbox": (0, 0, 10, 10), "track_id": 1}],
            [{"bbox": (2, 0, 10, 10), "track_id": 2}, {"bbox": (200, 0, 10, 10), "track_id": 3}],
            []]
    m = ev.mot_metrics(outs, gts)
    assert (m["ID switches"], m["false positives"], m["missed"]) == (1, 1, 1)
    assert m["MOTA"] == pytest.approx(1 - 3 / 3)

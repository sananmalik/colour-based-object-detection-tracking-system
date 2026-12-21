"""Line-crossing counter, per-stage timing, noise pre-filter test and real-photo metrics."""
import numpy as np

import classical_detection as cd
import evaluation as ev
from counting import LineCounter, direction_names, line_points
from tracking import KalmanTracker
from utils import make_test_image


def _tracked(tid, x, y, colour="red"):
    return {"track_id": tid, "centroid": (x, y), "colour": colour, "label": "Red Circle"}


def test_side_of_line():
    c = LineCounter((100, 0), (100, 200))  # vertical line drawn top to bottom
    assert c.side((50, 50)) == 1
    assert c.side((150, 50)) == -1
    assert c.side((100, 50)) == 0


def test_crossing_counted_once_per_direction():
    c = LineCounter(*line_points((200, 200), "vertical", 0.5))
    for x in (80, 95, 105, 120):          # left to right: one crossing
        c.update([_tracked(1, x, 100)])
    assert c.totals == {"forward": 0, "backward": 1}
    for x in (98, 102, 98, 102):          # wobbling on the line: no extra counts
        c.update([_tracked(1, x, 100)])
    assert c.totals == {"forward": 1, "backward": 1}
    assert c.by_colour["red"] == {"forward": 1, "backward": 1}
    assert len(c.events) == 2


def test_untracked_detections_are_ignored():
    c = LineCounter((100, 0), (100, 200))
    c.update([{"centroid": (50, 50), "colour": "red"}])
    c.update([{"centroid": (150, 50), "colour": "red"}])
    assert sum(c.totals.values()) == 0


def test_crossing_outside_the_segment_is_not_counted():
    c = LineCounter((100, 0), (100, 50))  # short segment at the top
    c.update([_tracked(1, 80, 150)])
    c.update([_tracked(1, 120, 150)])     # crosses the line's extension, not the segment
    assert sum(c.totals.values()) == 0


def test_horizontal_line_and_names():
    a, b = line_points((100, 300), "horizontal", 0.5)
    assert a == (0, 49) and b == (299, 49)
    c = LineCounter(a, b)
    c.update([_tracked(1, 150, 20)])
    c.update([_tracked(1, 150, 80)])      # moving down = forward
    assert c.totals["forward"] == 1
    assert direction_names("horizontal")[0] == "down"


def test_counter_with_kalman_tracker():
    tr, c = KalmanTracker(max_distance=40), LineCounter((300, 0), (300, 400))
    for t in range(40):
        x = 100 + 10 * t
        c.update(tr.update([{"bbox": (x - 15, 185, 30, 30), "centroid": (x, 200), "colour": "blue"}]), t)
    assert c.totals == {"forward": 0, "backward": 1}


def test_line_counting_experiment_runs():
    df = ev.run_line_counting(n_sequences=1, n_frames=40, positions=(0.5,), include_yolo=False)
    assert {"true crossings", "counted", "error %"} <= set(df.columns)
    assert (df["counted"] >= 0).all()


def test_classical_stage_timings():
    t = {}
    cd.detect_colours(make_test_image(), timings=t)
    assert set(t) == {"Blur + HSV conversion", "Thresholding", "Morphology", "Contours + shape"}
    cd.detect_colours(make_test_image(), clutter_filter=True, timings=t)
    assert "Clutter filter" in t
    assert all(v >= 0 for v in t.values())
    t2 = {}
    cd.detect_custom_range(make_test_image(), (0, 100, 70), (9, 255, 255), timings=t2)
    assert "Morphology" in t2


def test_noise_filters_median_beats_no_filter_on_salt_and_pepper(monkeypatch):
    monkeypatch.setattr(ev, "NOISE_LEVELS", {"Salt-and-pepper noise": [0.4]})
    df = ev.run_noise_filters(n_images=3).set_index("filter")
    assert df.loc["Median 5x5", "f1"] > df.loc["No filter", "f1"]
    assert df.loc["Median 5x5", "psnr_db"] > df.loc["No filter", "psnr_db"]


def test_real_labelled_reports_iou_and_confusion(monkeypatch):
    img, gt = ev.make_scene(3)
    monkeypatch.setattr(ev, "load_labelled_photos", lambda: [("scene.png", img, gt)])
    df, conf = ev.run_real_labelled(include_yolo=False, return_confusion=True)
    row = df.set_index("method").loc["HSV threshold"]
    assert 0.5 <= row["mean_iou"] <= 1.0
    assert conf[conf["method"] == "HSV threshold"]["count"].sum() == len(gt)
    assert np.isclose(row["recall"], 1.0)

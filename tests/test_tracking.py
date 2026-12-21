"""Kalman tracker: identity through occlusion, frame skipping and assignment."""
import numpy as np

import evaluation as ev
import tracking
from tracking import KalmanTracker, assign, make_tracker


def _det(x, y, colour="red", r=20):
    return {"bbox": (x - r, y - r, 2 * r, 2 * r), "centroid": (x, y), "colour": colour, "label": "Red Circle"}


def test_assign_finds_minimum_cost():
    cost = np.array([[1.0, 10.0], [2.0, 1.5]], np.float32)
    assert sorted(assign(cost, 100)) == [(0, 0), (1, 1)]
    assert assign(np.array([[500.0]], np.float32), 100) == []


def test_assign_greedy_fallback(monkeypatch):
    monkeypatch.setattr(tracking, "lap", None)
    cost = np.array([[1.0, 10.0], [2.0, 1.5]], np.float32)
    assert sorted(assign(cost, 100)) == [(0, 0), (1, 1)]


def test_kalman_keeps_identity_through_occlusion():
    tr = KalmanTracker(max_distance=40, max_missing=15)
    ids = []
    for t in range(30):
        x = 50 + 8 * t
        visible = not (10 <= t < 16)  # hidden for 6 frames, moving 48 px meanwhile
        out = tr.update([_det(x, 100)] if visible else [])
        if visible:
            ids.append(out[0]["track_id"])
    assert len(set(ids)) == 1


def test_two_crossing_colours_are_not_swapped():
    tr = KalmanTracker()
    first = None
    for t in range(25):
        out = tr.update([_det(40 + 10 * t, 100, "red"), _det(280 - 10 * t, 100, "blue")])
        ids = {d["colour"]: d["track_id"] for d in out}
        first = first or ids
        assert ids == first


def test_predict_only_moves_tracks_forward():
    tr = KalmanTracker()
    for t in range(10):
        tr.update([_det(50 + 10 * t, 100)])
    before = tr.tracks[0].position
    pred = tr.predict_only()
    assert pred and pred[0].get("predicted") is True
    assert pred[0]["centroid"][0] > before[0]


def test_make_tracker_factory():
    assert isinstance(make_tracker("kalman"), KalmanTracker)
    assert type(make_tracker("centroid", max_distance=50)).__name__ == "CentroidTracker"


def test_kalman_beats_or_matches_centroid_on_synthetic_video():
    frames, gts = ev.make_tracking_sequence(seed=501, n_frames=60)
    results = {}
    for kind in ("centroid", "kalman"):
        tr = make_tracker(kind, max_distance=80, max_missing=15)
        outs = [tr.update(ev._classical_track_dets(f)) for f in frames]
        results[kind] = ev.mot_metrics(outs, gts)
    assert results["kalman"]["MOTA"] > 0.6
    assert results["kalman"]["ID switches"] <= results["centroid"]["ID switches"]

"""
tracking.py
-----------
Improvement 6 - Kalman-filter multi-object tracker.

The original CentroidTracker (classical_detection.py) matches each new
detection to the track whose LAST position is nearest. That breaks when an
object is hidden for a few frames (it has moved on when it reappears) or when
two objects of the same colour cross.

This tracker keeps a Kalman filter per object with a constant-velocity model:

    state       x = [cx, cy, vx, vy]        (position and velocity in pixels)
    predict     x' = F x,   F = [[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]]
    measure     z = [cx, cy]                (the detection's centroid)
    correct     x = x' + K (z - H x')       (K = Kalman gain, from the noise levels)

Every frame:
  1. PREDICT where each track should be now (also while it is hidden).
  2. Build a cost matrix: distance from each prediction to each detection
     (infinite for a different colour or beyond the gate distance).
  3. Solve the assignment optimally with the Hungarian method (lap.lapjv
     if installed, otherwise a greedy fallback).
  4. CORRECT matched tracks with their detection; unmatched tracks coast on
     their prediction and are deleted after max_missing frames; unmatched
     detections start new tracks.

The same tracker also provides predict_only(), used to skip detection on
some frames and still output boxes (improvement 10).
"""

from __future__ import annotations

from collections import OrderedDict, deque

import cv2
import numpy as np

from utils import DRAW_COLOURS

try:  # optimal assignment (also needed by Ultralytics' ByteTrack)
    import lap
except ImportError:  # pragma: no cover - greedy fallback
    lap = None


def assign(cost: np.ndarray, limit: float) -> list[tuple[int, int]]:
    """Minimum-cost one-to-one matching of rows (tracks) to columns (detections).

    Pairs with cost > limit are never matched. Uses the Hungarian / Jonker-
    Volgenant algorithm from `lap` when available, otherwise greedy matching.
    """
    if cost.size == 0:
        return []
    if lap is not None:
        _, x, _ = lap.lapjv(np.where(np.isfinite(cost), cost, 1e9), extend_cost=True, cost_limit=limit)
        return [(i, int(j)) for i, j in enumerate(x) if j >= 0 and cost[i, j] <= limit]
    pairs, used_r, used_c = [], set(), set()
    for i, j in sorted(np.ndindex(cost.shape), key=lambda ij: cost[ij]):
        if cost[i, j] > limit:
            break
        if i not in used_r and j not in used_c:
            pairs.append((i, j))
            used_r.add(i)
            used_c.add(j)
    return pairs


class KalmanTrack:
    """One tracked object: a cv2.KalmanFilter plus its colour, box size and trail."""

    def __init__(self, track_id: int, det: dict, trail_length: int = 40,
                 process_noise: float = 1.0, measurement_noise: float = 4.0):
        self.id = track_id
        self.colour = det.get("colour")
        self.label = det.get("label", "")
        self.size = _box_size(det)
        self.meta = _meta(det)
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.diag([1, 1, 0.5, 0.5]).astype(np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        kf.errorCovPost = np.diag([10, 10, 100, 100]).astype(np.float32)
        cx, cy = det["centroid"]
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kf = kf
        self.missing = 0
        self.hits = 1
        self.trail = deque([(int(cx), int(cy))], maxlen=trail_length)

    @property
    def position(self) -> tuple[int, int]:
        """Current estimate of the centroid (after the last predict/correct)."""
        s = self.kf.statePost
        return int(s[0, 0]), int(s[1, 0])

    @property
    def velocity(self) -> tuple[float, float]:
        """Current velocity estimate (vx, vy) in pixels per frame."""
        s = self.kf.statePost
        return float(s[2, 0]), float(s[3, 0])

    def predict(self) -> tuple[int, int]:
        """Advance the state by one frame. statePost is set to the prediction so a
        hidden track keeps moving; correct() overwrites it when a detection arrives."""
        p = self.kf.predict()
        self.kf.statePost = p.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        return int(p[0, 0]), int(p[1, 0])

    def correct(self, det: dict) -> None:
        """Update the filter with a matched detection."""
        cx, cy = det["centroid"]
        self.kf.correct(np.array([[cx], [cy]], np.float32))
        w, h = _box_size(det)
        self.size = (0.7 * self.size[0] + 0.3 * w, 0.7 * self.size[1] + 0.3 * h)  # smooth the box size
        self.label = det.get("label", self.label)
        self.meta = _meta(det)
        self.missing = 0
        self.hits += 1
        self.trail.append(self.position)


META_KEYS = ("class_name", "conf", "colour_bgr", "colour_share", "palette", "shape")


def _meta(det: dict) -> dict:
    """Detector-specific fields copied onto predicted boxes (class, confidence, palette, ...)."""
    return {k: det[k] for k in META_KEYS if k in det}


def _box_size(det: dict) -> tuple[float, float]:
    """(w, h) of a detection whose bbox is (x, y, w, h) or, with box_format xyxy, (x1, y1, x2, y2)."""
    b = det.get("bbox")
    if b is None:
        return 20.0, 20.0
    if det.get("box_format") == "xyxy":
        return float(b[2] - b[0]), float(b[3] - b[1])
    return float(b[2]), float(b[3])


class KalmanTracker:
    """Multi-object tracker: Kalman prediction + optimal assignment.

    max_distance : gate - a detection farther than this from a prediction is
                   never matched to it (pixels); grows by 10 px per missed frame
    max_missing  : frames a track may stay unseen before it is deleted
    match_colour : only match detections of the same colour as the track
    """

    def __init__(self, max_distance: float = 80, max_missing: int = 15, trail_length: int = 40,
                 match_colour: bool = True, box_format: str = "xywh"):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.trail_length = trail_length
        self.match_colour = match_colour
        self.box_format = box_format
        self.next_id = 0
        self.tracks: OrderedDict[int, KalmanTrack] = OrderedDict()

    def update(self, detections: list[dict]) -> list[dict]:
        """Predict, match, correct. Adds d["track_id"] to every detection and returns them."""
        for d in detections:
            d.setdefault("box_format", self.box_format)
        ids = list(self.tracks)
        preds = [self.tracks[t].predict() for t in ids]
        cost = np.full((len(ids), len(detections)), np.inf, np.float32)
        for i, tid in enumerate(ids):
            t = self.tracks[tid]
            gate = self.max_distance + 10 * t.missing
            for j, d in enumerate(detections):
                if self.match_colour and d.get("colour") != t.colour:
                    continue
                dist = float(np.hypot(preds[i][0] - d["centroid"][0], preds[i][1] - d["centroid"][1]))
                if dist <= gate:
                    cost[i, j] = dist
        limit = self.max_distance + 10 * self.max_missing
        matched = assign(cost, limit)
        used_t, used_d = set(), set()
        for i, j in matched:
            tid = ids[i]
            self.tracks[tid].correct(detections[j])
            detections[j]["track_id"] = tid
            used_t.add(tid)
            used_d.add(j)
        for tid in ids:
            if tid not in used_t:
                t = self.tracks[tid]
                t.missing += 1
                if t.missing > self.max_missing:
                    del self.tracks[tid]
        for j, d in enumerate(detections):
            if j not in used_d:
                self.tracks[self.next_id] = KalmanTrack(self.next_id, d, self.trail_length)
                d["track_id"] = self.next_id
                self.next_id += 1
        return detections

    def predict_only(self, max_missing_shown: int = 2) -> list[dict]:
        """Advance every track one frame WITHOUT new detections (frame skipping).

        Returns pseudo-detections at the predicted positions for tracks that were
        seen recently. The missed-frame counter is not increased, because no
        detector ran on this frame.
        """
        out = []
        for t in self.tracks.values():
            cx, cy = t.predict()
            t.trail.append((cx, cy))
            if t.missing > max_missing_shown:
                continue
            w, h = t.size
            if self.box_format == "xyxy":
                bbox = (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))
            else:
                bbox = (int(cx - w / 2), int(cy - h / 2), int(w), int(h))
            out.append({**t.meta, "bbox": bbox, "centroid": (cx, cy), "colour": t.colour, "label": t.label,
                        "track_id": t.id, "predicted": True, "box_format": self.box_format})
        return out

    def draw_trails(self, img: np.ndarray) -> np.ndarray:
        """Draw trails and IDs. A hidden track shows a hollow circle at its predicted position."""
        for tid, t in self.tracks.items():
            col = DRAW_COLOURS.get(t.colour, (255, 255, 255))
            pts = list(t.trail)
            for i in range(1, len(pts)):
                cv2.line(img, pts[i - 1], pts[i], col, max(1, int(5 * i / len(pts))), cv2.LINE_AA)
            org = (t.position[0] + 8, t.position[1] + 18)
            if t.missing > 0:  # not seen this frame: show where the filter thinks it is
                cv2.circle(img, t.position, 10, col, 2, cv2.LINE_AA)
            cv2.putText(img, f"ID {tid}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, f"ID {tid}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img


def make_tracker(kind: str = "kalman", **kwargs) -> KalmanTracker:
    """Factory: 'kalman' -> KalmanTracker, 'centroid' -> the original CentroidTracker."""
    if kind == "centroid":
        from classical_detection import CentroidTracker
        allowed = {k: v for k, v in kwargs.items() if k in ("max_distance", "max_missing", "trail_length")}
        return CentroidTracker(**allowed)
    return KalmanTracker(**kwargs)

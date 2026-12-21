"""
counting.py
-----------
Line-crossing counter: counts tracked objects that cross a line drawn on the
video, for example "how many red balls went from left to right".

How it works
  1. The tracker gives every object a fixed track_id over time.
  2. For each tracked centroid P we compute on which SIDE of the line A-B it is,
     with the sign of the 2-D cross product

         side = (B.x - A.x) * (P.y - A.y) - (B.y - A.y) * (P.x - A.x)

     (> 0 on one side, < 0 on the other, 0 exactly on the line).
  3. When the side of a track changes between two frames, the object crossed
     the line. The new sign gives the direction.
  4. Each track is counted at most once per direction, so an object that
     wobbles on the line is not counted again and again.

Without track IDs this is impossible: we would not know that the object on
the left in frame 10 is the same object as the one on the right in frame 11.
"""

from __future__ import annotations

import cv2
import numpy as np


class LineCounter:
    """Count tracked objects crossing the line from point a to point b (pixel coordinates).

    Direction names: "forward" = from the negative to the positive side of the
    line. For a horizontal line drawn left to right, that is from top to bottom;
    for a vertical line drawn top to bottom, it is from right to left.
    """

    def __init__(self, a: tuple[int, int], b: tuple[int, int]):
        self.a, self.b = a, b
        self.last_side: dict[int, int] = {}       # track_id -> -1 or +1
        self.counted: set[tuple[int, str]] = set()  # (track_id, direction) already counted
        self.totals = {"forward": 0, "backward": 0}
        self.by_colour: dict[str, dict[str, int]] = {}
        self.events: list[dict] = []                # one row per crossing (for the CSV export)

    def side(self, p: tuple[float, float]) -> int:
        """+1 or -1 for the two sides of the line, 0 on the line."""
        (ax, ay), (bx, by) = self.a, self.b
        cross = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
        return int(np.sign(cross))

    def _within_segment(self, p: tuple[float, float]) -> bool:
        """True if p projects onto the segment A-B (not onto the line's extension)."""
        a, b, p = np.asarray(self.a, float), np.asarray(self.b, float), np.asarray(p, float)
        ab = b - a
        t = float(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9))
        return 0.0 <= t <= 1.0

    def update(self, detections: list[dict], frame_no: int = 0) -> list[dict]:
        """Check every tracked detection. Returns the crossings found in this frame."""
        new = []
        for d in detections:
            tid = d.get("track_id")
            if tid is None:
                continue
            s = self.side(d["centroid"])
            if s == 0:  # exactly on the line: wait for the next frame
                continue
            prev = self.last_side.get(tid)
            self.last_side[tid] = s
            if prev is None or prev == s or not self._within_segment(d["centroid"]):
                continue
            direction = "forward" if s > 0 else "backward"
            if (tid, direction) in self.counted:
                continue
            self.counted.add((tid, direction))
            self.totals[direction] += 1
            colour = d.get("colour", "unknown")
            self.by_colour.setdefault(colour, {"forward": 0, "backward": 0})[direction] += 1
            event = {"frame": frame_no, "track_id": tid, "colour": colour, "label": d.get("label", ""),
                     "direction": direction}
            self.events.append(event)
            new.append(event)
        return new

    def draw(self, img: np.ndarray, names: tuple[str, str] = ("forward", "backward")) -> np.ndarray:
        """Draw the line and the two totals on the image (in place) and return it."""
        cv2.line(img, self.a, self.b, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.line(img, self.a, self.b, (255, 212, 0), 2, cv2.LINE_AA)
        text = f"{names[0]}: {self.totals['forward']}    {names[1]}: {self.totals['backward']}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        x1, y1 = img.shape[1] - tw - 30, 10                     # top-right corner, dark box behind the text
        cv2.rectangle(img, (x1, y1), (x1 + tw + 20, y1 + th + 18), (40, 25, 15), -1)
        cv2.putText(img, text, (x1 + 10, y1 + th + 9), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        return img


def line_points(shape: tuple, orientation: str = "vertical", position: float = 0.5) -> tuple[tuple, tuple]:
    """End points of a full-width or full-height line at `position` (0-1) of the frame.

    vertical  : drawn top to bottom -> "forward" = moving right to left
    horizontal: drawn left to right -> "forward" = moving top to bottom
    """
    h, w = shape[:2]
    if orientation == "vertical":
        x = int(position * (w - 1))
        return (x, 0), (x, h - 1)
    y = int(position * (h - 1))
    return (0, y), (w - 1, y)


def direction_names(orientation: str) -> tuple[str, str]:
    """Human names for (forward, backward) of a line made by line_points()."""
    return ("right to left", "left to right") if orientation == "vertical" else ("down", "up")

"""Follow boxes from any detector (RF-DETR, VIAME, SAM 3, ...) from frame to frame.

This project's own implementation of the matching steps published in the ByteTrack paper
(Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box",
ECCV 2022, https://arxiv.org/abs/2110.06864): confident boxes are matched first, then the
tracks left over get a second try on the faint boxes. It uses only NumPy and SciPy (BSD).
No code was taken from Ultralytics (AGPL-3.0) or from the Kalman filter many trackers copy
from deep_sort (GPL-3.0); keep it that way. How it compares with the Ultralytics tracker it
replaced: docs/tracker-replacement-results.md.

Behaviour callers rely on:

- A new track is confirmed when the next frame matches it. Its first, held-back box is then
  reported too (VIAME's CSV keeps it as well). Tracks starting on the very first frame
  count as confirmed at once.
- Boxes and scores are the detector's own, picked by detection index, never the motion
  model's smoothed box.
- ``track_buffer`` counts tracker calls (frames fed), as VIAME's does: 30 calls are 3 s at
  10 FPS and 7.5 s at 4 FPS.
- The camera is taken to be fixed: there is no camera-motion compensation and no
  appearance matching.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

# A pair is refused above these costs (1 - overlap); the first match uses match_thresh.
FAINT_MATCH, UNCONFIRMED_MATCH = .5, .7
# Two tracks overlapping more than this are the same fish; the longer one stays.
DUPLICATE_OVERLAP = .85
# The motion model's noise, as shares of the box's size. SPEED_NOISE was chosen on tuning clips
# (docs/tracker-replacement-results.md): fish change speed more suddenly than people walking.
MEASURE_NOISE, MOVE_NOISE, SPEED_NOISE, FIRST_SPEED_NOISE = .05, .05, .025, .0625

NEW, TRACKED, LOST = 0, 1, 2


@dataclass(frozen=True)
class TrackerSettings:
    kind: str = "botsort"  # botsort | bytetrack: same matching here, both names are accepted
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True
    gmc_method: str = "none"
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.8
    with_reid: bool = False

    def tag(self) -> str:
        """Compact (Windows paths are short): bot-h45n50l10-b30-m80-f1-gnone."""
        percent = lambda value: f"{round(value * 100):02d}"
        return (f"{self.kind[:4]}-h{percent(self.track_high_thresh)}n{percent(self.new_track_thresh)}"
                f"l{percent(self.track_low_thresh)}-b{self.track_buffer}-m{percent(self.match_thresh)}"
                f"-f{int(self.fuse_score)}-g{self.gmc_method[:6]}")


DEFAULT_SETTINGS = TrackerSettings()
# VIAME's production ByteTrack thresholds (high .45, new track .50, low .10, buffer 30).
VIAME_PRODUCTION_THRESHOLDS = TrackerSettings(track_high_thresh=.45, new_track_thresh=.50,
                                              track_low_thresh=.10, track_buffer=30)


def box_overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in ``a`` with every box in ``b`` (x1 y1 x2 y2)."""
    sides = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = np.clip(sides, 0, None).prod(axis=2)
    areas = [np.clip(x[:, 2:] - x[:, :2], 0, None).prod(axis=1) for x in (a, b)]
    return shared / np.maximum(areas[0][:, None] + areas[1][None] - shared, 1e-9)


def best_pairs(similarity: np.ndarray, most_cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Row and column numbers of the one-to-one pairing with the most similarity above
    ``1 - most_cost``."""
    from scipy.optimize import linear_sum_assignment

    if not similarity.size:
        return np.empty(0, int), np.empty(0, int)
    gain = np.clip(similarity - (1 - most_cost), 0, None)
    rows, columns = linear_sum_assignment(gain, maximize=True)
    kept = gain[rows, columns] > 0
    return rows[kept], columns[kept]


class Motion:
    """Where each track should be next: a constant-speed Kalman filter.

    Centre x, centre y, width and height are filtered separately, which is exact here
    because their noise is independent. Every array has one row per track and those four
    columns: value, speed, and the three distinct entries of each 2x2 covariance.
    """

    def __init__(self, xywh: np.ndarray):
        size = xywh[:, [2, 3, 2, 3]]
        self.value, self.speed = xywh.copy(), np.zeros_like(xywh)
        self.value_var = (2 * MEASURE_NOISE * size) ** 2
        self.shared_var = np.zeros_like(xywh)
        self.speed_var = (FIRST_SPEED_NOISE * size) ** 2

    def predict(self, lost: np.ndarray) -> None:
        self.speed[lost, 2:] = 0  # An unseen fish swims on but does not keep growing.
        size = np.maximum(self.value[:, [2, 3, 2, 3]], 1)
        self.value += self.speed
        self.value[:, 2:] = np.maximum(self.value[:, 2:], 1)
        self.value_var += 2 * self.shared_var + self.speed_var + (MOVE_NOISE * size) ** 2
        self.shared_var += self.speed_var
        self.speed_var = self.speed_var + (SPEED_NOISE * size) ** 2

    def correct(self, tracks: np.ndarray, xywh: np.ndarray) -> None:
        size = np.maximum(self.value[tracks][:, [2, 3, 2, 3]], 1)
        total = self.value_var[tracks] + (MEASURE_NOISE * size) ** 2
        gain, speed_gain = self.value_var[tracks] / total, self.shared_var[tracks] / total
        error, shared = xywh - self.value[tracks], self.shared_var[tracks]
        self.value[tracks] += gain * error
        self.speed[tracks] += speed_gain * error
        self.value_var[tracks] *= 1 - gain
        self.shared_var[tracks] = (1 - gain) * shared
        self.speed_var[tracks] -= speed_gain * shared

    def boxes(self) -> np.ndarray:
        half = self.value[:, 2:] / 2
        return np.hstack([self.value[:, :2] - half, self.value[:, :2] + half])

    def join(self, other: Motion) -> None:
        for name, values in vars(self).items():
            setattr(self, name, np.vstack([values, getattr(other, name)]))

    def keep(self, tracks: np.ndarray) -> None:
        for name, values in vars(self).items():
            setattr(self, name, values[tracks])


class BoxTracker:
    """One tracker over a stream of frames; keeps its state between ``update`` calls, so
    a caller can carry tracks across video segments or reset them."""

    def __init__(self, settings: TrackerSettings = DEFAULT_SETTINGS):
        if settings.kind not in ("botsort", "bytetrack"):
            raise ValueError(f"Unknown tracker {settings.kind!r}")
        if settings.with_reid or settings.gmc_method != "none":
            raise ValueError("Appearance matching and camera-motion compensation are not supported")
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.calls = self.next_id = 0
        self.motion = Motion(np.empty((0, 4)))
        self.ids = np.empty(0, int)
        self.state = np.empty(0, int)
        self.started = np.empty(0, int)  # The call that began the track, and the last that saw it
        self.seen = np.empty(0, int)
        self.pending: dict[int, dict] = {}

    def update(self, frame: int, boxes, scores, image=None, **extra) -> list[dict]:
        """Rows ``{"id", "frame", "box", "confidence", "det_index"}`` reported for this
        frame, including the held first box of any track confirmed now. ``extra`` keys
        are copied onto each row (for example a timestamp). ``image`` is not used."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if len(boxes) != len(scores):
            raise ValueError("Boxes and scores differ in length")
        settings, self.calls = self.settings, self.calls + 1
        corner, far = boxes[:, :2], boxes[:, 2:]
        xywh = np.hstack([(corner + far) / 2, far - corner])
        confident = np.flatnonzero(scores >= settings.track_high_thresh)
        faint = np.flatnonzero((scores > settings.track_low_thresh) & (scores < settings.track_high_thresh))

        self.motion.predict(self.state == LOST)
        overlap = box_overlaps(self.motion.boxes(), boxes)
        weighted = overlap * scores if settings.fuse_score else overlap
        matched: dict[int, int] = {}  # Track position -> detection index

        def match(tracks, detections, similarity, most_cost):
            rows, columns = best_pairs(similarity[np.ix_(tracks, detections)], most_cost)
            matched.update(zip(tracks[rows].tolist(), detections[columns].tolist()))
            return np.delete(tracks, rows), np.delete(detections, columns)

        left, confident = match(np.flatnonzero(self.state != NEW), confident, weighted, settings.match_thresh)
        match(left[self.state[left] == TRACKED], faint, overlap, FAINT_MATCH)
        _, confident = match(np.flatnonzero(self.state == NEW), confident, weighted, UNCONFIRMED_MATCH)

        rows = []
        if matched:
            tracks, found = np.array(list(matched)), np.array(list(matched.values()))
            self.motion.correct(tracks, xywh[found])
            self.state[tracks], self.seen[tracks] = TRACKED, self.calls
            for identity, index in sorted(zip(self.ids[tracks].tolist(), found.tolist())):
                held = self.pending.pop(identity, None)
                rows += ([held] if held else []) + [self._row(identity, frame, boxes, scores, index, extra)]

        unseen = self.seen != self.calls
        dropped = unseen & ((self.state == NEW) | (self.calls - self.seen > settings.track_buffer))
        self.state[unseen] = LOST
        self._keep(~(dropped | self._duplicates(dropped)))
        rows += self._start(confident[scores[confident] >= settings.new_track_thresh],
                            frame, boxes, scores, xywh, extra)
        return rows

    def _duplicates(self, dropped: np.ndarray) -> np.ndarray:
        """Of a followed and a lost track in the same place, the one with the shorter history."""
        repeated = np.zeros(len(self.ids), bool)
        followed = np.flatnonzero((self.state == TRACKED) & ~dropped)
        lost = np.flatnonzero((self.state == LOST) & ~dropped)
        if len(followed) and len(lost):
            boxes = self.motion.boxes()
            for a, b in np.argwhere(box_overlaps(boxes[followed], boxes[lost]) > DUPLICATE_OVERLAP):
                one, two = followed[a], lost[b]
                longer = self.seen[one] - self.started[one] > self.seen[two] - self.started[two]
                repeated[two if longer else one] = True
        return repeated

    def _start(self, detections, frame, boxes, scores, xywh, extra) -> list[dict]:
        if not len(detections):
            return []
        ids = self.next_id + 1 + np.arange(len(detections))
        self.next_id += len(detections)
        first, now = self.calls == 1, np.full(len(detections), self.calls)
        self.motion.join(Motion(xywh[detections]))
        self.ids, self.started = np.append(self.ids, ids), np.append(self.started, now)
        self.state = np.append(self.state, np.full(len(detections), TRACKED if first else NEW))
        self.seen = np.append(self.seen, now)
        rows = [self._row(int(i), frame, boxes, scores, int(d), extra) for i, d in zip(ids, detections)]
        if first:
            return rows
        self.pending.update((row["id"], row) for row in rows)
        return []

    def _keep(self, kept: np.ndarray) -> None:
        if kept.all():
            return
        for identity in self.ids[~kept].tolist():
            self.pending.pop(identity, None)
        self.motion.keep(kept)
        for name in ("ids", "state", "started", "seen"):
            setattr(self, name, getattr(self, name)[kept])

    @staticmethod
    def _row(track_id: int, frame: int, boxes, scores, index: int, extra: dict) -> dict:
        return {"id": track_id, "frame": frame, "box": [float(v) for v in boxes[index]],
                "confidence": float(scores[index]), "det_index": index} | extra


def track_stream(frames: Iterable[tuple[int, np.ndarray, np.ndarray]],
                 settings: TrackerSettings = DEFAULT_SETTINGS) -> Iterator[dict]:
    """Track ``(frame, boxes_xyxy, scores)`` items fed in order; frames with no boxes
    must still be fed (with empty arrays) so lost tracks age correctly."""
    tracker = BoxTracker(settings)
    for frame, boxes, scores in frames:
        yield from tracker.update(frame, boxes, scores)


def with_overrides(settings: TrackerSettings, **values) -> TrackerSettings:
    return replace(settings, **values)

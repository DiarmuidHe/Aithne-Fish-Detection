"""The fish tracker used by the AWS function. It must not need Ultralytics (AGPL-3.0)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.services.box_tracking import BoxTracker, TrackerSettings, track_stream

PRODUCTION = TrackerSettings(kind="bytetrack", track_high_thresh=.45, track_low_thresh=.10,
                             new_track_thresh=.50, track_buffer=30)


def fish(x, y=100, w=60, h=40):
    return [x, y, x + w, y + h]


def run(frames, settings=PRODUCTION):
    """``frames`` is a list of [(box, score), ...]."""
    return list(track_stream(((i, np.array([b for b, _ in f]), np.array([s for _, s in f]))
                              for i, f in enumerate(frames)), settings))


def test_tracker_never_loads_ultralytics():
    code = ("import sys, numpy as np\nfrom app.services.box_tracking import BoxTracker\n"
            "t = BoxTracker()\nfor f in range(3): t.update(f, np.array([[0, 0, 9, 9.]]), np.array([.9]))\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('ultralytics', 'lap', 'torch')))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_a_faint_box_keeps_a_track_but_never_starts_one():
    rows = run([[(fish(100 + 5 * i), .9 if i < 4 else .2), (fish(700), .3)] for i in range(8)])
    assert len({r["id"] for r in rows}) == 1 and [r["frame"] for r in rows] == list(range(8))
    assert rows[-1]["confidence"] == pytest.approx(.2)


def test_a_box_seen_once_is_not_reported_unless_it_was_on_the_first_frame():
    assert run([[(fish(0), .9)], [(fish(0), .9), (fish(500), .9)], [(fish(0), .9)]])[-1]["frame"] == 2
    assert {r["box"][0] for r in run([[(fish(0), .9)], [(fish(500), .9)], []])} == {0.0}


def test_two_fish_that_cross_keep_their_ids():
    frames = [[(fish(100 + 12 * i, 100), .9), (fish(500 - 12 * i, 118), .8)] for i in range(34)]
    rows = run(frames)
    for index in (0, 1):
        assert len({r["id"] for r in rows if r["det_index"] == index}) == 1


def test_track_buffer_counts_calls():
    settings = TrackerSettings(track_buffer=5)
    for gap, tracks in ((5, 1), (6, 2)):
        rows = run([[(fish(100), .9)]] * 3 + [[]] * gap + [[(fish(100), .9)]] * 3, settings)
        assert len({r["id"] for r in rows}) == tracks, gap


def test_state_carries_over_until_reset_and_extra_fields_are_kept():
    tracker = BoxTracker(PRODUCTION)
    box, score = np.array([fish(100)]), np.array([.9])
    first = tracker.update(0, box, score, t=1.5)[0]
    assert first == {"id": 1, "frame": 0, "box": [100.0, 100.0, 160.0, 140.0], "confidence": .9,
                     "det_index": 0, "t": 1.5}
    assert tracker.update(1, box, score)[0]["id"] == 1
    tracker.reset()
    assert tracker.update(0, np.array([fish(900)]), score)[0]["id"] == 1


def test_every_detection_belongs_to_at_most_one_track():
    rng, frames = np.random.default_rng(1), []
    for _ in range(60):
        frames.append([(fish(*rng.uniform(0, 300, 2)), float(rng.uniform(.05, 1))) for _ in range(rng.integers(0, 25))])
    rows = run(frames)
    assert len({(r["frame"], r["det_index"]) for r in rows}) == len(rows)
    assert len({(r["frame"], r["id"]) for r in rows}) == len(rows)
    assert min(r["confidence"] for r in rows) > .10
    assert all(r["box"] == pytest.approx(frames[r["frame"]][r["det_index"]][0]) for r in rows)


@pytest.mark.parametrize("values", [{"kind": "sort"}, {"with_reid": True}, {"gmc_method": "sparseOptFlow"}])
def test_unsupported_settings_are_refused(values):
    with pytest.raises(ValueError):
        BoxTracker(TrackerSettings(**values))


def test_aws_image_does_not_install_ultralytics():
    root = Path(__file__).resolve().parents[1]
    packages = (root / "deploy/aws/lambda-requirements.txt").read_text(encoding="utf-8").splitlines()
    assert not [line for line in packages if line.startswith(("ultralytics", "lap"))]
    docker = (root / "Dockerfile.lambda").read_text(encoding="utf-8")
    assert "ultralytics==" not in docker and "! python -c 'import ultralytics'" in docker

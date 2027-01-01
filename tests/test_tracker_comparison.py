import math
import random

import pytest

from app.services.external_datasets import _clear_counts, _identity_counts
from scripts.tracker_comparison import raw_counts, sampled, scores

BOX = [100.0, 100.0, 200.0, 160.0]


def clip_of(truth: dict) -> dict:
    return {"frames": sorted(truth), "truth": truth}


def test_scores_on_cases_worked_out_by_hand():
    truth = {f: [(7, BOX)] for f in range(10)}
    perfect = scores([raw_counts(clip_of(truth), [[f, 1, *BOX, .9] for f in range(10)])])
    assert [perfect[k] for k in ("HOTA", "IDF1", "MOTA", "IDSW", "Frag")] == pytest.approx([1, 1, 1, 0, 0])

    # Every box is right but the identity changes half-way: each half covers 5 of 10 frames.
    split = scores([raw_counts(clip_of(truth), [[f, 1 + (f >= 5), *BOX, .9] for f in range(10)])])
    assert split["HOTA"] == pytest.approx(math.sqrt(.5)) and split["IDF1"] == pytest.approx(.5)
    assert (split["IDSW"], split["Frag"], split["MOTA"]) == (1, 0, pytest.approx(.9))

    # Two frames missed in the middle: one fragment, no switch.
    gap = scores([raw_counts(clip_of(truth), [[f, 1, *BOX, .9] for f in range(10) if f not in (4, 5)])])
    assert (gap["IDSW"], gap["Frag"], gap["HOTA"]) == (0, 1, pytest.approx(.8))


def test_identity_and_clear_scores_agree_with_evaluate_mot():
    rng = random.Random(3)
    truth, rows, people, model = {}, [], {}, {}
    for frame in range(40):
        truth[frame], people[frame], model[frame] = [], [], []
        for fish in range(6):
            x, y = 40 * fish + 3 * frame, 50 + 9 * fish
            truth[frame].append((fish, [x, y, x + 60, y + 40]))
            people[frame].append({"track_id": fish, "x": x, "y": y, "w": 60, "h": 40})
            if rng.random() < .8:
                shift, identity = rng.uniform(-14, 14), fish if rng.random() < .9 else rng.randrange(9)
                if identity in {r["track_id"] for r in model[frame]}:
                    continue
                rows.append([frame, identity, x + shift, y, x + shift + 60, y + 40, .9])
                model[frame].append({"track_id": identity, "x": x + shift, "y": y, "w": 60, "h": 40})
    counts = raw_counts(clip_of(truth), rows)
    assert counts["idtp"] == _identity_counts(people, model, .5)["idtp"]
    clear = _clear_counts(people, model, .5)
    assert (counts["tp"], counts["idsw"]) == (clear["tp"], clear["idsw"])


def test_sampling_matches_the_website():
    assert sampled(10, 29.97) == [0, 3, 6, 9]
    assert sampled(6, 5.0) == [0, 1, 2, 3, 4, 5]  # Slower than 10 FPS: every frame

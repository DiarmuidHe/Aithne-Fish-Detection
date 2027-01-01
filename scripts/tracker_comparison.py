"""Compare fish trackers on exactly the same saved boxes.

PowerShell, from the repository root (one GPU job, then CPU only):

    $env:FISHIAL_PREPROCESS='none'
    .venv\\Scripts\\python.exe -m scripts.tracker_comparison detect
    .venv\\Scripts\\python.exe -m scripts.tracker_comparison track NAME
    .venv\\Scripts\\python.exe -m scripts.tracker_comparison score NAME [NAME ...]

``detect`` saves SmartBay Round 3's boxes. ``track`` runs whatever tracker
``app/services/box_tracking.py`` holds today over them and saves its tracks as NAME, so an
old tracker's results outlive its code. ``score`` compares saved results with people's
tracks: HOTA (Luiten et al. 2021), IDF1, MOTA, ID switches and fragments. The metrics are
written here from their published definitions, not TrackEval itself; IDF1 and MOTA are
checked against ``evaluate_mot`` in tests/test_tracker_comparison.py.

Clip groups, fixed on 2026-12-31 before any tracker was scored:
- tune: BrackishMOT's tuning split, and DIGI4ECO's Ancona and OBSEA. Settings may be chosen here.
- held-out: BrackishMOT's held-out split, and DIGI4ECO's SmartBay1 and SmartBay2.
- unlabelled: ordinary SmartBay clips. Only counts can be compared.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("data/outputs/tracker-replacement-20261231")
ROUND3 = Path("data/outputs/smartbay-rounds/round-3-train")
CHECKPOINT = ROUND3 / "models/rfdetr-nano-round-3-train/train/checkpoint_best_total.pth"
DIGI = Path("data/external/digi4eco-20701225/DIGI4ECO_tracking_dataset")
BRACKISH = Path("data/external/brackishmot")
BRACKISH_TRUTH = Path("data/training/brackishmot-v1/ground_truth.csv")
PART1 = Path("data/outputs/murky-water-20261011/part1")
VIDEOS = {"ANERIS-2025-12-24": Path("data/external/smartbay-ANERIS-EMUAS1_2025-12-24_0006/ANERIS-EMUAS1_2025-12-24_0006.mp4"),
          "Cam1-2026-03-02": Path("data/external/smartbay-SmartBayCam1_2026-03-02_1253/SmartBayCam1_2026-03-02_1253.mp4"),
          "Cam1-2019-07-09": Path("data/outputs/smartbay-clips/SmartBayCam1_2019-07-09_1026/SmartBayCam1_2019-07-09_1026.mp4"),
          "upload-85ea19d4-source": Path("data/uploads/a4c21f04-e342-405f-a187-715f15a41555.mp4")}
FLOOR, FPS = .10, 10.0  # What the website uses: detector score and sampling rate
PRODUCTION = {"kind": "bytetrack", "track_high_thresh": .45, "track_low_thresh": .10,
              "new_track_thresh": .50, "track_buffer": 30, "match_thresh": .9}
ALPHAS = np.arange(1, 20) * .05


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def sampled(frames: int, source_fps: float, fps: float = FPS) -> list[int]:
    """The frames model_inference.py analyses."""
    step = source_fps / min(source_fps, fps)
    out, index = [], 0
    while round(index * step) < frames:
        out.append(round(index * step))
        index += 1
    return out


# --------------------------------------------------------------- detection --

def video_frames(path: Path, wanted: list[int]):
    """The wanted frames only: the others are skipped without being converted to images."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        index = 0
        for frame in wanted:
            while index <= frame:
                if not capture.grab():
                    return
                index += 1
            yield frame, capture.retrieve()[1]
    finally:
        capture.release()


def ahead(items, size: int = 16):
    """Read images on a second thread while the GPU works; order is unchanged."""
    waiting, end = queue.Queue(size), object()

    def fill():
        for item in items:
            waiting.put(item)
        waiting.put(end)

    threading.Thread(target=fill, daemon=True).start()
    return iter(waiting.get, end)


def detect_stage() -> None:
    """Round 3's boxes on the frames the website would analyse, one frame at a time as it does."""
    import cv2

    from scripts.student_detector import load_student, sha256

    digest = sha256(CHECKPOINT)
    model = load_student({"path": str(CHECKPOINT), "sha256": digest})

    def run(name: str, fps: float, count: int, images) -> None:
        target, started, frames = OUT / "detections" / f"{name}.json", time.perf_counter(), {}
        for frame, image in ahead(images):
            found = model.predict(image[:, :, ::-1].copy(), threshold=FLOOR, include_source_image=False)
            found = found[found.class_id == 0]
            frames[frame] = [found.xyxy.round(2).tolist(), [round(float(s), 5) for s in found.confidence]]
        save(target, {"fps": fps, "model_sha256": digest, "count": count, "frames": frames})
        print(name, len(frames), "frames", sum(len(v[1]) for v in frames.values()), "boxes",
              f"{time.perf_counter() - started:.0f} s", flush=True)

    videos = {f"digi4eco/{p.name}": p / "video.mp4" for p in sorted(DIGI.iterdir()) if (p / "video.mp4").is_file()}
    videos |= {f"smartbay/{name}": path for name, path in VIDEOS.items()}
    for name, path in videos.items():
        if not (OUT / "detections" / f"{name}.json").exists():
            capture = cv2.VideoCapture(str(path))
            fps, count = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            run(name, fps, count, video_frames(path, sampled(count, fps)))
    manifest = read(PART1 / "manifest.json")
    for sequence, facts in manifest["sequences"].items():
        name = f"brackish/{sequence.replace('/', '__')}"
        if not (OUT / "detections" / f"{name}.json").exists():
            positions = [p for p in manifest["analysed_positions"]["batch-10fps"] if p < facts["frames"]]
            folder = BRACKISH / sequence / "img1"
            run(name, 15.0, facts["frames"], ((p, cv2.imread(str(folder / f"{p + 1:06d}.jpg"))) for p in positions))


# ------------------------------------------------------------------- clips --

def digi_truth(name: str) -> dict[int, list]:
    from scripts.digi4eco_check import parse_cvat

    truth = defaultdict(list)
    for row in parse_cvat(DIGI / name / "annotations.xml")[1]:
        truth[row["frame"]].append((row["track"], row["box"]))
    return truth


def brackish_truth() -> dict[str, dict[int, list]]:
    truth = defaultdict(lambda: defaultdict(list))
    with BRACKISH_TRUTH.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            x, y, w, h = (float(row[k]) for k in "xywh")
            truth[row["sequence"]][int(row["frame"]) - 1].append((int(row["track_id"]), [x, y, x + w, y + h]))
    return truth


def clips(truth: bool = True):
    """Every clip: name, group, dataset, analysed frames, detections and people's tracks."""
    for name in ("Ancona", "OBSEA", "SmartBay1", "SmartBay2"):
        saved = read(OUT / f"detections/digi4eco/{name}.json")
        frames = [f for f in sampled(saved["count"], saved["fps"]) if str(f) in saved["frames"]]
        yield {"name": f"digi4eco/{name}", "group": "tune" if name in ("Ancona", "OBSEA") else "held-out",
               "set": "DIGI4ECO", "frames": frames, "boxes": {f: saved["frames"][str(f)] for f in frames},
               "truth": digi_truth(name) if truth else None}
    manifest, people = read(PART1 / "manifest.json"), brackish_truth() if truth else {}
    tuning = set(manifest["split"]["tuning"])
    for sequence, facts in manifest["sequences"].items():
        frames = [p for p in manifest["analysed_positions"]["batch-10fps"] if p < facts["frames"]]
        key = sequence.replace("/", "__")
        group = "tune" if sequence in tuning else "held-out"
        ours = read(OUT / f"detections/brackish/{key}.json")["frames"]
        viame = defaultdict(lambda: [[], []])
        with (PART1 / f"detections/0.10/{key}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if row and not row[0].startswith("#"):
                    boxes, scores = viame[int(row[1][:-4]) - 1]
                    boxes.append([float(v) for v in row[3:7]])
                    scores.append(float(row[7]))
        for source, boxes in (("round-3", {f: ours[str(f)] for f in frames}), ("viame", {f: viame[f] for f in frames})):
            yield {"name": f"brackish-{source}/{key}", "group": group, "set": f"BrackishMOT ({source} boxes)",
                   "frames": frames, "boxes": boxes, "truth": people.get(sequence, {}) if truth else None}
    for path in sorted((OUT / "detections/smartbay").glob("*.json")):
        saved = read(path)
        frames = [f for f in sampled(saved["count"], saved["fps"]) if str(f) in saved["frames"]]
        yield {"name": f"smartbay/{path.stem}", "group": "unlabelled", "set": "SmartBay clips", "frames": frames,
               "boxes": {f: saved["frames"][str(f)] for f in frames}, "truth": None}
    for path in sorted((ROUND3 / "student/rfdetr-nano").glob("*/frames.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        boxes = {r["frame"]: [[b for b, s in zip(r["boxes"], r["scores"]) if s >= FLOOR],
                              [s for s in r["scores"] if s >= FLOOR]] for r in rows}
        first = min(boxes)
        frames = [first + f for f in sampled(max(boxes) - first + 1, 15.0)]
        yield {"name": f"window/{path.parent.name}", "group": "unlabelled", "set": "SmartBay test windows",
               "frames": frames, "boxes": {f: boxes.get(f, [[], []]) for f in frames}, "truth": None}


# ---------------------------------------------------------------- tracking --

def run_tracker(clip: dict, tracker) -> tuple[list[list], float]:
    rows, seconds = [], 0.0
    for frame in clip["frames"]:
        boxes, scores = clip["boxes"][frame]
        boxes, scores = np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(scores, dtype=np.float32)
        started = time.perf_counter()
        found = tracker.update(frame, boxes, scores)
        seconds += time.perf_counter() - started
        rows += [[r["frame"], r["id"], *(round(v, 2) for v in r["box"]), round(r["confidence"], 4)] for r in found]
    return rows, seconds


def track_stage(name: str, match: float) -> None:
    from app.services.box_tracking import BoxTracker, TrackerSettings

    target = OUT / "tracks" / f"{name}.json"
    if target.exists():
        raise SystemExit(f"{target} exists; results are never overwritten")
    settings = TrackerSettings(**PRODUCTION | {"match_thresh": match})
    run_tracker({"frames": [0, 1], "boxes": {f: [[[0, 0, 9, 9]], [.9]] for f in (0, 1)}},
                BoxTracker(settings))  # Imports stay out of the timing
    results = {}
    for clip in clips(truth=False):
        rows, seconds = run_tracker(clip, BoxTracker(settings))
        results[clip["name"]] = {"rows": rows, "seconds": seconds, "frames": len(clip["frames"])}
    save(target, {"settings": settings.__dict__, "clips": results})
    print(name, len(results), "clips,", round(1000 * sum(r["seconds"] for r in results.values())
                                              / sum(r["frames"] for r in results.values()), 3), "ms a frame")


# ----------------------------------------------------------------- metrics --

def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)  # noqa: E731
    return shared / np.maximum(area(a)[:, None] + area(b)[None] - shared, 1e-9)


def raw_counts(clip: dict, rows: list[list]) -> dict:
    """Everything the scores need, as sums that can be added up across clips."""
    from scipy.optimize import linear_sum_assignment

    predicted = defaultdict(list)
    for frame, identity, *box, _score in rows:
        predicted[frame].append((identity, box))
    people_ids = {t: i for i, t in enumerate(sorted({t for f in clip["frames"] for t, _ in clip["truth"].get(f, [])}))}
    model_ids = {t: i for i, t in enumerate(sorted({r[1] for r in rows}))}
    people_n, model_n = np.zeros(len(people_ids)), np.zeros(len(model_ids))
    soft, hard = np.zeros((len(people_ids), len(model_ids))), np.zeros((len(people_ids), len(model_ids)))
    frames = []
    for frame in clip["frames"]:
        gt, pr = clip["truth"].get(frame, []), predicted.get(frame, [])
        g, p = np.array([people_ids[t] for t, _ in gt], int), np.array([model_ids[t] for t, _ in pr], int)
        iou = (overlaps(np.array([b for _, b in gt], float), np.array([b for _, b in pr], float))
               if len(g) and len(p) else np.zeros((len(g), len(p))))
        people_n[g] += 1
        model_n[p] += 1
        if iou.size:
            soft[np.ix_(g, p)] += iou / np.maximum(iou.sum(0)[None] + iou.sum(1)[:, None] - iou, 1e-9) * (iou > 0)
            hard[np.ix_(g, p)] += iou >= .5
        frames.append((g, p, iou))
    # HOTA: one matching per frame, favouring pairs that agree over the whole clip.
    whole = soft / np.maximum(people_n[:, None] + model_n[None] - soft, 1e-9)
    tp, matches = np.zeros(len(ALPHAS)), np.zeros((len(ALPHAS), *soft.shape))
    for g, p, iou in frames:
        if iou.size:
            i, j = linear_sum_assignment(-whole[np.ix_(g, p)] * iou)
            for a, alpha in enumerate(ALPHAS):
                keep = iou[i, j] >= alpha - 1e-9
                tp[a] += keep.sum()
                np.add.at(matches[a], (g[i[keep]], p[j[keep]]), 1)
    association = (matches * matches / np.maximum(people_n[None, :, None] + model_n[None, None] - matches, 1)).sum((1, 2))
    # IDF1: one identity pairing for the clip.
    i, j = linear_sum_assignment(-hard)
    # MOTA, ID switches and fragments: frame by frame, keeping the previous pairing if it still fits.
    clear_tp = switches = fragments = 0
    last, before, seen_gap = {}, {}, {}
    for g, p, iou in frames:
        now = {}
        if iou.size:
            kept = np.array([[before.get(a) == b for b in p] for a in g])
            score = np.where(iou >= .5, iou + 1000 * kept, 0)
            for a, b in zip(*linear_sum_assignment(-score)):
                if score[a, b] > 0:
                    now[g[a]] = p[b]
        for person in g:
            if person in now:
                switches += person in last and last[person] != now[person]
                fragments += seen_gap.get(person, False)
                seen_gap[person], last[person] = False, now[person]
            elif person in last:
                seen_gap[person] = True
        clear_tp, before = clear_tp + len(now), now
    return {"people": float(people_n.sum()), "model": float(model_n.sum()), "hota_tp": tp, "hota_ass": association,
            "idtp": float(hard[i, j].sum()), "tp": clear_tp, "idsw": int(switches), "frag": int(fragments),
            "people_tracks": len(people_ids), "tracks": len(model_ids)}


def scores(counts: list[dict]) -> dict:
    total = {k: sum(c[k] for c in counts) for k in counts[0]}
    people, model, tp = total["people"], total["model"], total["hota_tp"]
    det = tp / np.maximum(people + model - tp, 1)
    ass = total["hota_ass"] / np.maximum(tp, 1)
    return {"HOTA": float(np.sqrt(det * ass).mean()), "DetA": float(det.mean()), "AssA": float(ass.mean()),
            "IDF1": 2 * total["idtp"] / max(1, people + model),
            "MOTA": (2 * total["tp"] - model - total["idsw"]) / people if people else math.nan,
            "IDSW": total["idsw"], "Frag": total["frag"], "tracks": total["tracks"],
            "people_tracks": total["people_tracks"], "model_boxes": int(model), "people_boxes": int(people)}


def paired_interval(old: list[dict], new: list[dict], metric: str, rounds: int = 2000) -> list[float]:
    """95% range of new minus old when the clips are redrawn at random (seeded)."""
    rng, gains = np.random.default_rng(0), []
    for _ in range(rounds):
        picks = rng.integers(0, len(old), len(old))
        gains.append(scores([new[i] for i in picks])[metric] - scores([old[i] for i in picks])[metric])
    return [float(v) for v in np.nanpercentile(gains, [2.5, 97.5])]


def count_all(job: tuple[dict, list[list]]) -> list[dict]:
    clip, results = job
    return [raw_counts(clip, rows) for rows in results]


def score_stage(names: list[str], group: str | None) -> dict:
    saved = {name: read(OUT / "tracks" / f"{name}.json")["clips"] for name in names}
    counts, lengths = {n: defaultdict(list) for n in names}, {n: defaultdict(list) for n in names}
    per_clip = {}
    chosen = [clip for clip in clips() if not group or clip["group"] == group]
    labelled = [clip for clip in chosen if clip["truth"] is not None]
    for clip in labelled:  # Plain dicts of the analysed frames can be sent to other processes
        clip["truth"] = {f: clip["truth"].get(f, []) for f in clip["frames"]}
        clip["boxes"] = None
    with ProcessPoolExecutor(6) as pool:
        jobs = [(clip, [saved[n][clip["name"]]["rows"] for n in names]) for clip in labelled]
        counted = {clip["name"]: result for clip, result in zip(labelled, pool.map(count_all, jobs, chunksize=4))}
    for clip in chosen:
        key = f"{clip['group']} | {clip['set']}"
        per_clip[clip["name"]] = {"group": clip["group"]}
        for number, name in enumerate(names):
            entry = saved[name][clip["name"]]
            sizes = defaultdict(int)
            for row in entry["rows"]:
                sizes[row[1]] += 1
            lengths[name][key].append((len(sizes), sum(v >= 5 for v in sizes.values()), len(entry["rows"]),
                                       entry["seconds"], entry["frames"]))
            per_clip[clip["name"]][name] = {"tracks": len(sizes)}
            if clip["truth"] is not None:
                count = counted[clip["name"]][number]
                counts[name][key].append(count)
                per_clip[clip["name"]][name] |= scores([count])
    report = {"clips": per_clip, "groups": {}}
    for key in lengths[names[0]]:
        report["groups"][key] = {}
        for name in names:
            tracks, long, boxes, seconds, frames = map(sum, zip(*lengths[name][key]))
            row = {"clips": len(lengths[name][key]), "tracks": tracks, "tracks_5_frames": long, "boxes": boxes,
                   "ms_per_frame": 1000 * seconds / frames}
            if counts[name][key]:
                row |= scores(counts[name][key])
                if name != names[0] and len(counts[name][key]) > 5:
                    row["change_95"] = {m: paired_interval(counts[names[0]][key], counts[name][key], m)
                                        for m in ("HOTA", "IDF1", "MOTA")}
            report["groups"][key][name] = row
    save(OUT / f"score-{group or 'all'}-{'-vs-'.join(names)}.json", report)
    for key, rows in report["groups"].items():
        print(f"\n{key} ({rows[names[0]]['clips']} clips)")
        for name, row in rows.items():
            print(f"  {name:14}", "  ".join(f"{k} {row[k]:.4f}" if isinstance(row[k], float) else f"{k} {row[k]}"
                                            for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag", "people_tracks", "tracks",
                                                      "tracks_5_frames", "boxes", "ms_per_frame") if k in row))
            for metric, (low, high) in row.get("change_95", {}).items():
                print(f"    {metric} change 95%: {low:+.4f} to {high:+.4f}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["detect", "track", "score"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--group", choices=["tune", "held-out", "unlabelled"])
    parser.add_argument("--match", type=float, default=PRODUCTION["match_thresh"], help="track: the match limit")
    args = parser.parse_args()
    if args.stage == "detect":
        detect_stage()
    elif args.stage == "track":
        track_stage(*args.names, args.match)
    else:
        score_stage(args.names, args.group)


if __name__ == "__main__":
    main()

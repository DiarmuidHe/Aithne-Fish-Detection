"""Run one local detector and write tracked observations in the worker's CSV format."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

TOO_LONG_EXIT_CODE = 3


def _load_detector(engine: str, model_id: str, checkpoint: Path, confidence: float):
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Kept in the job's log: a GPU that failed to load only shows up as a slow run.
    print(f"device={device}")
    if engine == "rfdetr":
        from rfdetr import RFDETRNano

        model = RFDETRNano.from_checkpoint(checkpoint, device=device)

        def detect(frame):
            detections = model.predict(frame[:, :, ::-1].copy(), threshold=confidence,
                                       include_source_image=False)
            fish = detections[detections.class_id == 0]
            return fish.xyxy, fish.confidence, ["fish"] * len(fish)

    elif engine == "sam3":
        from scripts.smartbay_archive_scan.detector import FishDetector

        model = FishDetector(checkpoint, device="0" if device == "cuda:0" else device, conf=confidence)

        def detect(frame):
            boxes, scores, _ = model.detect(frame)
            return boxes, scores, ["fish"] * len(scores)

    elif engine == "fishial":
        from scripts.external_fish import load_fishial_detector

        predict = load_fishial_detector(checkpoint, confidence, device)

        def detect(frame):
            rows = predict(frame)
            return [row[:4] for row in rows], [row[4] for row in rows], ["fish"] * len(rows)

    elif engine == "yolo":
        from ultralytics import YOLO

        from scripts.external_fish import _dill_types_only

        with _dill_types_only():
            model = YOLO(str(checkpoint))
        size = int(model.ckpt.get("train_args", {}).get("imgsz", 640))
        # The pinned Marine Institute checkpoint includes one jellyfish class.
        classes = ([key for key, name in model.names.items() if name != "Aurelia aurita"]
                   if model_id == "marine-institute" else None)

        def detect(frame):
            result = model.predict(frame, conf=confidence, imgsz=size, device=device,
                                   classes=classes, verbose=False)[0]
            labels = [result.names[int(class_id)] for class_id in result.boxes.cls.tolist()]
            return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), labels

    else:
        raise ValueError(f"Unknown model engine: {engine}")
    return detect


def main() -> None:
    from app.services.external_datasets import sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model_id")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--score", type=float, required=True)
    parser.add_argument("--high", type=float, required=True)
    parser.add_argument("--low", type=float, required=True)
    parser.add_argument("--new", type=float, required=True)
    parser.add_argument("--buffer", type=int, required=True)
    parser.add_argument("--max-seconds", type=float,
                        help="Stop if the footage runs longer than this, whatever its header says")
    args = parser.parse_args()

    if sha256(args.checkpoint) != args.sha256:
        raise ValueError("Model checkpoint checksum does not match the catalog.")

    import cv2

    from app.services.box_tracking import BoxTracker, TrackerSettings

    capture = cv2.VideoCapture(str(args.video))
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Cannot decode the source video at a known frame rate.")
        detect = _load_detector(args.engine, args.model_id, args.checkpoint, args.score)
        tracker = BoxTracker(TrackerSettings(
            kind="bytetrack", track_high_thresh=args.high, track_low_thresh=args.low,
            new_track_thresh=args.new, track_buffer=args.buffer,
            match_thresh=.9,  # Splits fewer fish than .8: docs/tracker-replacement-results.md
        ))
        source_step = source_fps / min(source_fps, args.fps)
        source_frame = sampled_frames = 0
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            while capture.grab():
                if args.max_seconds and source_frame / source_fps > args.max_seconds:
                    raise SystemExit(TOO_LONG_EXIT_CODE)
                if source_frame == round(sampled_frames * source_step):
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode source frame {source_frame}.")
                    boxes, scores, labels = detect(frame)
                    for row in tracker.update(source_frame, boxes, scores, labels=labels):
                        writer.writerow([
                            row["id"], args.video.name, row["frame"], *row["box"], row["confidence"],
                            -1, row["labels"][row["det_index"]], row["confidence"],
                        ])
                    sampled_frames += 1
                source_frame += 1
        if sampled_frames == 0:
            raise ValueError("The source video contains no decodable frames.")
    finally:
        capture.release()


if __name__ == "__main__":
    main()

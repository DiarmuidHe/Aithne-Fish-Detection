"""Server-owned choices for uploaded-video detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.config import Settings

DEFAULT_MODEL_ID = "default"
# The one model packed into the Lambda image (Dockerfile.lambda).
LAMBDA_MODEL_ID = "smartbay-round-3"
VIAME_DEIM = Path(__file__).resolve().parents[1] / "viame_pipelines/tracker_fish_no_motion.pipe"
VIAME_FUSION = Path("configs/pipelines/tracker_default_fish_fusion.pipe")


@dataclass(frozen=True)
class DetectionModel:
    id: str
    label: str
    engine: Literal["viame", "rfdetr", "yolo", "sam3", "fishial"]
    description: str
    pipeline: Path
    checkpoint: Path | None = None
    sha256: str | None = None
    threshold: float = 0.25
    requires_review: bool = False

    def unavailable_reason(self, settings: Settings) -> str | None:
        if settings.job_queue_backend == "sqs":
            # The weights are in Lambda's image, not on the server answering this.
            return None if self.id == LAMBDA_MODEL_ID else "This model does not run on AWS."
        if self.engine == "viame":
            if self.id != DEFAULT_MODEL_ID and settings.effective_deployment_mode == "mock":
                return "Requires a VIAME GPU worker."
        elif not settings.detection_models_enabled:
            return "The worker's model runtime is disabled."
        elif self.checkpoint is None or not self.checkpoint.is_file():
            return "The model checkpoint is missing on this server."
        return None


def detection_models(settings: Settings) -> dict[str, DetectionModel]:
    deim = DetectionModel(
        "viame-deim", "VIAME DEIMv2", "viame",
        "The standalone fish detector with ByteTrack.",
        VIAME_DEIM,
    )
    fusion = DetectionModel(
        "viame-fusion", "VIAME motion fusion", "viame",
        "Combines DEIMv2 with a motion-channel RF-DETR detector.",
        settings.viame_root / VIAME_FUSION,
    )
    default_label, default_description = settings.model_name, "The configured processing pipeline."
    if settings.effective_deployment_mode == "mock":
        default_label, default_description = "Sample detections", "Runs the demo fixture."
    else:
        for model in (deim, fusion):
            if settings.viame_tracker_pipeline.name == model.pipeline.name:
                default_label, default_description = model.label, model.description
                break

    models = {
        DEFAULT_MODEL_ID: DetectionModel(
            DEFAULT_MODEL_ID, default_label, "viame", default_description, settings.viame_tracker_pipeline,
        ),
    }
    for model in (deim, fusion):
        if settings.viame_tracker_pipeline.name != model.pipeline.name or settings.effective_deployment_mode == "mock":
            models[model.id] = model

    rounds = settings.output_root / "smartbay-rounds"
    local = settings.detection_model_root
    weights = [
        ("smartbay-round-3", "SmartBay Round 3", "rfdetr", "RF-DETR Nano trained on SmartBay archive footage.",
         settings.smartbay_round_3_checkpoint
         or rounds / "round-3-train/models/rfdetr-nano-round-3-train/train/checkpoint_best_total.pth",
         "963efccf08303d8e228ebc78437f6fcb8340f22da0914d68b105acc5c7203d4a", 0.45),
        ("smartbay-round-2", "SmartBay Round 2", "rfdetr", "The previous SmartBay RF-DETR Nano training round.",
         rounds / "round-2-train/models/rfdetr-nano-round-2-train/train/checkpoint_best_total.pth",
         "7029209142aff4fa580658c196c5af62b2d76df634d74452ad35e37ad906e1b6", 0.45),
        ("smartbay-round-1", "SmartBay Round 1", "rfdetr", "The first SmartBay RF-DETR Nano training round.",
         rounds / "round-1/cloud/models/rfdetr-nano-round-1/train/checkpoint_best_total.pth",
         "fcbbc1d49e7a252b4192d44cdd3d47e1fee30d4e6fb3cf24d3a794a1c2c6d889", 0.50),
        ("smartbay-pilot", "SmartBay RF-DETR pilot", "rfdetr", "The original single-video student.",
         settings.output_root / "sam3-botsort-20261014/models/rfdetr-nano-85ea19d4-db7b-4ed7-90a0-a8acccba2b0c/train/checkpoint_best_total.pth",
         "23543b8cb1572272b5b23cd3de86cd1b38f7cfd6dd739ccf2e56c2564fab72e0", 0.55),
        ("sam3", "SAM 3", "sam3", "Text-prompted fish detection with the prompt “fish”.",
         local / "sam3/sam3.pt",
         "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e", 0.25),
        ("marine-institute", "Marine Institute SmartBay YOLOv8s", "yolo", "Detects fish and predicts species.",
         settings.output_root / "marine-institute-yolo-20261017/smartbay-species-model-yolo8s.pt",
         "c169888577547b4776ffdf8688a548f26d0ce2b840456584b9341d45c96fa160", 0.25),
        ("murky-water-a", "Murky Water YOLO · A", "yolo", "The first murky-water training variant.",
         local / "murky-water-20261011/A/fish-20261011T210326Z/weights/best.pt",
         "ddbcbc280bf820b5211901036a24f5a158fb8c751cf7c5f34d2b4fa12bc3e7b4", 0.25),
        ("murky-water-b", "Murky Water YOLO · B", "yolo", "The second murky-water training variant.",
         local / "murky-water-20261011/B/fish-20261011T213911Z/weights/best.pt",
         "8f78637ff149b99b2c0f26f28e233373cdc44a61f645f71f227270a1afd021a1", 0.25),
        ("fishial", "Fishial YOLOv12", "fishial", "Fishial's local fish detector.",
         local / "fishial/model.ts",
         "78b7c1b2eabd563e7a5d98135e791e4e6fa75c0dd88e119133c3a3f5260bdbbd", 0.25),
        ("megalodon", "FathomNet Megalodon", "yolo", "Detects marine objects. Review each track before counting it as a fish.",
         local / "megalodon/mbari-megalodon-yolov8x.pt",
         "24fe6d9808fdd44b64d2fbfc23bbe6455520eb7b392d3664c92cbcdf88a09196", 0.25),
    ]
    for model_id, label, engine, description, checkpoint, digest, threshold in weights:
        models[model_id] = DetectionModel(
            model_id, label, engine, description, Path(f"{engine}-bytetrack"),
            checkpoint, digest, threshold, requires_review=model_id == "megalodon",
        )
    if settings.job_queue_backend == "sqs":
        return {LAMBDA_MODEL_ID: models[LAMBDA_MODEL_ID]}
    return models

"""Run custom model inference in an isolated, time-limited worker subprocess."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from app.config import Settings
from app.services.detection_models import DetectionModel
from app.services.viame_runner import VIAMERunner, VIAMERunnerError, VIAMERunResult, _captured_text
from app.workers.model_inference import TOO_LONG_EXIT_CODE

logger = logging.getLogger(__name__)


class ModelRunner(VIAMERunner):
    def __init__(self, settings: Settings, model: DetectionModel):
        super().__init__(settings)
        self.model = model

    def run(self, video_path: Path, job_id: uuid.UUID, pipeline_path: Path | None = None) -> VIAMERunResult:
        model = self.model
        if model.checkpoint is None or model.sha256 is None:
            raise VIAMERunnerError("The selected model has no trusted checkpoint.")
        run_dir = self._create_run_dir(job_id)
        output = run_dir / "viame_tracks.csv"
        stdout = run_dir / "model_stdout.log"
        stderr = run_dir / "model_stderr.log"
        (run_dir / "input_list.txt").write_text(f"{video_path}\n", encoding="utf-8")
        settings = self.settings
        command = [
            str(settings.detection_model_python or sys.executable), "-m", "app.workers.model_inference",
            model.engine, model.id, str(model.checkpoint), model.sha256, str(video_path), str(output),
            "--fps", str(settings.viame_downsample_fps),
            "--score", str(settings.viame_detector_score_threshold),
            "--high", str(settings.viame_tracker_high_threshold),
            "--low", str(settings.viame_tracker_low_threshold),
            "--new", str(settings.viame_tracker_new_track_threshold),
            "--buffer", str(settings.viame_tracker_buffer_frames),
        ]
        if settings.max_upload_duration_seconds:
            command += ["--max-seconds", str(settings.max_upload_duration_seconds)]
        env = os.environ | {
            "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false", "HF_HUB_OFFLINE": "1",
            "YOLO_CONFIG_DIR": str(run_dir.resolve()),
        }
        started = time.monotonic()
        try:
            result = subprocess.run(
                command, env=env, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=settings.viame_timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout.write_text(_captured_text(exc.stdout), encoding="utf-8")
            stderr.write_text(_captured_text(exc.stderr), encoding="utf-8")
            raise VIAMERunnerError(f"{model.label} timed out. See worker logs.") from exc
        stdout.write_text(result.stdout, encoding="utf-8")
        stderr.write_text(result.stderr, encoding="utf-8")
        if result.returncode == TOO_LONG_EXIT_CODE:
            raise VIAMERunnerError("This video is longer than the upload limit.")
        if result.returncode != 0 or not output.is_file():
            # On Lambda the log file above is deleted with the rest of the job's files.
            logger.error("model failed job_id=%s exit_code=%s stderr=%s", job_id,
                         result.returncode, result.stderr[-4000:])
            raise VIAMERunnerError(f"{model.label} failed during inference. See worker logs.")
        return VIAMERunResult(
            run_dir.parent, run_dir, output, stdout, stderr, 0, time.monotonic() - started,
            pipeline_path or model.pipeline,
        )

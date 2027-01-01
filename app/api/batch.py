"""Partial-success batch operations using the same single-video services."""

import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.videos import create_annotated_video, requested_detection_model
from app.config import Settings, get_settings
from app.api.deps import get_user_db
from app.schemas.video import VideoAnnotationStarted
from app.services.job_queue import JobDispatchError
from app.services.video_deletion import delete_video
from app.services.video_service import ProcessingModelConflict, enqueue_video_processing

router = APIRouter(prefix="/batch", tags=["batch"])
logger = logging.getLogger(__name__)


class BatchRequest(BaseModel):
    video_ids: list[uuid.UUID] = Field(min_length=1, max_length=100)
    model_id: str | None = Field(default=None, max_length=64)


@router.post("/{action}")
def batch_action(action: Literal["process", "annotate", "delete"], payload: BatchRequest,
                 db: Session = Depends(get_user_db), settings: Settings = Depends(get_settings)):
    model = requested_detection_model(settings, payload.model_id) if action == "process" else None
    results = []
    for video_id in dict.fromkeys(payload.video_ids):
        try:
            if action == "process":
                job = enqueue_video_processing(db, video_id, settings, model)
                result = {"video_id": video_id, "status": job.status, "job_id": job.id}
                # Release locks even when enqueue returned an existing job.
                db.commit()
            elif action == "delete":
                delete_video(db, video_id, settings)
                result = {"video_id": video_id, "status": "deleted"}
            else:
                annotation = create_annotated_video(video_id, Response(), True, db, settings)
                result = ({"video_id": video_id, "status": "started"}
                          if isinstance(annotation, VideoAnnotationStarted) else
                          {"video_id": video_id, "status": "completed", "url": annotation.url})
            results.append({**result, "ok": True})
        except (LookupError, HTTPException, ProcessingModelConflict, JobDispatchError) as exc:
            db.rollback()
            results.append({"video_id": video_id, "ok": False, "status": "failed",
                            "error": exc.detail if isinstance(exc, HTTPException) else str(exc)})
        except Exception:
            db.rollback()
            logger.exception("Batch action failed action=%s video_id=%s", action, video_id)
            results.append({"video_id": video_id, "ok": False, "status": "failed",
                            "error": "Action failed. See server logs."})
    succeeded = sum(row["ok"] for row in results)
    return {"results": results, "total": len(results), "succeeded": succeeded,
            "failed": len(results) - succeeded}

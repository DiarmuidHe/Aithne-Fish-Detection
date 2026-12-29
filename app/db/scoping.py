"""Per-account isolation, applied to every query a signed-in request makes.

``app.api.deps.get_user_db`` marks the request's session with the account it serves.
From then on every ORM SELECT on that session, ``Session.get`` included, only sees
rows that account owns. An endpoint cannot forget the check, and somebody else's
record is indistinguishable from one that does not exist.

Sessions without the mark (the workers, migrations, scripts) are not restricted.
"""

from __future__ import annotations

import uuid

from sqlalchemy import event, select
from sqlalchemy.orm import Session, with_loader_criteria

from app.db.models import (
    AuthSession,
    CvatSync,
    FishDetection,
    FishTrack,
    LiveFishDetection,
    LiveFishTrack,
    LiveMonitorSession,
    LoginAttempt,
    ProcessingJob,
    ReviewedSpecies,
    ReviewRegion,
    User,
    Video,
    WorkerHeartbeat,
)

OWNER_KEY = "owner_id"
# Execution option for the rare query that must look across accounts. Select bare
# columns with it, never entities: a loaded entity stays in the session.
ALL_OWNERS = "all_owners"

# Tables that hold no account's footage or results. tests/test_auth.py fails when a
# model is in neither this set nor the criteria below, so a new table needs a decision.
UNSCOPED = frozenset({User, AuthSession, LoginAttempt, WorkerHeartbeat})


def owner_conditions(owner_id: uuid.UUID) -> dict[type, object]:
    """Which rows of each owned model belong to ``owner_id``."""

    # Core tables inside the subqueries, so the criteria are not applied to themselves.
    videos, tracks = Video.__table__, FishTrack.__table__
    sessions, live_tracks = LiveMonitorSession.__table__, LiveFishTrack.__table__
    my_videos = select(videos.c.id).where(videos.c.owner_id == owner_id)
    my_sessions = select(sessions.c.id).where(sessions.c.owner_id == owner_id)
    return {
        Video: Video.owner_id == owner_id,
        ProcessingJob: ProcessingJob.video_id.in_(my_videos),
        FishTrack: FishTrack.video_id.in_(my_videos),
        FishDetection: FishDetection.fish_track_id.in_(
            select(tracks.c.id).where(tracks.c.video_id.in_(my_videos))),
        CvatSync: CvatSync.video_id.in_(my_videos),
        ReviewRegion: ReviewRegion.video_id.in_(my_videos),
        ReviewedSpecies: ReviewedSpecies.video_id.in_(my_videos),
        LiveMonitorSession: LiveMonitorSession.owner_id == owner_id,
        LiveFishTrack: LiveFishTrack.session_id.in_(my_sessions),
        LiveFishDetection: LiveFishDetection.track_id.in_(
            select(live_tracks.c.id).where(live_tracks.c.session_id.in_(my_sessions))),
    }


@event.listens_for(Session, "do_orm_execute")
def _restrict_to_owner(state) -> None:
    owner_id = state.session.info.get(OWNER_KEY)
    if (
        owner_id is None
        or not state.is_select
        or not state.is_orm_statement
        # Refreshing an object this session already holds.
        or state.is_column_load
        or state.execution_options.get(ALL_OWNERS)
    ):
        return
    state.statement = state.statement.options(*(
        with_loader_criteria(model, condition, include_aliases=True)
        for model, condition in owner_conditions(owner_id).items()
    ))

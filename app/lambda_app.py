"""The two apps ``app.lambda_start`` can run. Imported only after the secrets are loaded."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import sys

from starlette.applications import Starlette
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.config import get_settings

logger = logging.getLogger(__name__)


class GatewayVisitor:
    """Gives the app the visitor's real address, which sign-in throttling counts.

    API Gateway reports it in its own description of the request. The adapter writes that
    to this header last, over anything a visitor sent under the same name.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            context = [value for name, value in scope["headers"] if name == b"x-amzn-request-context"]
            address = "unknown"
            with contextlib.suppress(ValueError, KeyError, TypeError, IndexError):
                address = str(json.loads(context[-1])["identity"]["sourceIp"])
            scope = {**scope, "client": (address, 0), "scheme": "https"}
        await self.app(scope, receive, send)


def website():
    from app.main import app

    # API Gateway does not compress a streamed answer, which Caddy did on the server.
    return GZipMiddleware(GatewayVisitor(app), minimum_size=1024)


def tasks():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    return Starlette(routes=[Route("/events", receive_event, methods=["POST"])])


async def receive_event(request: Request) -> JSONResponse:
    from starlette.concurrency import run_in_threadpool

    event = await request.json()
    try:
        return JSONResponse({"ok": True, "result": await run_in_threadpool(run_task, event)})
    except Exception as exc:
        # The details go to the log, not to the caller.
        logger.exception("task failed task=%s", event.get("task"))
        return JSONResponse({"ok": False, "error": type(exc).__name__})


def run_task(event: dict) -> str:
    settings = get_settings()
    if event["task"] == "annotate-part":
        from app.db.database import SessionLocal
        from app.services.annotation_parts import run_part

        return run_part(event, settings, SessionLocal)
    if event["task"] == "cut-clips":
        from app.db.database import SessionLocal
        from app.services import background_clips

        return background_clips.run(event, settings, SessionLocal)
    if event["task"] == "migrate":
        from alembic import command
        from alembic.config import Config

        command.upgrade(Config("alembic.ini"), "head")
        return "The database is up to date."
    if event["task"] == "manage":
        return _manage(event)
    raise ValueError("Unknown task")


def _manage(event: dict) -> str:
    """``python -m app.manage``, with any password read from Parameter Store."""

    from app.manage import main

    arguments, typed = list(event["arguments"]), ""
    if name := event.get("password_parameter"):
        import boto3

        found = boto3.client("ssm").get_parameter(Name=name, WithDecryption=True)
        arguments.append("--password-stdin")
        typed = found["Parameter"]["Value"]
    said, before = io.StringIO(), sys.stdin
    sys.stdin = io.StringIO(typed)
    try:
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            main(arguments)
    except SystemExit:
        pass  # argparse has printed what was wrong with the arguments
    finally:
        sys.stdin = before
    return said.getvalue().strip()

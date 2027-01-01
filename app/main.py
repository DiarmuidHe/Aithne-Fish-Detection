from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api import analytics, auth, batch, cvat, exports, jobs, live, species, system, tracks, videos
from app.api.deps import require_user
from app.config import Settings, get_settings
from app.db.database import SessionLocal, init_db
from app.security import SecurityMiddleware
from app.services.annotation_parts import close_abandoned_annotations
from app.services.auth import check_deployment
from app.services.job_queue import close_abandoned_jobs
from app.services.storage import ObjectMissing, StorageError

logger = logging.getLogger(__name__)
ABANDONED_JOB_CHECK_SECONDS = 60

# Paths the API owns. The single-page app is served for everything else, so an
# unknown path under one of these is a 404 rather than a page of HTML.
API_PREFIXES = frozenset(
    {
        "auth", "videos", "jobs", "tracks", "system", "batch", "exports", "analytics", "live",
        "species", "cvat",
        "health", "static", "legacy", "docs", "redoc", "openapi.json",
    }
)

# Windows resolves some of these from the registry, where .js can come back as
# text/plain. A wrong type on the bundle stops the app from starting at all.
ASSET_MEDIA_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".map": "application/json",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings = get_settings()
    check_deployment(settings)
    settings.upload_root.mkdir(parents=True, exist_ok=True)
    settings.job_root.mkdir(parents=True, exist_ok=True)
    settings.output_root.mkdir(parents=True, exist_ok=True)
    if settings.auto_create_tables:
        init_db()
    sweeper = (asyncio.create_task(_close_abandoned_jobs(settings))
               if settings.job_queue_backend == "sqs" and not settings.on_lambda else None)
    yield
    if sweeper:
        sweeper.cancel()


async def _close_abandoned_jobs(settings: Settings) -> None:
    """Lambda has no process here to notice when a job it was running disappears."""

    while True:
        try:
            await asyncio.to_thread(_close_abandoned, settings)
        except Exception:  # noqa: BLE001 - the database may be restarting
            logger.exception("abandoned jobs could not be checked")
        await asyncio.sleep(ABANDONED_JOB_CHECK_SECONDS)


def _close_abandoned(settings: Settings) -> None:
    close_abandoned_jobs(SessionLocal, settings)
    close_abandoned_annotations(SessionLocal, settings)


_last_check = float("-inf")


def check_abandoned_jobs(settings: Settings = Depends(get_settings)) -> None:
    """The same check when the website itself runs on Lambda, where no loop can.

    Only somebody looking at the site can notice an abandoned job, so it is enough to
    look before answering them, at most once a minute.
    """

    global _last_check
    if not settings.on_lambda or time.monotonic() - _last_check < ABANDONED_JOB_CHECK_SECONDS:
        return
    _last_check = time.monotonic()
    try:
        _close_abandoned(settings)
    except Exception:  # noqa: BLE001 - the request itself may still succeed
        logger.exception("abandoned jobs could not be checked")


APP_ROOT = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=APP_ROOT / "templates")

# The generated docs are replaced by the signed-in, non-production ones below.
app = FastAPI(title=get_settings().app_name, version="0.2.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(SecurityMiddleware)


@app.exception_handler(StorageError)
def storage_failed(request: Request, exc: StorageError) -> JSONResponse:
    code = (status.HTTP_404_NOT_FOUND if isinstance(exc, ObjectMissing)
            else status.HTTP_503_SERVICE_UNAVAILABLE)
    return JSONResponse({"detail": str(exc)}, code)


def _dist(settings: Settings) -> Path:
    return settings.frontend_dist.expanduser().resolve()


@app.get("/static/app/{asset_path:path}", include_in_schema=False)
def spa_asset(asset_path: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Serve one built asset. A missing asset is a 404, never the app shell."""

    root = _dist(settings)
    try:
        resolved = (root / asset_path).resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found") from exc
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")

    # Asset filenames carry a content hash, so they can be cached indefinitely.
    cache = "public, max-age=31536000, immutable" if resolved.parent.name == "assets" else "no-store"
    return FileResponse(
        resolved,
        media_type=ASSET_MEDIA_TYPES.get(resolved.suffix.lower()),
        headers={"Cache-Control": cache},
    )


# Registered after the route above so /static/app never reaches this mount.
app.mount("/static", StaticFiles(directory=APP_ROOT / "static"), name="static")
app.include_router(auth.router)
# Required here as well as by each endpoint's own session, so an endpoint that needs
# no database is closed too.
for feature in (videos, jobs, tracks, system, batch, exports, analytics, live, species, cvat):
    app.include_router(feature.router, dependencies=[Depends(require_user), Depends(check_abandoned_jobs)])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _development_only(settings: Settings = Depends(get_settings)) -> None:
    if settings.is_production:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")


@app.get("/openapi.json", include_in_schema=False,
         dependencies=[Depends(_development_only), Depends(require_user)])
def openapi_schema() -> dict:
    return app.openapi()


@app.get("/docs", response_class=HTMLResponse, include_in_schema=False,
         dependencies=[Depends(_development_only), Depends(require_user)])
def api_docs() -> HTMLResponse:
    return get_swagger_ui_html(openapi_url="/openapi.json", title=app.title)


@app.get("/legacy", response_class=HTMLResponse, include_in_schema=False,
         dependencies=[Depends(require_user)])
def legacy_dashboard(request: Request):
    """The previous server-rendered dashboard, kept until parity is signed off."""

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"app_name": get_settings().app_name},
    )


# Registered last: every path that is not the API and not a static asset is a
# client route, and the app resolves it in the browser.
@app.get("/{client_route:path}", response_class=HTMLResponse, include_in_schema=False)
def spa(client_route: str, settings: Settings = Depends(get_settings)) -> HTMLResponse:
    head, _, tail = client_route.partition("/")
    # `/live` is both a client route and the API's prefix. The API has no bare
    # `/live` endpoint, so the page wins there, while `/live/...`, `/static/...`
    # and every other unmatched API path stay a 404 instead of a page of HTML.
    if head in API_PREFIXES and tail:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")

    index = _dist(settings) / "index.html"
    if not index.is_file():
        return HTMLResponse(_unbuilt_shell(settings), status_code=status.HTTP_200_OK)
    return HTMLResponse(
        index.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


def _unbuilt_shell(settings: Settings) -> str:
    """Shown when the bundle is absent, which means the build step was skipped."""

    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{settings.app_name}</title></head><body><div id=\"root\">"
        "<h1>The dashboard has not been built</h1>"
        "<p>Run <code>npm install &amp;&amp; npm run build</code> in <code>frontend/</code>, "
        "or use <code>docker compose up -d --build</code>, which runs the build for you.</p>"
        "<p>The JSON API is unaffected: see <a href=\"/docs\">/docs</a>.</p>"
        "</div></body></html>"
    )

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LIVE_SOURCE_KEY_PATTERN = re.compile(r"^[a-z0-9-]{1,64}$")
DEFAULT_CORAL_CITY_URL = "https://www.coralcitycamera.com/"
PREPROCESS_MODES = ("none", "white_balance", "clahe", "both", "funie_gan")
# Blend weights for species_quality.track_quality. Crop size and sharpness dominate
# because they are what Fishial's classifier actually needs; detector confidence is
# weakest because it measures "is this a fish", not "is this crop identifiable".
DEFAULT_QUALITY_WEIGHTS: dict[str, float] = {
    "short_side": 3.0, "sharpness": 2.0, "confidence": 1.0,
    "contrast": 1.5, "colorfulness": 1.0, "frames": 1.5,
}


class LiveCameraSource(BaseModel):
    """One administrator-configured camera.

    The API selects a camera by ``key`` only; URLs never travel from a client into
    the resolver, which would make FFmpeg/yt-dlp an SSRF sink.
    """

    key: str
    label: str
    url: str
    location: str | None = None
    # Optional key into app.services.species_region.REGIONS. Unset means "no
    # regional filtering", so a camera we have no species list for never regresses.
    region: str | None = None
    # A page a human can actually watch this camera on. Chrome plays no HLS, so a
    # bare .m3u8 handed to an operator is a black frame stuck at 0:00 even while
    # the camera is broadcasting normally; the UI links here instead.
    info_url: str | None = None
    # Licence/credit line carried through to the UI. The ONC cameras are
    # non-commercial, which an operator preparing a demo has to be able to see.
    attribution: str | None = None


SMARTBAY_INFO_URL = "https://smartbay.marine.ie/"
SMARTBAY_ATTRIBUTION = "Marine Institute SmartBay Observatory (CC BY 4.0)"
ONC_INFO_URL = "https://www.oceannetworks.ca/multimedia/live-cameras/"
# Not the CC BY 4.0 that covers ONC's data portal: the live camera video is
# share-alike and NON-COMMERCIAL, so these thirteen are unsuitable for a
# commercial demo. The string is carried to the UI so that is visible there.
ONC_ATTRIBUTION = "Ocean Networks Canada (CC BY-NC-SA 3.0)"
ONC_MEDIA_BASE = "https://media.oceannetworks.ca:4935/rtplive"


def _onc(key: str, label: str, location: str, stream: str) -> dict[str, str]:
    """One ONC seafloor camera.

    ``region`` is deliberately never set: species_region has no Northeast Pacific
    list, and the filter is opt-in, so unset accepts every name rather than
    silently dropping identifications.
    """

    return {"key": key, "label": label, "location": location,
            "url": f"{ONC_MEDIA_BASE}/{stream}/playlist.m3u8",
            "info_url": ONC_INFO_URL, "attribution": ONC_ATTRIBUTION}


DEFAULT_LIVE_SOURCES: list[dict[str, str]] = [
    # Coral City has no curated species list, so it stays unset: the filter is
    # opt-in per camera and unset means every name is accepted.
    {"key": "coral-city", "label": "Coral City Camera", "location": "Miami, Florida",
     "url": DEFAULT_CORAL_CITY_URL},
    {"key": "smartbay-cam1", "label": "SmartBay Cam 1", "location": "Galway Bay, Ireland",
     "region": "north_east_atlantic", "info_url": SMARTBAY_INFO_URL,
     "attribution": SMARTBAY_ATTRIBUTION,
     "url": "https://live.heanet.ie/261512497d1945a09c73de7f05421dd9/ngrp:_all/playlist.m3u8"},
    {"key": "smartbay-cam2", "label": "SmartBay Cam 2", "location": "Galway Bay, Ireland",
     "region": "north_east_atlantic", "info_url": SMARTBAY_INFO_URL,
     "attribution": SMARTBAY_ATTRIBUTION,
     "url": "https://live.heanet.ie/6c3ea7d05d754f26ba324d2a59c5d26b/ngrp:_all/playlist.m3u8"},
    {"key": "smartbay-cam3", "label": "SmartBay Cam 3 (ANERIS EMUAS)", "location": "Galway Bay, Ireland",
     "region": "north_east_atlantic", "info_url": SMARTBAY_INFO_URL,
     "attribution": SMARTBAY_ATTRIBUTION,
     "url": "https://live.heanet.ie/7b451dbe046149c4bba3d0e93792fae6/ngrp:_all/playlist.m3u8"},
    # --- Ocean Networks Canada. Duty-cycled: typically five minutes at the top of
    # each hour, some every four hours. Between windows the playlist 404s, which is
    # the schedule rather than a fault, so the health probe reports it as idle.
    _onc("onc-folger-pinnacle", "ONC Folger Pinnacle", "Barkley Sound, BC",
         "AXISQ6074EPTZACCC8EACA579"),
    _onc("onc-china-creek", "ONC China Creek", "Alberni Inlet, BC", "AXISCAMB8A44FB27F40"),
    _onc("onc-campbell-river", "ONC Campbell River", "Campbell River, BC", "AXISCAMB8A44F271FBC"),
    _onc("onc-digby-island", "ONC Digby Island", "Prince Rupert, BC", "AXISCAMB8A44F271FE9"),
    _onc("onc-kitamaat-village", "ONC Kitamaat Village", "Douglas Channel, BC",
         "AXISCAMACCC8ED95D9B"),
    _onc("onc-hartley-bay", "ONC Hartley Bay", "Hartley Bay, BC", "AXISCAMB8A44F78A6A8"),
    _onc("onc-holyrood-bay", "ONC Holyrood Bay", "Conception Bay, NL", "SUBCRAYFIN21017"),
    _onc("onc-barkley-axis", "ONC Barkley Canyon Axis", "Barkley Canyon, BC",
         "AXISCAMB8A44F720E0D"),
    _onc("onc-barkley-upper-slope", "ONC Barkley Canyon Upper Slope", "Barkley Canyon, BC",
         "Z3CAM50009901224910005"),
    _onc("onc-cascadia-basin", "ONC Cascadia Basin", "Cascadia Basin, BC",
         "Z3CAM50016501240910002"),
    _onc("onc-clayoquot-bullseye", "ONC Clayoquot Bullseye", "Clayoquot Slope, BC",
         "SUBCCAMMK6HDC_17690"),
    _onc("onc-endeavour-mothra", "ONC Endeavour Mothra", "Endeavour Ridge",
         "DRAGONFISHSUBC13113"),
    _onc("onc-tempo-mini", "ONC Tempo Mini — Main Endeavour", "Endeavour Ridge",
         "SMOOVECAMTEMPOMINISMO002"),
]


class Settings(BaseSettings):
    app_name: str = "Aithne"
    # A closed set, so a typo such as "prod" stops the app instead of quietly
    # running it with development's relaxed settings.
    environment: Literal["development", "test", "production"] = "development"

    # --- Accounts and sessions (see app.services.auth) ---
    # Signs session tokens. Required in production. Unset elsewhere means a random
    # key per process, so everyone is signed out when the API restarts.
    jwt_secret: SecretStr | None = None
    # Both limits apply: the session ends at whichever comes first.
    session_max_hours: float = Field(default=12.0, gt=0, le=24 * 30)
    session_idle_minutes: float = Field(default=120.0, gt=0)
    # Unset follows the environment: Secure in production, plain on http://localhost.
    session_cookie_secure: bool | None = None
    # Failed sign-ins tolerated per window: from one address against one account,
    # from one address in total, and against one account from anywhere.
    login_window_seconds: int = Field(default=900, ge=1)
    login_max_per_account_and_address: int = Field(default=5, ge=1)
    login_max_per_address: int = Field(default=30, ge=1)
    login_max_per_account: int = Field(default=100, ge=1)
    # Hostnames this deployment answers to, comma separated. "*" is refused in production.
    allowed_hosts: str = "*"

    database_url: str = "postgresql+psycopg://fish:fish@localhost:5432/fish_monitor"
    # Connections this process keeps, and how many more it may open when busy.
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    auto_create_tables: bool = False

    # The built single-page app. FastAPI serves it; there is no Node at runtime.
    frontend_dist: Path = Path("frontend/dist")

    upload_root: Path = Path("data/uploads")
    job_root: Path = Path("data/jobs")
    output_root: Path = Path("data/outputs")
    detection_model_root: Path = Path("data/models")
    detection_models_enabled: bool = False
    detection_model_python: Path | None = None
    max_upload_bytes: int = 5 * 1024 * 1024 * 1024
    allowed_video_extensions: str = ".mp4,.mov,.avi,.mkv"
    # Longest video a person may upload. Saved live recordings are not uploads and are
    # not limited by it. 0 turns the limit off.
    max_upload_duration_seconds: float = Field(default=600.0, ge=0)

    # --- AWS (see docs/deployment-aws.md) ---
    # Where new files go. Files already on disk stay readable after a switch to S3.
    storage_backend: Literal["local", "s3"] = "local"
    # Who runs detection: this deployment's own worker, or Lambda through SQS.
    job_queue_backend: Literal["local", "sqs"] = "local"
    aws_region: str = ""
    s3_bucket: str = ""
    # Life of a link to view a file. Long enough to watch a ten-minute video.
    s3_link_seconds: int = Field(default=900, ge=60, le=3600)
    # Life of the permission to upload one file: a large video on a slow line.
    s3_upload_link_seconds: int = Field(default=3600, ge=60, le=6 * 3600)
    # Tests only: an S3/SQS simulator in place of AWS.
    aws_endpoint_url: str = ""
    # Set by app.lambda_start. Lambda freezes the process between requests, so nothing
    # may be left running once a response has been sent.
    on_lambda: bool = False
    # The Lambda function that draws annotated videos, in parts, and cuts fish clips.
    # Empty: done here, while the browser waits.
    annotation_function: str = ""
    annotation_part_seconds: float = Field(default=150.0, ge=10)
    annotation_max_parts: int = Field(default=8, ge=1, le=50)
    sqs_queue_url: str = ""
    # A queued job Lambda never picked up is closed after this long, so it can be
    # retried. Generous, because starting a GPU and clearing a backlog both take time.
    sqs_job_give_up_seconds: int = Field(default=6 * 3600, ge=600)
    # Overrides where the Round 3 weights are: inside the Lambda image they are not
    # under OUTPUT_ROOT.
    smartbay_round_3_checkpoint: Path | None = None

    # Explicitly opt in to local CVAT synchronization for development uploads.
    cvat_dev_mode: bool = False
    cvat_url: str = "http://host.docker.internal:8080"
    cvat_public_url: str = "http://localhost:8080"
    cvat_access_token: SecretStr | None = None
    cvat_username: str | None = None
    cvat_password: SecretStr | None = None

    viame_mock: bool = False
    deployment_mode: Literal["auto", "mock", "gpu"] = "auto"
    viame_root: Path = Path("/opt/noaa/viame")
    viame_setup_script: Path = Path("/opt/noaa/viame/setup_viame.sh")
    viame_tracker_pipeline: Path = Path(
        "/opt/noaa/viame/configs/pipelines/tracker_default_fish_fusion.pipe"
    )
    viame_detector_pipeline: Path = Path(
        "/opt/noaa/viame/configs/pipelines/detector_default_fish_no_motion.pipe"
    )
    viame_timeout_seconds: int = 4 * 60 * 60
    viame_sample_csv: Path = Path("app/fixtures/sample_viame_output.csv")
    viame_downsample_fps: float = Field(default=10.0, gt=0)
    viame_frame_number_offset: int = 0
    viame_detector_score_threshold: float = Field(default=0.10, ge=0, le=1)
    viame_tracker_high_threshold: float = Field(default=0.45, ge=0, le=1)
    viame_tracker_low_threshold: float = Field(default=0.10, ge=0, le=1)
    viame_tracker_new_track_threshold: float = Field(default=0.50, ge=0, le=1)
    viame_tracker_buffer_frames: int = Field(default=30, ge=1)
    viame_run_command: str = Field(
        default=(
            'source "$VIAME_SETUP_SCRIPT" && kwiver runner '
            '-I "$VIAME_ROOT/configs/pipelines" "$VIAME_PIPELINE" '
            '-s "input:video_filename=$VIAME_INPUT_VIDEO" '
            '-s "input:video_reader:type=vidl_ffmpeg" '
            '-s "downsampler:target_frame_rate=$VIAME_DOWNSAMPLE_FPS" '
            '-s "downsampler:renumber_frames=false" '
            '-s "detector:detector:onnx:score_thresh=$VIAME_DETECTOR_SCORE_THRESHOLD" '
            '-s "tracker:track_objects:bytetrack:high_thresh=$VIAME_TRACKER_HIGH_THRESHOLD" '
            '-s "tracker:track_objects:bytetrack:low_thresh=$VIAME_TRACKER_LOW_THRESHOLD" '
            '-s "tracker:track_objects:bytetrack:new_track_thresh=$VIAME_TRACKER_NEW_TRACK_THRESHOLD" '
            '-s "tracker:track_objects:bytetrack:track_buffer=$VIAME_TRACKER_BUFFER_FRAMES" '
            '-s "track_writer:file_name=$VIAME_OUTPUT_CSV"'
        ),
        description="Admin-controlled command executed by bash -lc after trusted env setup.",
    )

    # --- Track thumbnails: one small crop per fish, shown in the track table ---
    # A little wider than the box so the fish reads as a shape rather than a
    # rectangle of scales, but no wider: compared side by side on Coral City
    # footage, 1.9 left the animal too small to name in a 44px table cell while
    # 1.45 fills it. Never below 1.0 - that would crop into the fish.
    thumbnail_zoom_margin: float = Field(default=1.45, ge=1.0)
    thumbnail_min_crop_pixels: int = Field(default=64, ge=16)

    # --- Species reference photos: what the named species actually looks like ---
    # A name returned by a classifier is a claim, and the only way an operator can
    # check it is to compare the fish on screen with the animal the name refers to.
    # One photo is fetched per species, ever, and cached on disk beside a sidecar
    # recording its licence and where it came from; nothing is fetched per fish.
    # A deployment with no egress can drop its own <slug>.jpg files into the root
    # instead, and an unresolved species simply shows no photo.
    species_reference_enabled: bool = True
    species_reference_root: Path = Path("data/species-reference")
    species_reference_api_base_url: str = "https://api.inaturalist.org/v1"
    # Only openly licensed photos are stored. An all-rights-reserved observation
    # photo is not ours to cache and serve, so such a species keeps no image. The
    # no-derivatives licences are included because the photo is shown whole, beside
    # its credit, and is never cropped, annotated or composited.
    species_reference_allowed_licences: str = (
        "cc0,pd,cc-by,cc-by-sa,cc-by-nd,cc-by-nc,cc-by-nc-sa,cc-by-nc-nd"
    )
    species_reference_timeout_seconds: float = Field(default=10.0, gt=0)
    # A name the source does not know must not be asked about on every page view.
    species_reference_retry_after_seconds: float = Field(default=24 * 3600.0, ge=0)
    species_reference_max_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    # How many uncached names one request may go and fetch. The rest come back
    # unresolved and are fetched by the next request rather than holding this one.
    species_reference_max_lookups_per_request: int = Field(default=8, ge=0, le=50)
    # Extra photos kept for a species an operator has opened for a closer look. One
    # portrait answers "is this roughly that animal?"; choosing between two similar
    # wrasse needs more than one angle. Fetched only when someone actually opens
    # the viewer, never as part of drawing a table, and then cached like the first.
    species_reference_gallery_size: int = Field(default=6, ge=0, le=24)

    # How hard H.264 works on an annotated video. Faster presets make larger files.
    annotation_preset: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium"] = "fast"
    annotation_crf: int = Field(default=20, ge=0, le=51)
    clip_padding_seconds: float = Field(default=0.6, ge=0)
    clip_zoom_margin: float = Field(default=2.2, ge=1.0)
    clip_min_crop_pixels: int = Field(default=128, ge=16)
    clip_output_short_side: int = Field(default=260, ge=64)

    # Camera registry, overridable as a JSON array in LIVE_SOURCE_REGISTRY so a
    # deployment can retarget or trim the list without a code change.
    live_source_registry: list[LiveCameraSource] = Field(
        default_factory=lambda: [LiveCameraSource(**entry) for entry in DEFAULT_LIVE_SOURCES],
        description="Ordered list of selectable cameras; administrator configuration only.",
    )
    # Retained so existing .env files keep retargeting the Coral City entry.
    coral_city_url: str = DEFAULT_CORAL_CITY_URL
    live_default_source_key: str = "coral-city"
    live_monitor_enabled: bool = False
    # --- Which cameras are broadcasting right now ---
    # Most of the registry is duty-cycled (the ONC cameras typically run five
    # minutes an hour), so "the camera is in the dropdown" says nothing about
    # whether starting a session will get frames. One short GET per configured
    # .m3u8, run concurrently and cached, answers that without starting one.
    live_health_enabled: bool = True
    live_health_timeout_seconds: float = Field(default=2.0, gt=0)
    # The dashboard polls every 30s; the cache means one probe per camera per
    # window however many browser tabs are open.
    live_health_cache_seconds: int = Field(default=20, ge=0)
    live_lost_track_seconds: float = Field(default=10.0, gt=0)
    # Long chunks amortize VIAME startup. The ceiling only bounds how much footage a
    # single failed chunk can cost, and how far the annotated view trails the camera.
    live_segment_seconds: float = Field(default=2.0, ge=0.5, le=300)
    live_activity_window_seconds: float = Field(default=60.0, ge=10, le=3600)
    live_fps: float = Field(default=4.0, ge=1, le=30)
    # Preserve input detail for the 1024px detector without enlarging smaller feeds.
    live_capture_width: int = Field(default=1920, ge=320, le=3840)
    live_capture_height: int = Field(default=1080, ge=240, le=2160)
    # --- Annotated live view: a display convenience, never a detection input ---
    # Detection has already run at full capture resolution by the time this frame is
    # published, so its size and rate only decide what the operator sees. On a
    # bind-mounted output volume one 1080p JPEG costs ~140ms to publish, which at
    # 4 FPS is most of the CPU budget for a segment; the dashboard polls it every
    # two seconds, so writing four a second was wasted work. Raise the rate only if
    # the output volume is fast, and the width only if operators view it full-screen.
    live_snapshot_fps: float = Field(default=2.0, gt=0, le=30)
    live_snapshot_max_width: int = Field(default=1280, ge=320, le=3840)
    live_retry_seconds: float = Field(default=3.0, gt=0)
    live_max_retry_seconds: float = Field(default=30.0, gt=0)
    live_max_retries: int = Field(default=10, ge=0)
    live_read_timeout_seconds: float = Field(default=20.0, gt=0)
    live_detector_timeout_seconds: int = Field(default=60, ge=1)
    # A session stops itself after this long, reconnecting time included, so a
    # forgotten camera cannot hold the GPU indefinitely. 0 removes the limit.
    live_max_session_seconds: float = Field(default=600.0, ge=0)
    live_worker_stale_seconds: float = Field(default=120.0, ge=10)
    live_max_pending_segments: int = Field(default=3, ge=1, le=30)
    # Keep every analyzed chunk so a finished session becomes a reviewable video.
    # The recording holds exactly the frames that were analyzed, in order, so a
    # detection's frame number indexes the recording directly.
    live_recording_enabled: bool = True
    # 0 disables the cap. Recording stops (the session does not) once a session's
    # retained chunks pass this; at 5 fps/720p a session costs roughly 60 MB/hour.
    live_recording_max_bytes: int = Field(default=8 * 1024 * 1024 * 1024, ge=0)
    # Per-frame crop spooling is write-heavy and short-lived. Keeping it off a slow
    # bound volume (a Windows bind mount costs ~30ms per small file) is what lets
    # inference keep up with the camera. Only finished crops and clips reach OUTPUT_ROOT.
    live_scratch_root: Path = Path(tempfile.gettempdir()) / "fish-live-scratch"

    min_fish_confidence: float = 0.60
    fishial_enabled: bool = False
    fishial_api_base_url: str = "https://api-recognition.fishial.ai/v2"
    fishial_client_id: str | None = Field(default=None, repr=False)
    fishial_client_secret: SecretStr | None = None
    fishial_request_timeout_seconds: float = Field(default=30.0, gt=0)
    fishial_default_frames_per_fish: int = Field(default=5, ge=1, le=20)
    fishial_max_fish_per_session: int = Field(default=20, ge=1, le=200)
    # Safety FLOORS, not selection criteria. Selection is the per-track ranking in
    # LiveTracker._stage_species_crop. Measured over the two reference sessions
    # (5,239 detections, 1280x720): confidence 0.50 is the detector's own floor and
    # rejects 0%; short side 40 px sits at Coral City's 10th percentile (rejects
    # 9.7% there, 0.5% on SmartBay 3). The previous 0.70/96 pair sat ABOVE the 90th
    # percentile of both measurements and rejected 96.8%/85.9% of frames on its own.
    # Any future change to either number must cite a measured percentile.
    fishial_min_frame_confidence: float = Field(default=0.50, ge=0, le=1)
    fishial_min_crop_pixels: int = Field(default=40, ge=16)
    fishial_edge_margin_pixels: int = Field(default=4, ge=0)
    fishial_crop_margin: float = Field(default=1.15, ge=1.0)
    fishial_blur_min_variance: float = Field(default=0.0, ge=0)
    fishial_min_frame_separation_seconds: float = Field(default=0.6, ge=0)
    fishial_min_frames_to_vote: int = Field(default=3, ge=1)
    fishial_min_votes: int = Field(default=3, ge=1)
    fishial_vote_ratio: float = Field(default=0.6, ge=0, le=1)
    fishial_min_species_score: float = Field(default=0.5, ge=0, le=1)
    fishial_min_frame_margin: float = Field(default=0.0, ge=0)
    fishial_max_api_retries: int = Field(default=2, ge=0)
    # --- Operator-requested identification of one chosen fish ---
    # The ceiling on "send this fish N frames". Each frame is one API call, and the
    # operator authorises the spend per request, so this only bounds a slip of the
    # finger. Frames beyond the fish's independent observation windows are never
    # sent, so a short sighting costs less than the ceiling regardless.
    fishial_request_max_frames: int = Field(default=12, ge=1, le=50)
    fishial_request_default_frames: int = Field(default=5, ge=1, le=50)
    # How long a claimed request may hold a fish before another may take it over.
    # Only reached when the process running the request died mid-flight.
    fishial_request_stale_seconds: float = Field(default=900.0, gt=0)
    # A requested identification is deliberately MORE permissive than the automatic
    # pass, because the two answer different questions. The automatic pass spends an
    # unattended budget and must protect it from junk; a request is one operator
    # pointing at one fish and authorising that spend, and refusing to ask about a
    # small or briefly-seen fish just leaves them with no answer at all. Every value
    # below overrides its unprefixed counterpart for requested identifications only.
    #
    # Floors: the detector's own MIN_FISH_CONFIDENCE already gated these boxes, so a
    # second confidence floor only re-rejects fish the operator can plainly see.
    fishial_request_min_frame_confidence: float = Field(default=0.0, ge=0, le=1)
    fishial_request_min_crop_pixels: int = Field(default=24, ge=8)
    # A fish against the frame edge is partly cut off, which the classifier may well
    # still name. Worth asking when asking was the whole point.
    fishial_request_edge_margin_pixels: int = Field(default=0, ge=0)
    # Consensus: with 3-5 frames bought, the automatic rule (3 agreeing votes out of
    # 3 submitted) means near-unanimity or nothing, and "nothing" is what an operator
    # cannot act on. Two agreeing frames out of the frames sent is still evidence.
    fishial_request_min_votes: int = Field(default=2, ge=1)
    fishial_request_min_frames_to_vote: int = Field(default=1, ge=1)
    fishial_request_vote_ratio: float = Field(default=0.5, ge=0, le=1)
    fishial_request_min_species_score: float = Field(default=0.35, ge=0, le=1)
    # The operator asked for these frames; spend them rather than giving up after a
    # run of declines. 0 disables the declining-classifier stop for requests only.
    fishial_request_max_empty_responses: int = Field(default=0, ge=0)
    # Regional plausibility FLAGS a requested result instead of discarding it: the
    # operator sees the name and the warning and decides. Dropping it silently leaves
    # them with an unexplained blank, which is the worse of the two failures.
    fishial_request_region_filter_enabled: bool = False
    # --- Unpaid candidate pool (staging is local and free; only calls cost) ---
    # 0 = auto: max(3 * fish_target, fish_target + 8), fixed at session start.
    fishial_candidate_pool_size: int = Field(default=0, ge=0)
    # 0 = auto: frames_per_fish + 2, so the selector has spare frames to rank.
    fishial_max_staged_frames_per_candidate: int = Field(default=0, ge=0)
    fishial_max_staged_bytes: int = Field(default=512 * 1024 * 1024, ge=0)
    # --- Selection ---
    fishial_quality_floor: float = Field(default=0.0, ge=0)
    fishial_quality_weights: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_QUALITY_WEIGHTS),
        description="Relative weights blended by species_quality.track_quality.",
    )
    fishial_late_reserve_fish: int = Field(default=2, ge=0)
    fishial_reserve_after_seconds: float = Field(default=180.0, ge=0)
    # --- Early stopping (0 = disabled) ---
    fishial_max_empty_responses: int = Field(default=2, ge=0)
    # --- Multi-object resolution ---
    fishial_object_match_min_iou: float = Field(default=0.5, ge=0, le=1)
    fishial_object_match_min_margin: float = Field(default=0.2, ge=0, le=1)
    # --- Regional plausibility ---
    fishial_region_filter_enabled: bool = True
    # --- Underwater preprocessing, only after a staged crop is selected ---
    fishial_preprocess: str = "none"
    fishial_funie_model_path: str | None = Field(default=None, repr=False)
    fishial_funie_model_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    fishial_funie_device: Literal["auto", "cpu", "cuda"] = "auto"
    fishial_funie_jpeg_quality: int = Field(default=95, ge=1, le=100)
    fishial_clahe_clip: float = Field(default=2.0, gt=0)
    fishial_upscale_short_side: int = Field(default=0, ge=0)
    # Retains fish imagery on the output volume for offline replay. Off by default.
    fishial_keep_staged_crops: bool = False
    model_name: str = "viame-default-fish"
    model_version: str | None = None
    viame_version: str | None = None

    worker_poll_seconds: float = 3.0
    worker_heartbeat_seconds: float = Field(default=5.0, gt=0)
    worker_stale_after_seconds: float = Field(default=30.0, gt=0)
    job_stale_after_seconds: float = Field(default=120.0, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
    )

    @model_validator(mode="after")
    def _check_live_sources(self) -> "Settings":
        if self.fishial_enabled and (
            not self.fishial_client_id or not self.fishial_client_id.strip()
            or not self.fishial_client_secret
            or not self.fishial_client_secret.get_secret_value().strip()
        ):
            raise ValueError("Fishial requires a client ID and secret")
        if self.fishial_min_votes > self.fishial_default_frames_per_fish:
            raise ValueError("fishial_min_votes must not exceed default frames per fish")
        if self.fishial_min_frames_to_vote > self.fishial_default_frames_per_fish:
            raise ValueError("fishial_min_frames_to_vote must not exceed default frames per fish")
        if self.fishial_late_reserve_fish >= self.fishial_max_fish_per_session:
            raise ValueError("fishial_late_reserve_fish must be below the per-session fish ceiling")
        if self.fishial_request_default_frames > self.fishial_request_max_frames:
            raise ValueError("fishial_request_default_frames must not exceed "
                             "fishial_request_max_frames")
        if self.fishial_request_min_votes > self.fishial_request_max_frames:
            raise ValueError("fishial_request_min_votes must not exceed "
                             "fishial_request_max_frames")
        if (self.fishial_max_staged_frames_per_candidate
                and self.fishial_max_staged_frames_per_candidate < self.fishial_min_frames_to_vote):
            raise ValueError("fishial_max_staged_frames_per_candidate must not be below "
                             "fishial_min_frames_to_vote")
        if self.fishial_preprocess not in PREPROCESS_MODES:
            raise ValueError(f"fishial_preprocess must be one of {', '.join(PREPROCESS_MODES)}")
        if self.fishial_preprocess == "funie_gan" and (
            not self.fishial_funie_model_path or not self.fishial_funie_model_path.strip()
            or not self.fishial_funie_model_sha256
        ):
            raise ValueError("funie_gan requires a model path and SHA-256")
        weights = self.fishial_quality_weights
        if set(weights) != set(DEFAULT_QUALITY_WEIGHTS):
            raise ValueError(f"fishial_quality_weights must define exactly "
                             f"{', '.join(sorted(DEFAULT_QUALITY_WEIGHTS))}")
        if any(value < 0 for value in weights.values()) or not any(weights.values()):
            raise ValueError("fishial_quality_weights must be non-negative and not all zero")
        if urlparse(self.fishial_api_base_url).scheme != "https":
            raise ValueError("Fishial API base URL must use HTTPS")
        if not self.live_source_registry:
            # A deployment that passes an empty array (as Docker Compose does for an
            # unset LIVE_SOURCE_REGISTRY) has not overridden anything.
            self.live_source_registry = [LiveCameraSource(**entry) for entry in DEFAULT_LIVE_SOURCES]
        if self.coral_city_url != DEFAULT_CORAL_CITY_URL:
            self.live_source_registry = [
                source.model_copy(update={"url": self.coral_city_url})
                if source.key == "coral-city" else source
                for source in self.live_source_registry
            ]
        keys: set[str] = set()
        for source in self.live_source_registry:
            # A key travels in a URL path and is stored in a String(64) column.
            if not LIVE_SOURCE_KEY_PATTERN.match(source.key):
                raise ValueError(f"Live source key {source.key!r} must match {LIVE_SOURCE_KEY_PATTERN.pattern}")
            if source.key in keys:
                raise ValueError(f"Duplicate live source key {source.key!r}")
            if not source.label.strip():
                raise ValueError(f"Live source {source.key!r} needs a label")
            if urlparse(source.url).scheme not in {"http", "https"}:
                raise ValueError(f"Live source {source.key!r} needs an HTTP(S) URL")
            # The UI turns info_url into a link an operator clicks, so it gets the
            # same scheme check the stream URL does.
            if source.info_url is not None and urlparse(source.info_url).scheme not in {"http", "https"}:
                raise ValueError(f"Live source {source.key!r} needs an HTTP(S) info URL")
            keys.add(source.key)
        if self.live_default_source_key not in keys:
            raise ValueError(
                f"LIVE_DEFAULT_SOURCE_KEY {self.live_default_source_key!r} is not in the camera registry"
            )
        return self

    def live_sources(self) -> dict[str, LiveCameraSource]:
        """Configured cameras in dropdown order."""

        return {source.key: source for source in self.live_source_registry}

    def live_source(self, key: str | None) -> LiveCameraSource | None:
        """Look up one camera; unknown or malformed keys resolve to None."""

        return self.live_sources().get(key) if key else None

    @model_validator(mode="after")
    def _check_aws(self) -> "Settings":
        if self.storage_backend == "s3":
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", self.s3_bucket):
                # Dots are refused because they break HTTPS on the bucket's own hostname.
                raise ValueError("S3_BUCKET must be a bucket name without dots")
            if self.max_upload_bytes > 5 * 1024**3:
                raise ValueError("MAX_UPLOAD_BYTES cannot exceed 5 GiB with S3 uploads")
        if self.annotation_function and self.storage_backend != "s3":
            raise ValueError("ANNOTATION_FUNCTION needs STORAGE_BACKEND=s3")
        if self.job_queue_backend == "sqs":
            if not self.sqs_queue_url:
                raise ValueError("JOB_QUEUE_BACKEND=sqs needs SQS_QUEUE_URL")
            if self.storage_backend != "s3":
                raise ValueError("JOB_QUEUE_BACKEND=sqs needs STORAGE_BACKEND=s3: "
                                 "Lambda cannot read this server's disk")
        if self.storage_backend == "s3" and not re.fullmatch(r"[a-z]{2}(-[a-z]+)+-\d", self.aws_region):
            raise ValueError("AWS_REGION must be a region such as eu-west-1")
        return self

    @property
    def s3_endpoint(self) -> str:
        return self.aws_endpoint_url or f"https://s3.{self.aws_region}.amazonaws.com"

    @property
    def s3_origin(self) -> str | None:
        """The one web address browsers load files from and upload to, if S3 is in use."""

        if self.storage_backend != "s3":
            return None
        return self.aws_endpoint_url or f"https://{self.s3_bucket}.s3.{self.aws_region}.amazonaws.com"

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def cookie_secure(self) -> bool:
        if self.session_cookie_secure is None:
            return self.is_production
        return self.session_cookie_secure

    @property
    def allowed_host_set(self) -> set[str]:
        return {host.strip().lower() for host in self.allowed_hosts.split(",") if host.strip()}

    @property
    def allowed_video_extension_set(self) -> set[str]:
        return {
            extension.strip().lower()
            for extension in self.allowed_video_extensions.split(",")
            if extension.strip()
        }

    @property
    def worker_mode(self) -> Literal["mock", "gpu"]:
        """Mode this process can actually execute."""

        return "mock" if self.viame_mock else "gpu"

    @property
    def effective_deployment_mode(self) -> Literal["mock", "gpu"]:
        if self.deployment_mode == "auto":
            return self.worker_mode
        return self.deployment_mode


@lru_cache
def get_settings() -> Settings:
    return Settings()

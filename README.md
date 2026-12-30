# Fish Monitor

An operator-friendly underwater fish detection and tracking application built with FastAPI,
PostgreSQL, and VIAME. The FastAPI service serves the operator dashboard as a pre-built static
bundle, so there is no Node.js server at runtime. Building that bundle is a one-off frontend build
step (`npm run build` in `frontend/`), which `docker compose` runs for you.

The system treats VIAME as an isolated worker. The API stores uploaded or registered videos,
queues database-backed processing jobs, and a separate worker runs VIAME or mock mode, parses VIAME
CSV output, stores tracks and detections in PostgreSQL, and exposes JSON results through FastAPI.

For the local, human-reviewed VIAME-to-custom-model workflow, see [Custom fish model](docs/custom-fish-model.md).
For the optional local CVAT upload and review integration, see [CVAT development review](docs/cvat-development.md).
To resume the SmartBay archive screening job on an EC2 A10G without using the laptop GPU,
see [EC2 SmartBay archive scan](docs/ec2-smartbay-archive-scan.md).

```text
underwater video
-> VIAME fish detector/tracker
-> VIAME CSV output
-> Python parser
-> PostgreSQL
-> REST API
-> JSON results
```

## What Is Implemented

- Operator dashboard at `http://localhost:8000`: an Overview, a filterable video Library with
  a detail pane, a cross-video Review queue, and Live monitoring.
- `POST /videos` upload for MP4/MOV/AVI/MKV using UUID storage paths and SHA-256 recording.
- `POST /videos/{video_id}/process` queueing without blocking the HTTP request.
- Database-backed worker with `queued -> processing -> completed/failed` states and heartbeats.
- VIAME subprocess boundary using `bash -lc` only for sourcing the VIAME environment.
- `VIAME_MOCK=true` mode that uses a realistic CSV fixture and needs no GPU or VIAME install.
- VIAME CSV parsing, track grouping, confidence filtering, timestamp calculation, and malformed-row tolerance.
- PostgreSQL-oriented SQLAlchemy models for videos, jobs, fish tracks, and detections.
- FastAPI endpoints for videos, jobs, tracks, and summaries.
- Synchronous annotated MP4 generation from stored database detections.
- Short cropped clips that follow one fish each, generated per video or per track and cached on disk.
- Docker Compose for API, worker, and PostgreSQL.
- Concurrency-safe queueing enforced by PostgreSQL: at most one queued/processing job per video.
- Alembic migrations applied automatically when the API container starts.
- Persistent per-track review decisions with original VIAME confidence and observations preserved.
- CSV exports for summaries, accepted/all tracks, observations, and selected/all-video batches.
- Batch queueing and annotation actions with per-video results and aggregate progress.
- Library counts, observation timelines, confidence histograms, and track-duration histograms.
- Finished live sessions recorded and published to the library as annotatable videos.
- Reference photos of each named species, shown beside the name so an identification
  can be checked by eye.

## Quick Start

Choose **one** of these commands from the project directory.

### Mock mode (no NVIDIA GPU or VIAME required)

```bash
docker compose up -d --build
```

Mock mode exercises the complete upload, queue, database, results, and annotation workflow. It
uses the checked-in sample VIAME CSV instead of running a detector. The uploaded file must still be
a valid playable video if you want to generate an annotated MP4.

### Real VIAME mode (NVIDIA GPU required)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Always include both Compose files for real processing. Plain `docker compose up` starts the mock
worker and must not be used to validate real VIAME.

When the containers are healthy, open [http://localhost:8000](http://localhost:8000). The banner at
the top identifies the active mode, shows PostgreSQL and worker availability, and repeats the
correct startup command.

## Accounts

Everything except the home page and the sign-in page needs an account, and each account sees
only its own uploads, live sessions, tracks and exports. There is no public sign-up. Accounts are
managed from the server, and passwords are prompted for:

```bash
docker compose exec api python -m app.manage create-user ann
docker compose exec api python -m app.manage set-password ann
docker compose exec api python -m app.manage list-users
```

New accounts are ordinary users. The CVAT review tools are only shown to, and only work for,
`developer` and `admin` accounts:

```bash
docker compose exec api python -m app.manage set-role ann developer
```

`rename-user`, `disable-user` and `enable-user` work the same way. Signed-in users change their own
password from the menu at the top right.

**Upgrading a deployment that already has videos:** migration `0013_accounts` gives them all to one
account called `owner` (set `EXISTING_DATA_OWNER` before upgrading to choose another name). It has
no password, so nobody can sign in to it until you run `set-password owner`.

To put the app on the internet, follow [Deployment](docs/deployment.md).

## Dashboard Workflow

1. Select **Choose a video**, pick an MP4, MOV, AVI, or MKV file, and select **Upload video**.
2. Select the video in the library and choose **Start processing**.
3. Leave the dashboard open. Queued and processing videos refresh automatically. If the worker is
   unavailable, the top banner explains which stack command to run.
4. When processing completes, review the accepted fish-track count, accepted detections, first and
   last fish times, pipeline, threshold, and track table. Enable **Show low-confidence tracks** to
   include stored tracks below the acceptance threshold.
5. Select **Generate annotated video**. The result appears in the page player; use **Download MP4**
   to save a copy.
6. Select **Generate fish clips** to cut one short cropped video per accepted fish track. Clips
   appear as a gallery under the annotated video, each following a single fish with its box and
   label drawn, and each downloadable on its own. Inspecting a track also offers **Show cropped
   clip of this fish**, which works for low-confidence tracks too.
6. If processing fails, the saved error appears beside the video. Select **Retry processing** to
   create a fresh job. Repeated clicks cannot create duplicate active jobs.

To stop either stack without deleting uploaded videos or the PostgreSQL volume:

```bash
docker compose down
```

If the GPU override is currently active, this equivalent command is also safe:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
```

## Terminology

`fish_tracks` means accepted VIAME track IDs, also described as fish passages. It is not a guaranteed
count of unique biological fish. A fish can leave the camera view and later receive a new VIAME track
ID, and two fish can be confused by the tracker.

For unreviewed or reviewed tracks, the counting rule is:

```text
fish passage count = number of VIAME tracks where max_confidence >= MIN_FISH_CONFIDENCE
```

Cross-track biological re-identification is a non-goal for v1.

## Reviewing tracks

Select a completed video and open **Review fish tracks**. Enable **Show low-confidence tracks
and other excluded tracks** to include every stored track. The VIAME column shows the original
threshold result separately from the effective accepted/excluded result. Click a track number to
inspect the original source video, exact stored frame numbers, confidence, and bounding boxes.
Click an observation frame to seek to that frame in the source player.

The review dropdown saves immediately:

| Review state | Included in accepted counts and annotations? |
| --- | --- |
| Unreviewed | Yes when original maximum confidence passes the run's threshold |
| Reviewed | Same threshold rule; records that the track was inspected |
| Accepted | Yes, including originally low-confidence tracks |
| Rejected | No; all observations and original scores remain stored |
| Needs-review | No, pending a decision |

`PATCH /tracks/{track_id}/review` accepts JSON such as `{"review_state":"rejected"}`.
Review state and UTC review time are persisted separately from detector evidence. Returning to
unreviewed clears the review timestamp. This is a current decision, not a multi-user audit log.
Review is allowed only for completed videos. Changes invalidate the existing annotated-video
reference; regenerate annotations to use the new decision. Boxes still come **only** from
FishTrack/FishDetection rows on their exact stored frames: no interpolation, prediction, or holding.
The parser's VIAME frame alignment and the GPU override's `VIAME_FRAME_NUMBER_OFFSET=-1` are unchanged.

**Process again** replaces the previous track results on successful completion, as before. The
new run receives new track IDs and starts unreviewed. Export results before reprocessing if you
need to retain a reviewed dataset. Failed retries leave the previous observations intact.

## Exporting CSVs

The completed-video summary has four CSV download links:

| Endpoint | Contents |
| --- | --- |
| `GET /videos/{id}/exports/summary.csv` | One row with accepted fish/observation totals and all-track count |
| `GET /videos/{id}/exports/accepted-tracks.csv` | Tracks accepted after applying review decisions |
| `GET /videos/{id}/exports/all-tracks.csv` | Every track, including low-confidence, rejected, and needs-review |
| `GET /videos/{id}/exports/detections.csv` | All original observations, including excluded tracks |
| `GET /exports/batch.csv` | All-video summaries; also includes uploaded/failed videos |

For selected videos, repeat `video_ids` and choose `kind`:
`/exports/batch.csv?kind=all-tracks&video_ids=UUID1&video_ids=UUID2`.
Valid kinds are `summary`, `accepted-tracks`, `all-tracks`, and `detections`.
Omitting `video_ids` exports all videos. Unknown IDs fail with 404; a selection supports up to
100 videos. Empty track/observation results still include a CSV header.

Exports include video ID, safe original filename, SHA-256, video FPS, source job ID, pipeline name,
model/version and VIAME version when known, confidence threshold, frame offset, downsample FPS,
processing mode, command digest, processing timestamps, and export time. Track/observation rows
also contain machine acceptance, effective acceptance, review state/time, and original data.
Pipeline/model path prefixes, storage paths, shell commands, and raw logs are not exported.
Potential spreadsheet formula strings are prefixed with an apostrophe. CSVs use UTF-8 with a BOM.

The source job is the job that **produced the results**, not a newer queued or failed retry.
Migration `0004_track_review` links legacy results to the latest successful job and defaults all
reviews to unreviewed. Missing historical configuration is left blank rather than invented.
Summaries without completed runs have blank job fields. Review and processing can change results,
so retain an exported CSV when you need a fixed report.

## Batch workflow

Use the checkboxes beside library videos (or **Select all videos**) independently of the video
currently open for inspection. **Process selected** queues each video using the same retry and
configuration-snapshot logic as individual processing. The database partial unique index remains
the final guard against concurrent requests creating more than one active job per video.

**Generate annotations for selected completed videos** renders eligible videos in sequence and
reports skips/failures separately. The dashboard shows the active filename, completed action count,
and a retained per-video result list. The progress bar then shows completed/failed videos out of
the selection, with queued/processing/uploaded counts alongside it. It reports video-level progress,
not a guessed percentage of frames processed. Select a CSV type and **Export selected** for combined
results; **Export all summaries** is available in the library analytics section.

API clients can send `{"video_ids":["UUID1","UUID2"]}` to `POST /batch/process` or
`POST /batch/annotate` (1–100 IDs; duplicates are deduplicated). Responses contain `results`,
`total`, `succeeded`, and `failed`; each result has `video_id`, `ok`, `status`, and a job ID,
annotation URL, or safe error. A failure does not undo successes. Annotation remains synchronous;
the UI submits one video per request so it can display progress. Keep the page open until annotation
actions finish. Processing jobs themselves remain durable in the database after closing the page.

## Deleting videos

**Delete** is in a video's `⋮` menu, in the header of an open video, and in the bar that appears
when videos are selected. It asks first, then permanently removes the footage, detections, review
decisions, annotated copy, clips, thumbnails and job files. There is no undo. A video that is being
processed cannot be deleted until processing finishes. A copy already sent to CVAT stays in CVAT.

The API calls are `DELETE /videos/{video_id}` and `POST /batch/delete`.

## Analytics

**Fish activity** compares accepted track and accepted observation counts across the library.
Select a completed video for its accepted observations over time, confidence distribution across
all observations, and duration distribution across all tracks. Review changes update the accepted
totals and timeline; distributions keep rejected/low-confidence evidence for comparison.

`GET /analytics/videos` supplies library counts. `GET /analytics/videos/{id}?bins=20` returns a
bounded timeline (1–100 bins), ten confidence bins, and ten duration bins. Durations mean last minus
first observation time; a one-observation track has zero duration. Bins include their lower bound
and exclude their upper bound, except the final bin includes both. Missing timestamps/durations are
reported separately rather than inferred. Time windows with zero counts contain no accepted
observations; they do not imply that the detector examined every frame. Charts are hand-rolled SVG
in the dashboard bundle, with text summaries beside them and responsive layouts; no charting
library, no Node server at runtime, and no CDN.

## Local Development

Create a Python environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Build the dashboard once, so FastAPI has something to serve:

```bash
cd frontend
npm install
npm run build
```

`npm run build` writes `frontend/dist`, which FastAPI mounts at `/static/app` and serves for every
client route. Without it the API still works and `/docs` is unaffected, but the dashboard shows a
short page saying the build step was skipped. Set `FRONTEND_DIST` to serve the bundle from
elsewhere.

While changing the dashboard, run the Vite dev server instead of rebuilding:

```bash
cd frontend
npm run dev
```

It serves `http://localhost:5173` with hot reloading and proxies `/videos`, `/jobs`, `/tracks`,
`/system`, `/batch`, `/exports`, `/analytics` and `/live` to `http://localhost:8000`, so run
`uvicorn` alongside it. Frontend tests are `npm test` (Vitest); the backend suite is unaffected.

Copy and edit configuration:

```bash
cp .env.example .env
```

For local PostgreSQL without Docker, set:

```text
DATABASE_URL=postgresql+psycopg://fish:fish@localhost:5432/fish_monitor
```

Run migrations:

```bash
alembic upgrade head
```

Start the API after applying migrations:

```bash
alembic upgrade head
uvicorn app.main:app --reload
```

Run the worker in another terminal:

```bash
VIAME_MOCK=true python -m app.workers.processing_worker
```

Run tests on Windows with the project environment used for this repository:

```bash
.venv\Scripts\python.exe -m pytest --basetemp=C:/tmp/pt
```

A bare `pytest` can fail on this platform when the default temporary directory path is long; pass a
short `--basetemp` as above.

The tests use SQLite and mock VIAME output, so they do not require PostgreSQL, VIAME, or an NVIDIA GPU.

For local video metadata and browser playback, put `ffprobe` and an `ffmpeg` build with libx264 on
PATH. Both are already installed in the API Docker image. Without them, local metadata may be
unknown and the OpenCV annotation fallback may not play in a browser.

For a separate GPU-free end-to-end validation database and two generated sample videos:

```powershell
.venv\Scripts\python.exe scripts/validate_product_mock.py
# Optionally serve the isolated validation dashboard (ensure port 8000 is free):
.venv\Scripts\python.exe scripts/validate_product_mock.py --serve
```

Each run uses a new directory below ignored `data/product-validation/`, migrates SQLite, queues
and processes two videos, generates both annotations, and checks exports/analytics. Stop its local
server with Ctrl+C. This helper does not access the main PostgreSQL database or validate real VIAME.

## Deployment

- [One server](docs/deployment.md): files, database and GPU on one machine, behind HTTPS.
- [AWS](docs/deployment-aws.md): the website on a small EC2 server, files in a private S3 bucket,
  PostgreSQL on RDS, and detection on a GPU Lambda function fed by an SQS queue.

Both limit uploaded videos to 10 minutes. These settings choose between local and AWS services; the
defaults keep everything on this machine:

| Setting | Default | Meaning |
| --- | --- | --- |
| `MAX_UPLOAD_DURATION_SECONDS` | `600` | Longest upload. `0` removes the limit. Saved live recordings are exempt. |
| `STORAGE_BACKEND` | `local` | `s3` stores new files in `S3_BUCKET`. Files already on disk keep working. |
| `JOB_QUEUE_BACKEND` | `local` | `sqs` sends jobs to `SQS_QUEUE_URL` for Lambda instead of the local worker. Needs `s3`. |
| `AWS_REGION`, `S3_BUCKET`, `SQS_QUEUE_URL` | empty | Required by the two settings above. |
| `S3_LINK_SECONDS` | `900` | How long a link to a video or image works. |
| `S3_UPLOAD_LINK_SECONDS` | `3600` | How long a browser has to start sending an upload. |

## Docker Services

Both startup commands run:

- `api` on `http://localhost:8000`
- `worker` in mock mode with the base file, or real GPU mode with the GPU override
- `postgres`

The API container runs `alembic upgrade head` before Uvicorn starts. The worker waits for both
PostgreSQL and the API health check, so it cannot claim a job against an outdated schema.

The API container does not require VIAME or GPU access. It does include FFmpeg plus
`opencv-python-headless` runtime support so it can probe uploaded videos and render annotated MP4
outputs.

The override builds `Dockerfile.worker.viame` from Kitware's `kitware/viame:gpu-algorithms-default`
image, sets `VIAME_MOCK=false`, and requests NVIDIA GPU access for the worker. The host must have
Docker GPU support configured. Plain `docker compose up` deliberately starts the mock worker and
must not be used to validate real VIAME.

The GPU override uses `app/viame_pipelines/tracker_fish_no_motion.pipe`, which combines VIAME's
standalone DEIMv2 fish detector with ByteTrack. The checked-in tracker thresholds are calibrated to
the standalone detector's score distribution instead of VIAME's much higher stock ByteTrack gates.
The override also raises sampling from VIAME's stock 5 FPS to 10 FPS. On the included real sample,
that changed the result from 3 tracks/19 observations to 9 tracks/182 observations, with 7 tracks
passing the existing `MIN_FISH_CONFIDENCE=0.60` rule. The official motion-fusion tracker was also
tested; it produced 7 accepted tracks/124 observations at 10 FPS. These are historical output counts,
not ground truth or evidence of higher accuracy. The lighter required pipeline remains the default.

The API container stays separate from VIAME and does not need GPU access.

### Reproducible zero-label benchmark

The [2026-09-11 measured results](docs/viame-zero-label-results.md) retain the production baseline:
ten passes used 562.448 seconds of inference wall time, with no paid calls. Neither candidate met
every promotion criterion; the evaluator and full Python suite passed 293 tests.

From the repository root, using an **already running** local GPU Compose worker:

```powershell
.venv\Scripts\python.exe scripts/viame_zero_label_benchmark.py --docker
```

To recompute reports from existing outputs without any inference, append `--report-only`.

The same command resumes without repeating completed, failed or interrupted inference passes.
It does not build or pull images, download models, record cameras, call Fishial, load application
settings, open a database, or change production pipelines/configuration. It freezes a content-addressed script,
baseline pipeline and a numeric configuration allowlist under
`data/outputs/viame-zero-label-benchmark/code/`. Existing snapshots are never overwritten; updated
evaluators receive a separate hash-named snapshot and reuse completed CSVs. Keep the frozen code
to reproduce a completed experiment. Output is local administrator material,
not exposed by any new public API.

The benchmark inventories installed fish pipelines/model hashes and ONNX input dimensions, deduplicates
existing uploaded videos by SHA-256, and fixes three clips before inference. With fewer than three
30-second sources, it uses early/middle/late non-overlapping thirds of the longest recording. Such
clips may be shorter than 30 seconds; this limitation is recorded rather than padded with repeated
footage. The middle clip also gets a saved 2 FPS, at-most-1280×720 live replay. The manifest includes
source and clip hashes, source metadata, decoded frame timestamps, brightness, contrast and a simple
motion summary. Existing job CSVs are rescored offline first; their unknown historical timing and
settings exclude them from candidate ranking.

The bounded plan runs the batch baseline on all three clips, repeats the middle baseline, compares
the locally installed stock motion-fusion graph using current application confidence/buffer overrides,
and compares the saved live clip with 30 versus 6 retained frames. The optional tenth pass repeats
the retention candidate only if it changes the track partition. The journal caps all attempted
VIAME launches at **10** and aggregate inference wall time at **5,400 seconds** (a conservative upper
bound on GPU inference time). An unknown interrupted run is charged its full timeout, consumes a pass,
and is never silently rerun. A process watchdog bounds inference even if the supervisor dies. A lock
prevents concurrent benchmark writers. Do not delete the journal to bypass the budget.

`report.json` contains per-clip and aggregate metrics, command/configuration provenance, runtimes,
CSV diagnostics, determinism and all comparison components. `report.md` is the readable Pareto table.
`disagreements-*.json` retains matched/unique boxes and timestamps for inspection. The parser maps
one-based track-writer source-frame IDs to actual decoded PTS. The detection writer instead emits
zero-based sampled ordinals and HH:MM:SS timestamps; those timestamps are matched to source PTS.
It never divides source IDs by sampled FPS.
It rejects non-finite, invalid-area and missing-timestamp observations, reports malformed rows,
deduplicates repeated writer histories, and flags conflicting histories. Empty denominators are
`null`, not fabricated zero scores.

Interpret the metrics as **unlabeled proxies**, never precision, recall, mAP, F1, or a false-positive
rate. More tracks alone earns no credit. Acceptance is rescored at .45/.50/.55/.60/.65 using each
track's maximum confidence, matching application semantics. Coverage is the fraction of detector
boxes matched at IoU ≥.95 to observations in tracks of at least 3 or 5 observations. Paired detector
agreement uses one-to-one greedy IoU ≥.5 matching on nearest timestamps within .02 seconds; boxes
at unaligned times remain in disagreement metadata. Cross-rate unmatched sampling times should not
be interpreted as detector errors. Motion fusion shares the DEIM detector, so its agreement is
partly correlated, not independent truth.

Velocity divides horizontal/vertical center changes by image width/height and elapsed seconds.
Acceleration uses consecutive velocity differences over the midpoint interval. Absolute log-area
change is measured per second. Their distributions summarize **per-track medians** so long tracks
do not dominate; gap distributions also retain pooled observation intervals. Duplicate overlap means
IoU ≥.8 across at least three consecutive sampled frames. Fragmentation means an end/start pair
within one second, with constant-velocity-predicted IoU ≥.3 and area ratio within a factor of two;
it requires at least two ending-track observations. These are possible duplicates/fragments, not
validated identities. Edge-only uses a 1% image margin; tiny means a side below four pixels or area
below .001% of the frame. Smoother trajectories can hide bad joins, so no scalar score is used.

The installed ByteTrack implementation increments an internal counter once per processed frame and
removes lost tracks when the counter difference is **greater than** `track_buffer` (association runs
before removal). Thirty means nominally 3 seconds at 10 FPS and 15 seconds at 2 FPS, with a boundary
step; six means nominally 3 seconds at 2 FPS. Its three association gates bound **1 − IoU**, so lower
values are stricter. The harness records these facts but does not add production tuning knobs without
the required evidence. Live also has a separate cross-segment association path, which this replay
does not validate. Fixed startup time is not reliably separated by the installed logs: first CSV
write is only an upper bound including buffering; total wall time is the conservative reported cost.
Peak device memory may include other GPU processes.

Settings and Compose use batch 10 FPS and acceptance .60 by default, and live defaults to 5 FPS.
The locally observed `.env` overrides live to 2 FPS and keeps acceptance at .60. GPU Compose explicitly
selects the checked-in DEIM/ByteTrack pipeline and frame offset −1; bare `Settings` still names the
installed fusion pipeline and defaults to offset 0. Treat these profiles separately. The benchmark
reads only explicitly allowed numeric values and never persists `.env` credentials.

Promotion requires repeatability, two independent temporal proxy improvements on **every** clip,
no unexplained >5% temporal regression, maintained fusion agreement, threshold stability, batch
runtime ≤1.25× baseline (live ≤80% of source duration after startup amortization with no additional
dropped segments), and tested/provenanced configuration changes. Unknown evidence is not a pass.
The harness always leaves production untouched and publishes evidence for review. Training on
self-generated boxes is not justified by these metrics. Optional future validation can start with
about 30 stratified held-out frames with exhaustive fish boxes, including empty frames, and a few
fully tracked short sequences for identity errors; this is not required to run the benchmark.

Focused tests (the explicit temporary directory avoids restricted Windows temp directories):

```powershell
.venv\Scripts\python.exe -m pytest tests/test_viame_zero_label_benchmark.py --basetemp="$env:TEMP/viame-benchmark-tests" -p no:cacheprovider
```

## VIAME Setup

Default paths:

```text
VIAME_ROOT=/opt/noaa/viame
VIAME_SETUP_SCRIPT=/opt/noaa/viame/setup_viame.sh
VIAME_TRACKER_PIPELINE=/app/app/viame_pipelines/tracker_fish_no_motion.pipe
VIAME_DETECTOR_PIPELINE=/opt/noaa/viame/configs/pipelines/detector_default_fish_no_motion.pipe
```

The real-worker tuning knobs and their GPU Compose defaults are:

| Setting | Default | Effect |
| --- | ---: | --- |
| `VIAME_DOWNSAMPLE_FPS` | `10` | Frames per second sent to the detector; higher values improve temporal coverage at greater GPU cost. |
| `VIAME_DETECTOR_SCORE_THRESHOLD` | `0.10` | Lowest standalone detector score passed to ByteTrack. |
| `VIAME_TRACKER_HIGH_THRESHOLD` | `0.45` | Start of ByteTrack's high-confidence association pass. |
| `VIAME_TRACKER_LOW_THRESHOLD` | `0.10` | Lowest score considered in its recovery pass. |
| `VIAME_TRACKER_NEW_TRACK_THRESHOLD` | `0.50` | Minimum score that may initialize a track. |
| `VIAME_TRACKER_BUFFER_FRAMES` | `30` | Sampled frames for which a temporarily lost track is retained. |
| `MIN_FISH_CONFIDENCE` | `0.60` | Minimum track maximum used by accepted-track APIs and annotation. |
| `CLIP_PADDING_SECONDS` | `0.6` | Lead-in and lead-out around a track's observations in its cropped clip. |
| `CLIP_ZOOM_MARGIN` | `2.2` | Crop window size as a multiple of the track's largest bounding box. |
| `CLIP_MIN_CROP_PIXELS` | `128` | Smallest crop window, so small fish are not cut to a few pixels. |
| `CLIP_OUTPUT_SHORT_SIDE` | `260` | Target short side of a clip; small crops are scaled up to about this size. |

The threshold and FPS values can be placed in the project `.env` file because the Compose files
use environment interpolation for them. Rebuild/recreate the worker after changing a value. The
pipeline path and `VIAME_FRAME_NUMBER_OFFSET=-1` remain explicit in `docker-compose.gpu.yml`.

Every queued job records the mode, pipeline, model identifiers, downsample rate, frame offset,
detector and tracker thresholds, and acceptance threshold. VIAME jobs record the runner command
digest and the sample fixture name when applicable. Checkpoint-backed jobs record the model's
SHA-256. Workers use the persisted settings for each run.

To choose a detector, open a video in the Library and select **Start processing**. The same
model picker is available from the video row menu and for batch processing. **Process again**
uses the chosen detector to replace the previous tracks and review decisions.

The GPU Compose setup makes the local model runtime available to the processing worker.
The picker lists VIAME, SmartBay RF-DETR, SAM 3, Marine Institute and murky-water YOLO,
Fishial, and Megalodon. The API and worker use the shared `data/models` and `data/outputs`
directories. Missing checkpoints appear as unavailable, and the worker verifies their
SHA-256 before loading. See
[`detection_models.py`](app/services/detection_models.py) for the checkpoint locations.
Megalodon finds generic marine objects, so its tracks require review before they count as fish.
Set `DETECTION_MODELS_ENABLED=false` before rebuilding the GPU stack to omit the local
model runtime. The mock Compose setup offers the sample fixture.

VIAME's `vidl_ffmpeg` track writer reports the first source frame as frame 1. The GPU worker keeps
`downsampler:renumber_frames=false` so downsampled frames retain source-video identifiers, then
applies `VIAME_FRAME_NUMBER_OFFSET=-1` while parsing to store zero-based frame numbers matching
OpenCV. Mock CSV fixtures remain zero-based and use the application default offset of `0`.

For an environment where motion fusion performs better, change `VIAME_TRACKER_PIPELINE` in the GPU
override to:

```text
/opt/noaa/viame/configs/pipelines/tracker_default_fish_fusion.pipe
```

That pipeline uses both DEIMv2 color detections and VIAME's motion-channel RF-DETR model and uses
more GPU memory. The same runner command and tracker knobs are compatible with it.

Check VIAME manually:

```bash
source /opt/noaa/viame/setup_viame.sh
viame -h
```

Or use the helper:

```bash
scripts/check_viame.sh
```

Run the default tracker pipeline manually:

```bash
scripts/run_viame.sh /path/to/underwater.mp4 /tmp/viame_tracks.csv
```

The default command used by the app is configured by `VIAME_RUN_COMMAND`:

```bash
source "$VIAME_SETUP_SCRIPT" && kwiver runner -I "$VIAME_ROOT/configs/pipelines" "$VIAME_PIPELINE" -s "input:video_filename=$VIAME_INPUT_VIDEO" -s "input:video_reader:type=vidl_ffmpeg" -s "downsampler:target_frame_rate=$VIAME_DOWNSAMPLE_FPS" -s "downsampler:renumber_frames=false" -s "detector:detector:onnx:score_thresh=$VIAME_DETECTOR_SCORE_THRESHOLD" -s "tracker:track_objects:bytetrack:high_thresh=$VIAME_TRACKER_HIGH_THRESHOLD" -s "tracker:track_objects:bytetrack:low_thresh=$VIAME_TRACKER_LOW_THRESHOLD" -s "tracker:track_objects:bytetrack:new_track_thresh=$VIAME_TRACKER_NEW_TRACK_THRESHOLD" -s "tracker:track_objects:bytetrack:track_buffer=$VIAME_TRACKER_BUFFER_FRAMES" -s "track_writer:file_name=$VIAME_OUTPUT_CSV"
```

Some VIAME installations use different pipeline process names or output writer settings. If that
varies, change `VIAME_RUN_COMMAND` in configuration rather than editing application code.

## API Usage

Upload a video:

```bash
curl -F "file=@underwater.mp4" http://localhost:8000/videos
```

Start processing:

```bash
curl -X POST http://localhost:8000/videos/{video_id}/process
```

Check job status:

```bash
curl http://localhost:8000/jobs/{job_id}
```

List accepted fish tracks:

```bash
curl http://localhost:8000/videos/{video_id}/tracks
```

List all stored tracks, including tracks below the confidence threshold:

```bash
curl "http://localhost:8000/videos/{video_id}/tracks?accepted_only=false"
```

Get summary:

```bash
curl http://localhost:8000/videos/{video_id}/summary
```

Generate an annotated MP4 after processing completes:

```bash
curl -X POST http://localhost:8000/videos/{video_id}/annotate
```

By default, labels include species/class text when available, for example
`track 12 | fish 0.94`. To draw only track IDs and detection confidence values:

```bash
curl -X POST "http://localhost:8000/videos/{video_id}/annotate?include_species=false"
```

Download or stream the generated annotated video:

```bash
curl -L http://localhost:8000/videos/{video_id}/annotated-video --output annotated.mp4
```

A video recorded from a live session answers with the session it came from; an uploaded video
answers 404:

```bash
curl http://localhost:8000/videos/{video_id}/source-session
```

### Cropped Fish Clips

Cut one short clip per accepted fish, reusing any clip that already exists:

```bash
curl -X POST http://localhost:8000/videos/{video_id}/fish-clips
```

Add `?accepted_only=false` to include tracks below the threshold, or `?refresh=true` to re-render
clips that are already cached. A single track can be clipped on its own:

```bash
curl -X POST http://localhost:8000/tracks/{track_id}/clip
curl -L http://localhost:8000/tracks/{track_id}/clip?download=true --output fish.mp4
```

`GET /videos/{video_id}/fish-clips` lists the clips already on disk without rendering anything, and
`GET /tracks/{track_id}/clip` returns 404 until that track has been clipped.

Each clip covers the track's observed frames plus `CLIP_PADDING_SECONDS` of lead-in and lead-out.
The crop is a fixed-size window sized from the track's largest box times `CLIP_ZOOM_MARGIN`, floored
by `CLIP_MIN_CROP_PIXELS` and clamped to the source frame. Between reported frames the window
follows a straight line from one detection centre to the next, so the fish stays near the middle
without inventing boxes: rectangles and labels are still drawn only on frames with stored
detections. Small crops are scaled up to roughly `CLIP_OUTPUT_SHORT_SIDE` for legibility.

Clips for one video are rendered in a single pass over the source, so generating a gallery costs one
decode rather than one per fish. They are cached under `OUTPUT_ROOT/clips/{video_id}/{track_id}.mp4`
with a small JSON sidecar, are independent of review decisions, and are deleted when reprocessing
replaces the tracks they were rendered from. Review decisions change which clips the gallery lists,
not the clips themselves.

Annotation is synchronous in v1. It renders accepted `FishTrack` and `FishDetection` database rows,
not VIAME internals, so it works with real VIAME results and with `VIAME_MOCK=true`. Lower-confidence
tracks remain stored and available through `tracks?accepted_only=false`, but are not painted as fish.
Mock mode still requires the uploaded file to be a valid playable video for annotation, even though
mock processing itself only copies the CSV fixture.

Example summary:

```json
{
  "video_id": "uuid",
  "status": "completed",
  "fish_tracks": 37,
  "total_detections": 814,
  "mean_track_confidence": 0.91,
  "first_fish_timestamp_seconds": 14.2,
  "last_fish_timestamp_seconds": 532.8
}
```

## Architecture Notes

The v1 worker uses the database as the queue. It claims `queued` jobs with row locking where the
database supports it, marks the job `processing`, runs VIAME, parses CSV, replaces prior video
results, inserts tracks and detections, and marks the job `completed`. Errors are persisted on the
job and the video is marked `failed`.

A partial unique database index guarantees one active job per video even when process requests
arrive concurrently. The API also locks the video row while queueing. Workers publish a heartbeat
throughout long VIAME runs; the dashboard warns when no worker of the configured mode is available.
A processing job whose heartbeat has been stale beyond `JOB_STALE_AFTER_SECONDS` is marked failed
when retried, preventing a crashed worker from blocking that video indefinitely.

This is less operationally complex than Celery or RQ for a starter project, while preserving the
important production boundary: API and GPU worker are separate processes and containers.

Processing is retry-safe at the video-result level: before inserting parsed results for a completed
run, the worker deletes existing tracks/detections for that video. Each worker run writes to a unique
UUID directory under `JOB_ROOT`, so logs and CSV output are not overwritten.

## Live camera monitoring

Set `LIVE_MONITOR_ENABLED=true` in `.env`, then start the optional live worker with the GPU deployment:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile live up --build -d
```

Open the dashboard's **Live monitoring** panel, pick a camera, and select **Start monitoring**. The panel refreshes
every two seconds with an annotated camera snapshot, rolling activity, processing lag, and the latest
50 finalized fish histories. **Stop** finishes active histories and releases the camera connection.
The API queues work; the separate live worker must be running. Mock mode deliberately rejects live
monitoring so fixture detections are never presented as camera observations. Batch uploads and
processing continue through the existing worker.

For a local installation, install `pip install -e '.[live]'`, provide FFmpeg with libx264 on PATH and
a working VIAME installation, run `alembic upgrade head`, and run
`python -m app.workers.live_worker` alongside the API. Set `VIAME_MOCK=false` and
`LIVE_MONITOR_ENABLED=true` in both processes. The Docker API applies migrations to `head` on startup.

Seventeen cameras ship in the registry, and the dashboard dropdown selects which one the pipeline
analyses:

| Key | Label | Source | Schedule |
| --- | --- | --- | --- |
| `coral-city` | Coral City Camera | Miami, Florida - page scrape plus yt-dlp | continuous |
| `smartbay-cam1` | SmartBay Cam 1 | Galway Bay, Ireland - direct HLS | continuous |
| `smartbay-cam2` | SmartBay Cam 2 | Galway Bay, Ireland - direct HLS | continuous |
| `smartbay-cam3` | SmartBay Cam 3 (ANERIS EMUAS) | Galway Bay, Ireland - direct HLS | continuous |
| `onc-folger-pinnacle` | ONC Folger Pinnacle | Barkley Sound, BC - direct HLS | 5 min hourly |
| `onc-china-creek` | ONC China Creek | Alberni Inlet, BC - direct HLS | 5 min hourly |
| `onc-campbell-river` | ONC Campbell River | Campbell River, BC - direct HLS | 5 min hourly |
| `onc-digby-island` | ONC Digby Island | Prince Rupert, BC - direct HLS | 5 min hourly |
| `onc-kitamaat-village` | ONC Kitamaat Village | Douglas Channel, BC - direct HLS | 5 min hourly |
| `onc-hartley-bay` | ONC Hartley Bay | Hartley Bay, BC - direct HLS | 5 min hourly |
| `onc-holyrood-bay` | ONC Holyrood Bay | Conception Bay, NL - direct HLS | 5 min hourly |
| `onc-barkley-axis` | ONC Barkley Canyon Axis | Barkley Canyon, BC - direct HLS | 5 min hourly |
| `onc-barkley-upper-slope` | ONC Barkley Canyon Upper Slope | Barkley Canyon, BC - direct HLS | 5 min, start of UTC hour |
| `onc-cascadia-basin` | ONC Cascadia Basin | Cascadia Basin, BC - direct HLS | 5 min hourly |
| `onc-clayoquot-bullseye` | ONC Clayoquot Bullseye | Clayoquot Slope, BC - direct HLS | every 4 h from 00:00 UTC |
| `onc-endeavour-mothra` | ONC Endeavour Mothra | Endeavour Ridge - direct HLS | 4 min every 4 h |
| `onc-tempo-mini` | ONC Tempo Mini - Main Endeavour | Endeavour Ridge - direct HLS | 4 min every 4 h |

> **A playlist URL is not something to open in a browser.** Chrome has no native HLS support, so
> pasting one of these `.m3u8` URLs into it yields a black `<video>` frozen at 0:00 even when the
> camera is broadcasting normally. Watch a camera on its own page instead - the registry carries one
> per camera as `info_url`, and the dashboard links to that and never to the playlist. Do not
> "fix" a camera that was only ever unplayable in your browser.

The SmartBay streams come from the Marine Institute SmartBay Observatory in Galway Bay and are
delivered via HEAnet; the observatory publishes them at <https://smartbay.marine.ie/>, under
**CC BY 4.0**. A camera can be reachable while publishing nothing, which is reported as "online but
not currently broadcasting" rather than an FFmpeg failure.

The thirteen Ocean Networks Canada cameras are seafloor and coastal observatory cameras, watchable at
<https://www.oceannetworks.ca/multimedia/live-cameras/>. Their video is **CC BY-NC-SA 3.0** -
attribution, share-alike, and **non-commercial**, which is *not* the CC BY 4.0 that covers ONC's data
portal and is more restrictive than the SmartBay cameras beside them. **They are unsuitable for a
commercial demo**; the dashboard shows "Ocean Networks Canada (CC BY-NC-SA 3.0)" on each row so that
is visible where the camera is chosen. None of them sets a `region`: there is no Northeast Pacific
species list, and the filter is opt-in, so unset accepts every name rather than silently discarding
identifications.

**Most of these cameras are duty-cycled**, typically five minutes at the top of each hour. Between
windows the playlist answers 404, which is the schedule and not a fault, so an `idle` badge on ten of
the thirteen for most of any given hour is the expected state. Starting a session on an idle camera
fails with "online but not currently broadcasting"; wait for its window, or pick a camera the
dashboard marks `live`.

### Which cameras are broadcasting

`GET /live/sources/health` reports one state per camera, and the dashboard shows it in the camera
dropdown and in a collapsible camera list, refreshed every 30 seconds:

| State | Meaning |
| --- | --- |
| `live` | The playlist advertises a stream. Starting a session here produces frames. |
| `idle` | Reachable and publishing nothing - off its duty cycle, or a 404 from the media server. |
| `offline` | Timed out, refused, or a 5xx. |
| `unknown` | A page source (Coral City, or any non-`.m3u8` URL). Not probed. |

The probe is deliberately narrow. It fetches only URLs already in the registry - never one supplied
by a caller, the same invariant as the resolver - and reuses the resolver's own playlist check rather
than parsing HLS a second time. It never invokes yt-dlp or any other subprocess, which is why a page
source is reported `unknown` instead of resolved: resolution takes seconds, and doing it per camera
would fork seventeen processes on every dashboard poll. One short-timeout GET per camera runs
concurrently, so a camera that is down costs only its own timeout, and the whole result is cached, so
ONC sees one request per camera per cache window however many browser tabs are open. Nothing about
the endpoint touches the database or the live worker: it answers with the worker stopped, creates no
session rows, and never reports a resolved or redirected URL. Set `LIVE_HEALTH_ENABLED=false` and it
answers `enabled: false` with an empty map, and the dashboard simply shows no badges.

**Only one camera runs at a time.** The live worker runs one session to completion, and there is one
GPU, so the dropdown chooses the camera for the *next* session. Starting a second camera while one is
running returns 409 naming the running camera; switching means stopping first. The selector is
disabled while a session is open, and a running session pins the selector for every browser tab.

The registry is administrator configuration. `LIVE_SOURCE_REGISTRY` overrides it with a JSON array of
`{key, label, url, location, region, info_url, attribution}` objects (only `key`, `label` and `url`
are required; unset, or `[]`, keeps the cameras that ship in code),
`LIVE_DEFAULT_SOURCE_KEY` (default `coral-city`) picks the preselected camera, and `CORAL_CITY_URL`
still overrides the URL of the `coral-city` entry so existing `.env` files keep working. Keys must match `^[a-z0-9-]{1,64}$` and are unique; the settings
load fails otherwise. The API accepts a camera **key** only and answers 404 for an unknown key -
an operator-supplied URL would make FFmpeg and yt-dlp an SSRF sink.

The resolver returns a configured `.m3u8` URL unchanged (after checking the playlist advertises a
stream), and otherwise follows camera embeds and uses yt-dlp for hosted players such as YouTube,
refreshing expiring media URLs on reconnect. If a provider changes or restricts access, status
reports a resolution failure naming that camera. Update yt-dlp (and install its required JavaScript
runtime if requested by the provider), or configure an administrator-supplied direct HTTP(S) HLS URL.
Signed media URLs are never logged or returned by the API.

| Setting | Default | Purpose |
| --- | --- | --- |
| `LIVE_SOURCE_REGISTRY` | seventeen cameras | JSON array of selectable cameras (`key`, `label`, `url`, `location`, `region`, `info_url`, `attribution`) |
| `LIVE_DEFAULT_SOURCE_KEY` | `coral-city` | Camera preselected in the dashboard |
| `CORAL_CITY_URL` | `https://www.coralcitycamera.com/` | Overrides the `coral-city` entry's URL |
| `LIVE_HEALTH_ENABLED` | `true` | Report which cameras are broadcasting; `false` hides the badges |
| `LIVE_HEALTH_TIMEOUT_SECONDS` | `2` | Per-camera probe timeout; a down camera costs only this |
| `LIVE_HEALTH_CACHE_SECONDS` | `20` | How long one round of probe results is reused for every caller |
| `LIVE_LOST_TRACK_SECONDS` | `10` | Finalize after this interval without an observation |
| `LIVE_SEGMENT_SECONDS` | `2` | Continuous FFmpeg capture chunk duration |
| `LIVE_FPS` | `4` | Capture and VIAME sampling rate: one frame every 0.25 seconds |
| `LIVE_CAPTURE_WIDTH` / `LIVE_CAPTURE_HEIGHT` | `1920` / `1080` | Capture bounds; retain source detail without upscaling smaller feeds |
| `LIVE_SNAPSHOT_FPS` | `2` | How often the annotated view is republished; display only, never detection |
| `LIVE_SNAPSHOT_MAX_WIDTH` | `1280` | Width cap for that published frame; larger captures are downscaled for it alone |
| `LIVE_ACTIVITY_WINDOW_SECONDS` | `60` | Dashboard rolling window |
| `LIVE_RETRY_SECONDS` / `LIVE_MAX_RETRY_SECONDS` | `3` / `30` | Exponential reconnect delay bounds |
| `LIVE_MAX_RETRIES` | `10` | Consecutive retries before failing the session |
| `LIVE_READ_TIMEOUT_SECONDS` | `20` | Source resolution/read timeout |
| `LIVE_DETECTOR_TIMEOUT_SECONDS` | `60` | Maximum VIAME time per chunk |
| `LIVE_MAX_SESSION_SECONDS` | `600` | A session stops itself after this long, reconnects included; `0` removes the limit |
| `LIVE_WORKER_STALE_SECONDS` | `120` | Recover abandoned sessions on worker startup/poll |
| `LIVE_MAX_PENDING_SEGMENTS` | `3` | Backlog retained when inference falls behind |
| `LIVE_RECORDING_ENABLED` | `true` | Keep analyzed chunks and publish the session as a video |
| `LIVE_RECORDING_MAX_BYTES` | `8589934592` | Footage retained per session; `0` removes the cap |
| `LIVE_SCRATCH_ROOT` | system temp dir | Short-lived per-frame crop spool; keep it on fast local disk |

Size `LIVE_SEGMENT_SECONDS` against your VIAME startup cost. Every chunk starts a fresh pipeline, and
that startup dominates: on the reference GPU box it is about 12 seconds before any frame is analyzed.
A chunk shorter than the time it takes to analyze means the worker never keeps up and
`dropped_segments` climbs, so it sees only samples of the camera; a chunk comfortably longer gives
continuous coverage at the price of latency. Sampling rate is the other half of the budget: on a busy
reef `LIVE_FPS=5` cost about 30 seconds per 20-second chunk, while `LIVE_FPS=2` cost about 17 seconds
and found nearly the same distinct fish. Measure one chunk on your own footage, then set the segment
length above the measured time and `LIVE_DETECTOR_TIMEOUT_SECONDS` well above it (cold starts are
slower). The former 2-FPS deployment used 60-second chunks with a 180-second timeout and
measured about 37 seconds per chunk. The deployment now uses 4 FPS and preserves up to 1080p
detail. See [the 60% confidence comparison](docs/live-recall-4fps.md) for measured results.

Both halves of the budget have to fit, not just inference. The worker analyzes the next closed
segment on the GPU while the current one's tracking, crops, clips and database writes run on the
CPU, so a segment costs the larger of the two. On the reference box a 60-second chunk at 4 FPS
and 1080p is roughly 54 seconds of inference against roughly 13 seconds of rendering, leaving
inference as the constraint and little headroom: a cold start, a busier scene or another GPU job
can still delay segments, and `LIVE_MAX_PENDING_SEGMENTS` bounds the backlog before frames are
dropped. Rendering is dominated by writes to `OUTPUT_ROOT`, not by image processing — on a
bind-mounted volume a single full-size JPEG can cost over 100 ms — which is why the annotated
view is published at `LIVE_SNAPSHOT_FPS` rather than once per analyzed frame.

`LIVE_FPS=2` means two frames per second (one every 0.5 seconds), not every second source
frame. FFmpeg samples before VIAME; the live worker sets VIAME's downsample target to the same
rate and consumes every decoded segment frame. Backlog limits and detector failures can also
drop whole segments. The current 4 FPS doubles inference frames compared with 2 FPS and reduces
motion steps. It can increase latency and dropped segments on a busy camera. Similar fish counts
at two rates do not prove similar identity accuracy. The 60% acceptance floor uses original model
scores; preserving input detail improves the detector's evidence rather than inflating scores.

VIAME identities are local to each segment. Live association checks class, box area/aspect,
normalized displacement and capture-time motion before accepting any ID hint. A short in-memory
history survives segment boundaries. Only mutually best, unambiguous matches reuse a live track;
uncertain observations start new tracks. Reassociation is limited to two capture seconds (or
`LIVE_LOST_TRACK_SECONDS`, if shorter), with tighter motion checks after missed frames. The
10-second lost-track setting retains media/history; it does not authorize a 10-second identity
search. Expiry advances with analyzed capture timestamps, including empty frames and actual gaps,
not wall-clock waits for capture or inference. Terminal failures and stop still finalize all tracks.
See [live tracking diagnosis and regressions](docs/live-tracking.md) for the failure cases and limits.

Keep `LIVE_SCRATCH_ROOT` on local disk. Each detection spools an annotated crop frame, and small-file
writes to a bound volume are slow enough to decide whether inference keeps up: 420 crop writes take
about 13 seconds on a Windows bind mount against 0.3 seconds on container-local disk. Only finished
crops and clips are written under `OUTPUT_ROOT`; the spool is discarded once a track is finalized.

Lost-track timing uses capture timestamps. In-flight inference is applied before expiry, so visible
finalization is delayed by chunking/inference latency. The annotated view updates per analyzed chunk;
it is not a zero-latency broadcast. Keep an eye on lag and skipped segments: slow inference can miss
activity. VIAME IDs are local to a chunk; spatial/species association carries tracks between chunks.
These are tracking histories, not guaranteed identities of biological fish.

Annotated crops and cropped MP4 clips use the existing track colors, box labels, and crop settings.
Outputs live under `OUTPUT_ROOT/live/<session>/<track>/`; analyzed chunks are retained under
`OUTPUT_ROOT/live/<session>/recording/` until the session's recording is assembled (see below) and
removed after it, and temporary crop frames are removed after successful clip rendering. Final media and database
observations are retained, so provision storage for long monitoring runs. A render failure preserves
the crop and detections and is reported on the track. Failed VIAME runs retain diagnostic logs under
the session's `inference` directory. A crashed worker's histories are finalized when
a live worker next recovers its stale session; start a new session to resume monitoring.

### Reviewing a finished session

When a session stops, the footage it analyzed is assembled into one MP4 and appears in the library
as an ordinary video, marked **Live**, with the camera as its camera ID. Its live fish histories are
copied to that video as tracks and observations, so **Generate annotated video**, track review,
fish clips and CSV exports all work on camera footage exactly as they do on an upload - there is no
separate live annotation path and no manual step.

The recording holds **exactly the frames that were analyzed, in the order they were analyzed**.
Chunks the session skipped - dropped while inference was behind, failed in VIAME, or missed while
reconnecting - were never counted in `frames_processed` and are never recorded, so a detection's
frame number indexes the recording directly and no gap can shift a box onto the wrong frame. The
recording is therefore continuous footage of what was analyzed, not a real-time record of the
camera: a session that skipped a minute produces a video that is a minute shorter, and playback runs
at `LIVE_FPS`, the rate detection sampled at, rather than the camera's native rate.

Each chunk is kept only after its frames are committed to the database, and assembly is a stream
copy of chunks FFmpeg already encoded, so an hour of footage assembles in seconds rather than a
re-encode. Recordings are written to `UPLOAD_ROOT` as `live-<session>.mp4`; at 5 fps and 720p a
session costs roughly 60 MB per hour. `LIVE_RECORDING_MAX_BYTES` bounds one session: once it is
reached the session keeps monitoring and keeps recording fish histories, but stops retaining
footage, and only observations of recorded frames are copied to the video. Set
`LIVE_RECORDING_ENABLED=false` to keep the previous behaviour, where analyzed chunks are discarded
and nothing reaches the library.

To check the whole path without a GPU, VIAME or a camera, run
`python scripts/validate_live_recording.py` (add `--serve` to review the result in the dashboard,
or `--ffmpeg-bin` to point at a portable FFmpeg). It drives the real worker loop, recording writer
and assembly over synthetic chunks and a stubbed detector, then annotates the result through the
API. Camera resolution and VIAME are the only parts it does not cover.

A recording failure never fails a session: the live histories, crops and clips are unaffected and
the session reports that its footage could not be saved. A worker that crashes mid-session leaves
its retained chunks on disk, and the recovery pass that finalizes the session publishes the footage
it had analyzed. Tracks arrive `unreviewed` - live monitoring makes no review decisions - and
**Process again** on a recording replaces them with a fresh VIAME run over the same footage.

### Fish previews in the track table

Every row of a video's track table leads with a small square crop of that fish, so
an operator can see what they are reviewing instead of inferring it from figures.
The crop comes from the sighting that shows the animal best - ranked by the same
crop-size and confidence measures identification selects with, so the frame you are
shown and the frame that would be sent are one judgement, not two.

`GET /videos/{video_id}/thumbnails` generates any that are missing and returns
`[{track_id, url}]`; `GET /tracks/{track_id}/thumbnail` serves one JPEG. Generation
is **per video, in one pass**: reaching a frame means grabbing forward through the
source (never seeking - a crop taken from the wrong frame would show the wrong
fish), so producing one costs almost as much as producing all of them. A 2-minute
720p recording with 27 tracks takes about two seconds; the results are cached beside
the fish clips and served immutable, because a track id is replaced when processing
reruns. A track whose crop could not be rendered is simply absent - a missing
preview is a blank cell, never a table that will not load.

`THUMBNAIL_ZOOM_MARGIN` (default 1.45) sets how much wider than the detection box to
crop. Compared side by side on Coral City footage, 1.9 left the fish too small to
name at table size and 1.45 fills the cell. The column can be turned off from the
table's column menu.

### Species reference photos

A classifier returns *Gadus morhua*. An operator who cannot picture a cod has been
handed a claim with no way to test it, and the honest reaction to an untestable claim
is to believe it. So wherever a species name appears - the track table's Species and
Fishial ID columns, a clip or live tile, the review queue, and the identification
panel - the name carries a small photo of what that species actually looks like. The
identification panel shows the largest one, beside the common name and the credit.

**It is never the detected fish.** It is a stock portrait of the named species, and
every surface says so; the fish's own crop sits next to it, and the two are what the
operator compares.

One lookup is made per species name, ever - not per fish, per track or per page. The
answer is written to `SPECIES_REFERENCE_ROOT` as `<slug>.jpg` beside a `<slug>.json`
sidecar recording the photographer, the licence and the source, and later requests are
plain file reads. Photos come from [iNaturalist](https://www.inaturalist.org) and only
openly licensed ones are stored: an all-rights-reserved photo is not ours to cache and
re-serve, so where a taxon's top photo is one, the taxon's full photo list is read and
the first openly licensed photo is taken instead. Names are matched **exactly** on the
scientific name - a search engine's best guess for a name it does not hold would put
the wrong animal beside a name an operator is being asked to check. A name with no
usable photo is remembered as missing for a day and simply shows no image.

`GET /species/reference?name=...` (repeat `name` for several) returns
`[{species, slug, state, common_name, image_url, attribution, licence, source, source_url}]`;
`GET /species/reference/<slug>.jpg` serves one. `state` is `found`, `missing`, or
`unknown` - the last meaning the server has not looked yet, because one request looks
up at most `SPECIES_REFERENCE_MAX_LOOKUPS_PER_REQUEST` new names and leaves the rest
for the next one rather than holding a table open on third-party lookups.

| Variable | Default | Notes |
| --- | --- | --- |
| `SPECIES_REFERENCE_ENABLED` | `true` | Set false for a deployment with no outbound network. |
| `SPECIES_REFERENCE_ROOT` | `data/species-reference` | Cache directory. Drop your own `<slug>.jpg` files here and they are used as-is - which is how an air-gapped deployment supplies a reference set. |
| `SPECIES_REFERENCE_ALLOWED_LICENCES` | `cc0,pd,cc-by,cc-by-sa,cc-by-nd,cc-by-nc,cc-by-nc-sa,cc-by-nc-nd` | The no-derivatives licences are included because the photo is shown whole, beside its credit, and is never cropped or composited. |
| `SPECIES_REFERENCE_MAX_LOOKUPS_PER_REQUEST` | `8` | New names one request may fetch. |
| `SPECIES_REFERENCE_RETRY_AFTER_SECONDS` | `86400` | How long a name with no photo is remembered as missing. |
| `SPECIES_REFERENCE_MAX_BYTES` | `2097152` | Per-photo download ceiling. |
| `SPECIES_REFERENCE_TIMEOUT_SECONDS` | `10` | Per-request timeout. |

Nothing here is required for the dashboard to work: if the service is unreachable,
disabled, or has no photo for a name, the name is drawn on its own exactly as before.

### Optional Fishial AI species identification

Set `FISHIAL_ENABLED=true`, `FISHIAL_CLIENT_ID`, and `FISHIAL_CLIENT_SECRET` in the
API and live worker environment (Compose forwards these from `.env`). Credentials come
from Fishial. The feature is off by default; enabling it without credentials fails configuration
validation. Before starting, set **Identify species for the first N fish** (0 = off) and
**Clear frames per fish** beside the camera selector. The browser remembers N. Controls lock
while a session is open, and unconfigured deployments hide them and reject nonzero N with 409.
The per-session frame override accepts 1–20; choosing fewer than the configured voting minimum
intentionally produces review required without image calls.

> **Frame floors must be measured, not guessed.** `FISHIAL_MIN_FRAME_CONFIDENCE`
> and `FISHIAL_MIN_CROP_PIXELS` are safety floors, and setting them above the data
> silently disables the whole feature: measured over 411 detections of this
> repository's own Coral City recording, the **0.70 / 96 px** pair kept **3.9%** of
> frames (confidence p90 = 0.71, short side p90 = 103 px) while **0.50 / 40 px**
> keeps **91.0%**. Compose shipped the 0.70/96 pair long after the code defaults
> moved to 0.50/40, so deployments inherited floors that rejected almost every fish
> before a single call was made. Both now default to the measured values in
> `docker-compose.yml`, `.env.example` and `app/config.py` together. Any future
> change to either number must cite a measured percentile.

Only clean, expanded crops of already-detected fish go to the third-party **Fishial AI** API,
and only with both opt-ins. Full frames, annotated crops, letterboxing, camera URLs, and
operator-supplied images are never submitted. Crops stay in the scratch spool until voting
finishes, then are deleted. API secrets use redacted settings and do not enter logs/errors.
If the Fishial API key has a portal upload folder configured, Fishial may also retain submitted
crops in that collection; configure the third-party account accordingly.

Any track that clears the frame **floor** becomes an unpaid **candidate**: it stages crops
locally and costs nothing. Candidates are held in a bounded pool (`CANDIDATE_POOL_SIZE`,
by default several times the fish target), and when the pool is full a stronger track evicts
the weakest one, deleting its staged crops. Within a candidate, frames are **ranked, not gated**:
the best `MAX_STAGED_FRAMES_PER_CANDIDATE` are retained by measured crop quality, at most one
per `MIN_FRAME_SEPARATION_SECONDS` window so the votes stay independent rather than being cast
by near-duplicate frames of a single moment. A better frame evicts the retained worst.

Nothing is paid for until a track **finalizes**. Selection then ranks the finalized candidates
by `fishial_quality_score` — a weighted blend of median crop short side, sharpness, detector
confidence, contrast, colourfulness and retained frame count — rejects anything below
`QUALITY_FLOOR` with zero image calls, and spends the budget on the best. `species_id_fish_enrolled`
counts fish actually **selected**, not fish first sighted. Because the session cannot know its
best fish until it ends, `LATE_RESERVE_FISH` slots are held back until `RESERVE_AFTER_SECONDS`
have elapsed or shutdown releases them. Too few staged frames still means **Review required**
with no image calls. The same biological fish can become a new track after loss; the budget
applies to tracks, not individual animals.

This replaced first-come enrollment, which permanently committed a paid slot on a track's first
clear frame. Arrival time is uncorrelated with identifiability, and on the reference sessions it
spent the whole budget on fish that could not produce enough frames to vote.

Each attempted frame has one vote. Ambiguous predictions abstain; zero Fishial fish objects in
one crop abstains. A response carrying **several** objects is resolved against the target box
stored when the crop was written — the crop is deliberately centred on the detection, so the
fish we asked about is known — accepting the best match only when its IoU clears
`OBJECT_MATCH_MIN_IOU` and beats the runner-up by `OBJECT_MATCH_MIN_MARGIN`; otherwise it
abstains rather than risk attributing a neighbour's identity.

Ranked candidates are then filtered against the camera's **region** before voting. A camera with
no configured region filters nothing. Names are matched on `scientificName`, normalised for case
and whitespace only; there is no fuzzy or genus-level matching, so a near miss abstains. The
region is frozen on the session at start, so later edits to the camera registry cannot
retroactively reinterpret a finished session. A unique winning species must meet the minimum vote count,
the winning-votes / submitted-frames ratio, and the mean winning-score threshold together.
Failed, interrupted, and ambiguous image attempts remain in the ratio denominator; retries
never add votes. All failed frames produce `error`, shown as **Review required**.

A track also stops buying frames early, in both directions. **Decided**: the leader already
satisfies the consensus rule and no distribution of the remaining staged frames could unseat it.
**Unreachable**: even if every remaining frame voted for the leader, the rule still could not be
satisfied. **Declining classifier**: `MAX_EMPTY_RESPONSES` consecutive responses named no species
at all. Calls not made are counted in `species_id_calls_saved` and shown on the dashboard.

The five abstentions are five different operational problems and never collapse into one message:
`insufficient clear frames` (never staged enough views), `below quality floor` (staged, but not
worth paying for), `consensus unreachable` (the frames disagreed beyond recovery),
`classifier returned no candidates` (the model would not name it) and `budget exhausted`. A confident
result is labelled **Fishial AI**; the VIAME species field remains unchanged. The stored JSON
includes the full tally, frame numbers, scores, margins, raw responses, and abstention reasons.
The gallery updates results without replacing playing videos. The session breakdown includes
counts and mean confidence by identified species, review count, and image-call usage.

### Identifying one chosen fish on demand

The automatic pass above spends a budget fixed before a session starts, on whichever fish it
ranks highest. **Identify species** is the other half: an operator picks one fish and how many
frames to buy, and the system picks which frames those are. It is available wherever a fish is
on screen — on a live tile, on a clip tile, in the track table's **Fishial ID** column, and in
the track inspector — and it works on library recordings as well as on a running session,
whether or not that session was started with automatic identification.

`POST /tracks/{track_id}/identify` and `POST /live/tracks/{track_id}/identify` both take
`{"frames": N}`, clamped to `FISHIAL_REQUEST_MAX_FRAMES` (default 12; `.env` sets the default
offered in the dialog). Both claim the fish with a conditional state change, return **202**
immediately, and do the work in a background task: reading footage and waiting on a classifier
are far too slow to hold a request open. Poll `GET /tracks/{track_id}/identification` — or, for a
live fish, the session's own track and clip endpoints — until the state leaves `submitted`. A
fish the automatic pass has already selected (`pending`, `ready`, `submitted`) is refused with
409 rather than paid for twice; a request whose process died is taken over after
`FISHIAL_REQUEST_STALE_SECONDS`.

Frames are read from the footage that actually holds the fish: a library video straight from its
stored file, and a running session from the chunks `RecordingWriter` has retained so far, mapped
through the recording manifest. Both are rectangular, source-resolution crops — never the
annotated view or the letterboxed gallery clip.

Selection applies the same rules as the automatic pass, in the same code
(`app/services/species_quality.py`): reject frames below the safety floors, keep **at most one
frame per `MIN_FRAME_SEPARATION_SECONDS` window**, shortlist three candidates for every frame
requested, decode and measure those, and buy the best. **A fish seen for fewer independent
moments than the frames requested is sent fewer frames, never the same instant twice** — the
result reports `frames_requested`, `frames_selected` and `frames_submitted` separately so the
difference is visible rather than silent. Voting, the regional filter and the early-stop rules
are shared with the automatic pass, so `stopped_early` and the review diagnostics mean exactly
what they mean there.

**A request is deliberately more permissive than the automatic pass**, because the
two answer different questions. The automatic pass spends an unattended budget and
must protect it from junk crops; a request is one operator pointing at one fish and
authorising that spend, so re-applying floors calibrated for unattended spending
just returns "no answer" about a fish they can plainly see. Every
`FISHIAL_REQUEST_*` setting below overrides its unprefixed counterpart, and only for
requested identifications - `request_settings()` builds one relaxed copy of the
settings and passes it down, so selection, voting, consensus and the stop rules stay
*the same code* rather than a second implementation that quietly drifts.

| | Automatic | Requested | Why |
| --- | --- | --- | --- |
| `MIN_FRAME_CONFIDENCE` | 0.50 | 0.00 | `MIN_FISH_CONFIDENCE` already gated these boxes; a second floor only re-rejects fish the operator can see |
| `MIN_CROP_PIXELS` | 40 | 24 | a small fish is exactly the one someone asks about |
| `EDGE_MARGIN_PIXELS` | 4 | 0 | a partly cut-off fish is often still nameable |
| `MIN_VOTES` / `MIN_FRAMES_TO_VOTE` | 3 / 3 | 2 / 1 | with 3–5 frames bought, 3-of-3 means near-unanimity or nothing, and "nothing" cannot be acted on |
| `VOTE_RATIO` | 0.6 | 0.5 | two of the frames sent agreeing is still evidence |
| `MIN_SPECIES_SCORE` | 0.5 | 0.35 | a moderate score is a suggestion worth showing |
| `MAX_EMPTY_RESPONSES` | 2 | 0 (off) | the operator asked for these frames; spend them |
| `REGION_FILTER_ENABLED` | true | false | see below |

**Regional plausibility flags a requested result instead of discarding it.** An
unattended session drops a name its camera's region list does not recognise, because
nobody is there to judge it. A request reports the name *with* the warning and
`implausible_for_region` set, and the panel says "Not expected at this camera —
treat it as a suggestion, not a record". Dropping it silently would leave an
operator with an unexplained blank, which is the worse of the two failures.

**Frames fill the request after covering every moment.** One frame per
`MIN_FRAME_SEPARATION_SECONDS` window is taken before any window is used twice, so
the strongest *independent* evidence is always bought first. Once every moment has
contributed, the next-best frames fill out the count that was paid for: a
second-best view of the same moment is weaker evidence than a new moment, but much
better evidence than none. `windows` in the result reports how many distinct moments
are actually behind an answer, and the panel says so when it is fewer than the
frames sent.

Requested calls are journalled before sending, exactly as the automatic pass reserves. For a live
fish they are counted in `species_id_manual_api_calls`, **separately** from
`species_id_api_calls`: the two are authorised differently, and an operator asking about one fish
must never starve the budget the session was told to spend.

**Hard ceiling: `N * M + FISHIAL_MAX_API_RETRIES` image requests per session.**
`SpeciesIdentifier._reserve()` uses a conditional SQL increment immediately before *every*
recognition request, including 401/timeout/429/5xx retries, and commits the increment with a
per-frame attempt journal before sending. Retries also consume a separately derived, durable,
session-wide retry allowance in that JSON. Auth requests are not image calls. On restart,
uncertain sends remain spent and their frames abstain; they are never replayed. A crash just
before sending may conservatively overcount one reservation. Remaining crops stop at the ceiling.
No prediction table was necessary. Capture, claiming, heartbeat, and uploaded-video processing
retain their existing behavior. Long provider calls can increase processing lag; bounded
capture queues still apply. A forced worker kill can prevent completion, but cannot refund calls.

Defaults below use the `FISHIAL_` environment prefix. They favor abstention and bounded spending;
the model scores are not calibrated probabilities of correctness.

| Setting | Default | Rationale |
| --- | --- | --- |
| `ENABLED` | `false` | Requires explicit deployment and session opt-in. |
| `API_BASE_URL` | `https://api-recognition.fishial.ai/v2` | Current documented HTTPS contract. |
| `CLIENT_ID`, `CLIENT_SECRET` | unset | No embedded credentials. |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Bounds each outbound request. |
| `DEFAULT_FRAMES_PER_FISH` | `5` | Allows agreement across several views; range 1–20. |
| `MAX_FISH_PER_SESSION` | `20` | Caps operator enrollment; deployment range 1–200. |
| `MIN_FRAME_CONFIDENCE` | `0.50` | Floor only. At the detector's own threshold; rejects 0% of reference detections. |
| `MIN_CROP_PIXELS` | `40` | Floor only. Coral City's 10th percentile bbox short side; rejects 9.7% there, 0.5% on SmartBay 3. |
| `EDGE_MARGIN_PIXELS` | `4` | Rejects fish clipped by the frame edges. |
| `CROP_MARGIN` | `1.15` | Keeps nearby fins without excessive background; full-frame crops rejected. |
| `BLUR_MIN_VARIANCE` | `0` | Disabled: no sample-validated blur threshold; tune for the camera. |
| `MIN_FRAME_SEPARATION_SECONDS` | `0.6` | Spreads views over capture time, including across worker reconstruction. |
| `MIN_FRAMES_TO_VOTE` | `3` | Prevents guessing from a short glimpse. |
| `MIN_VOTES` | `3` | Requires repeated agreement. |
| `VOTE_RATIO` | `0.6` | Requires a majority including failed image attempts in the denominator. |
| `MIN_SPECIES_SCORE` | `0.5` | Rejects weak winning predictions in addition to agreement. |
| `MIN_FRAME_MARGIN` | `0` | Optional top-two ambiguity gate; default adds no unvalidated score-gap threshold. |
| `MAX_API_RETRIES` | `2` | At most two extra image calls across the entire session. |
| `CANDIDATE_POOL_SIZE` | `0` (auto) | `max(3 x fish_target, fish_target + 8)`, fixed at session start. Staging is free, so keep far more candidates than can be paid for. |
| `MAX_STAGED_FRAMES_PER_CANDIDATE` | `0` (auto) | `frames_per_fish + 2`. Spare frames cost nothing and give the selector and stop rules room. |
| `MAX_STAGED_BYTES` | `536870912` | Generous staging is free in API terms, not in disk terms. Weakest candidates are evicted first. |
| `QUALITY_FLOOR` | `0.0` | Admits everything. The blend's pixel terms are not yet calibrated against stored data; calibrate with the replay harness before raising it. |
| `QUALITY_WEIGHTS` | see `.env.example` | Crop size and sharpness dominate; detector confidence is weakest because it measures "is this a fish", not "is this crop identifiable". |
| `LATE_RESERVE_FISH` | `2` | Slots held for fish that arrive late; clamped below the fish target and always released at shutdown. |
| `RESERVE_AFTER_SECONDS` | `180` | When the reserve opens during a running session. |
| `MAX_EMPTY_RESPONSES` | `2` | Once a track starts coming back unnamed, the rest almost certainly will too. `0` disables. |
| `OBJECT_MATCH_MIN_IOU` | `0.5` | Minimum overlap with the stored target box before a multi-object response is attributed to this track. |
| `OBJECT_MATCH_MIN_MARGIN` | `0.2` | How far the best match must beat the runner-up; below this the frame abstains. |
| `REGION_FILTER_ENABLED` | `true` | Safe on by default: a camera with no configured region already filters nothing. |
| `PREPROCESS` | `none` | **Ships off.** No evidence yet that underwater correction helps this classifier; see below. |
| `CLAHE_CLIP` | `2.0` | Contrast limit when CLAHE is enabled. |
| `UPSCALE_SHORT_SIDE` | `0` | Disabled. Never downscales and never changes aspect ratio. |
| `KEEP_STAGED_CROPS` | `false` | Retains fish imagery on the output volume for offline replay. |

#### Tuning identification yield

Every raw Fishial response is persisted in `fishial_votes_json`, so a configuration change can be
evaluated against real stored data **without spending a single API call**:

```
python scripts/fishial_replay.py --dry-run --session <session-id>
```

It re-runs parsing, the multi-object matcher, the regional filter, voting, consensus and the stop
rules over the stored responses, and reports per track the old outcome versus the new one, plus
the calls the stop rules would have spent against the calls actually spent. Sweep a threshold with
`--set`, which accepts any `fishial_*` setting and validates it:

```
python scripts/fishial_replay.py --dry-run --session <id> --set fishial_max_empty_responses=1
```

Where to reach for each knob:

- **Nothing is ever staged / everything is "insufficient clear frames"** — the floor is above the
  data. Measure the detector's confidence and bbox short-side percentiles for that camera and set
  `MIN_FRAME_CONFIDENCE` and `MIN_CROP_PIXELS` below them. A floor rejecting more than ~25% of
  detections is doing selection's job and should be lowered.
- **The wrong fish get identified** — raise `QUALITY_FLOOR` (calibrate it with `--dry-run` first;
  it starts at 0.0) or widen `CANDIDATE_POOL_SIZE` so selection has more to choose from.
- **The budget runs out before the interesting fish appear** — raise `LATE_RESERVE_FISH` or lower
  `RESERVE_AFTER_SECONDS`.
- **Lots of calls, few answers** — check the `declined` count in `GET /live/{id}/species`. A high
  count means the model would not name these fish, which is not something a threshold can fix;
  lower `MAX_EMPTY_RESPONSES` to stop paying for it sooner.
- **Implausible species appear** — give the camera a `region` in the source registry and add its
  species list to `app/services/species_region.py`.

`--replay <directory> --max-calls <n>` is the only mode that spends money. It refuses to run
without an explicit ceiling and prints a running call count. Use it to A/B `PREPROCESS` variants
over stored crops, which requires `KEEP_STAGED_CROPS=true` on the run that produced them, since
the scratch wipe otherwise removes them.

**Preprocessing ships off (`FISHIAL_PREPROCESS=none`).** Clean original JPEGs are staged
once; only frames selected for recognition are transformed, immediately before durable
reservation. Retries reuse those exact bytes. `none` is byte-identical (including when
an upscale setting exists); `white_balance`, `clahe`, and `both` retain their pixel transforms
and optional upscaling, now applied after decoding the original staged JPEG.

`FISHIAL_PREPROCESS=funie_gan` adds optional offline FUnIE-GAN inference on these selected
crops. It never changes detector input, full frames or annotated media, and adds no Fishial
call site. Model/decode/inference/encoding failures abstain with `preprocessing failed`
before any reservation. The unchanged ceiling is `fish_target * frames_per_fish +
fishial_max_api_retries`; vote, score, region and target-IoU rules remain unchanged. Each
frame's existing JSON audit records mode/model hash, original/submitted hashes, dimensions
and timings. Enhanced bytes live only in memory; normal scratch/retention policy is unchanged.

The GPU live worker reuses VIAME's bundled PyTorch/Pillow through its conditional launcher.
The launcher keeps application site packages first: VIAME's own OpenCV lacks FFmpeg video
decoding and must not replace the application's video-enabled OpenCV. Startup checks the
decoder backend before claiming camera sessions.
The API, mock worker and processing worker gain no inference dependency. The 28,105,229-byte
model is downloaded explicitly, never at startup, and mounted read-only:

```powershell
.venv\Scripts\python.exe scripts/funie_model.py --output data/models/funie/funie_generator.pth
```

Pinned upstream commit: `8f934c834c94e007b00866186b9ee624dc2b7b69`.
[Model source](https://raw.githubusercontent.com/xahidbuffon/FUnIE-GAN/8f934c834c94e007b00866186b9ee624dc2b7b69/PyTorch/models/funie_generator.pth).
Required SHA-256: `e4fcb50e03868f1683c244b1c125def30df335ec43d9bb001b8700c03b8f2bd6`.
The helper verifies size/hash before atomic rename. Minimum generator source, MIT licence
and attribution to Md Jahidul Islam are in `app/vendor/funie_gan/`; no training code is included.

Only after a labelled evaluation justifies enabling it, set `FISHIAL_PREPROCESS=funie_gan`,
`FISHIAL_FUNIE_MODEL_PATH=/models/funie_generator.pth` and the digest above. Choose
`FISHIAL_FUNIE_DEVICE=auto|cpu|cuda` (`auto` prefers CUDA) and JPEG quality 1–100 (default 95).
The live worker validates safe state-dict loading, digest, shape and device at startup before
claiming sessions. Missing/corrupt/incompatible models or unavailable requested CUDA fail
locally; there is no fallback or automatic download. Run standalone commands in an environment
with compatible PyTorch supporting `weights_only=True`, Pillow and OpenCV. Do not install
the upstream legacy training requirements into the API environment.

Run the offline benchmark with the existing GPU worker image (no camera or Fishial calls):

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm --no-deps --env FISHIAL_PREPROCESS=funie_gan --volume "${PWD}:/app:ro" --entrypoint bash live-worker /app/scripts/live_worker_viame.sh scripts/funie_benchmark.py --root /data/outputs --output /data/outputs/fishial-experiments/funie-offline-20260911 --model /models/funie_generator.pth --device cpu
```

Use `--device cuda` for the GPU measurement. `--output` explicitly retains paired JPEGs;
the report includes all original capture-manifest and retained live Fishial crops, warm-up,
decode/inference/encode timing, median/p95, RSS and GPU allocation peaks. The ordinary suite
does not need torch/weights. An explicit real-model check is
`python scripts/funie_smoke.py --model /models/funie_generator.pth` in the same environment,
or `FUNIE_SMOKE=1` with `FUNIE_MODEL` pointing to local weights for the marked pytest test.
To validate video decoding and enhancement together, use the same launcher command with
`scripts/live_runtime_smoke.py --model /models/funie_generator.pth`. It generates a temporary
synthetic H.264 segment, decodes ten frames and runs model inference; no camera or Fishial
connection is made. Always use this launcher for application checks instead of sourcing
VIAME directly, which changes the OpenCV implementation.

The [offline results and future paid command](docs/funie-gan-results.md) document the two
retained SmartBay crops and a separate four-call paired experiment directory. GAN output
can suppress or invent species markings. Neither brightness nor nonempty/usable answers
establish accuracy. Promotion needs representative scientific-name labels, more correct
accepted identifications (or equal correct with fewer abstentions), no increase in confidently
wrong answers, unchanged abstention rules/call ceiling, and acceptable latency/memory.
No labelled end-to-end evidence exists, so `none` remains the justified production default.

To disable, set `FISHIAL_PREPROCESS=none` and restart the live worker, then remove the
optional model file/mount if desired. The worker no longer activates the ML runtime.

The adapter follows Fishial's [v2 API reference](https://docs.fishial.ai/api/api_reference)
and [tutorial](https://docs.fishial.ai/api/api_tutorial), checked on 2026-09-10: JSON credentials
to `/v2/auth`, a bearer token with a 600-second lifetime, then JPEG bytes directly to
`/v2/recognize`. Species IDs and certainty values resolve through `definitions[species_id].scientificName`.
This replaces an earlier v1 signed-upload design. Token refresh occurs
before expiry and once after 401, subject to remaining image retry budget. Contract tests use
`httpx.MockTransport`; no tests contact Fishial, the internet, or cameras.

Migration `0007_live_species_quality` adds three session columns
(`species_id_candidate_pool_size`, `species_id_calls_saved`, `species_id_region`) and one track
column (`fishial_quality_score`), and widens the `fishial_state` check constraint to include
`candidate`. Postgres cannot alter a check constraint in place, so it is dropped and recreated in
both directions; the downgrade first retires any `candidate` rows to `disabled` so the narrower
constraint cannot fail on real data.

Migration `0006_live_species_id` adds five session columns (`species_id_enabled`,
`species_id_fish_target`, `species_id_frames_per_fish`, `species_id_fish_enrolled`,
`species_id_api_calls`) and six track columns (`fishial_state`, `fishial_species`,
`fishial_species_confidence`, `fishial_frames_used`, `fishial_votes_json`,
`fishial_completed_at`), with defaults, a state constraint, and a reversible downgrade.
`GET /live/sources` includes Fishial availability/defaults; `POST /live/start` accepts
`species_id_fish_target` and `species_id_frames_per_fish`. Session and track responses include
progress/results, and `GET /live/{session_id}/species` aggregates the whole session.

Other details: Compose passes the same Fishial configuration to
both relevant services, and stale-worker recovery finishes or abstains outstanding identification
before removing its scratch crops. Deliberate conservative refinements include rejecting tied
winners, multiple-fish responses, full-frame crops, and non-HTTPS provider URLs. Call counts are
reserved before sending (rather than incremented afterwards) to make the crash ceiling reliable.

API: `GET /live/sources` (registry, defaults, and which camera is currently running),
`GET /live/sources/health` (which cameras are broadcasting right now),
`POST /live/start` with `{"source": "<key>"}`, `POST /live/{session_id}/stop`,
`GET /live/latest?source=<key>` (omitted `source` uses the default key), and
`GET /live/{session_id}/{status,activity,tracks,clips}`. Session payloads carry `source_key` and
`source_label`.
Track/clip lists accept `limit` and `offset`; tracks also accept `status=active|finalized`.
`GET /live/{session_id}/annotated-stream` serves MJPEG; add `?snapshot=true` for the latest JPEG.
Before the first frame it returns 503 with `Retry-After: 2`.
`GET /live/tracks/{track_id}/clip` and `/crop` serve generated media. Stopping is asynchronous while
an in-flight detector exits (bounded by its timeout).

## Security Defaults

- Uploaded filenames are retained only as display metadata.
- Stored video filenames are generated UUIDs.
- Annotated video filenames are generated UUIDs under `OUTPUT_ROOT`.
- Fish clips are written under `OUTPUT_ROOT/clips` using video and track UUIDs, and paths are validated to stay inside it.
- Upload size and extensions are configurable.
- The API does not expose arbitrary filesystem path ingestion.
- Public job responses omit worker log paths and never return log contents or the configured shell command.
- VIAME is run through a fixed/admin-configured command, not user-provided shell input.
- User-controlled paths are not interpolated unquoted into shell commands.
- Per-job stdout and stderr are stored under UUID job directories.
- Error messages are bounded before persistence.

## Non-Goals For Version 1

- Species recognition from scratch
- Individual fish re-identification
- Fish biomass estimation
- Stereo length measurement
- Live RTSP ingestion
- Custom model training
- Mobile app

# Optional external datasets and offline detector

See [Brackish, BrackishMOT, Fishial, and OpenAqua guide](docs/external-fish-datasets.md) for sequence-safe imports, offline candidate inference, and separate CVAT suggestions.

# Galway species classification image dataset

The standalone FathomNet and iNaturalist downloader, licence checks, review sheet,
and PyTorch training manifest are documented in [docs/galway_fish_dataset.md](docs/galway_fish_dataset.md).

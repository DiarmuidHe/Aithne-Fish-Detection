# Replacing Ultralytics' tracker: is the new one as good?

Run 2026-12-31. **Yes: on held-out clips labelled by people, the new tracker is better than the
Ultralytics one it replaced, and about three times faster.** It breaks fish into fewer pieces, so
fish counts go down, and on labelled clips they mostly move closer to the true number.

A tracker joins one frame's boxes to the next, so that one fish keeps one number. The detector
(SmartBay Round 3) did not change.

## What changed

- `app/services/box_tracking.py` is now this project's own code, written from the
  [ByteTrack paper](https://arxiv.org/abs/2110.06864). It needs only NumPy and SciPy (BSD).
- The website's match limit went from 0.80 to 0.90 (`app/workers/model_inference.py`), so a fish
  that moves far between two frames is less likely to be given a new number.
- `Dockerfile.lambda` no longer installs Ultralytics, `lap` or `polars`. Every other package in the
  image has the same version as before. The build now stops if Ultralytics comes back.
- Camera-motion compensation, used once in an experiment, is gone. SmartBay's cameras are fixed.

### Why not an existing package

| Option | Licence, checked at its source | Decision |
|---|---|---|
| [ByteTrack](https://github.com/ifzhang/ByteTrack) | MIT | Not copied. Its motion filter is largely the same file as [deep_sort](https://github.com/nwojke/deep_sort)'s, which is GPL-3.0 |
| [Roboflow `trackers` 2.7.2](https://github.com/roboflow/trackers) | Apache-2.0 | Not used. It needs `opencv-python`, a second OpenCV beside the one AWS built into the image |
| Own code from the paper | This project's | Used |

The Ultralytics source was not opened while writing the new code.

## Held-out results

Both trackers got exactly the same saved boxes, at the website's settings (10 frames a second). Higher
is better for HOTA, IDF1 and MOTA. Lower is better for switches (a fish's number changes).

| Clips | Tracker | HOTA | IDF1 | MOTA | Switches | Fragments | Tracks (people's count) | ms a frame |
|---|---|---|---|---|---|---|---|---|
| DIGI4ECO SmartBay 1 and 2 | Ultralytics | 0.307 | 0.320 | 0.326 | 775 | 895 | 966 (390) | 3.0 |
| | New, old match limit | 0.354 | 0.384 | 0.337 | 433 | 814 | 735 (390) | 0.4 |
| | **New** | **0.368** | **0.411** | **0.343** | **309** | 821 | **569** (390) | 0.4 |
| BrackishMOT, 49 clips, Round 3 boxes | Ultralytics | 0.324 | 0.394 | 0.210 | 302 | 303 | 365 (259) | 0.7 |
| | New, old match limit | 0.352 | 0.427 | 0.228 | 195 | 271 | 331 (259) | 0.2 |
| | **New** | **0.372** | **0.468** | **0.241** | **131** | 284 | **254** (259) | 0.2 |
| BrackishMOT, 49 clips, VIAME boxes | Ultralytics | 0.128 | 0.128 | 0.039 | 22 | 58 | 84 (259) | 0.5 |
| | New, old match limit | 0.140 | 0.143 | 0.046 | 16 | 57 | 79 (259) | 0.2 |
| | **New** | **0.142** | **0.144** | **0.048** | **16** | 71 | 70 (259) | 0.2 |

"New" minus Ultralytics, 95% range when the 49 BrackishMOT clips are redrawn at random:

| Boxes | HOTA | IDF1 | MOTA |
|---|---|---|---|
| Round 3 | +0.031 to +0.065 | +0.034 to +0.114 | +0.014 to +0.052 |
| VIAME | +0.005 to +0.023 | +0.007 to +0.025 | -0.003 to +0.024 |

The two SmartBay clips, one by one:

| Clip | Tracker | HOTA | IDF1 | MOTA | Switches | Fragments | Tracks (people's count) |
|---|---|---|---|---|---|---|---|
| SmartBay 1 (92 fish) | Ultralytics | 0.165 | 0.132 | 0.099 | 43 | 74 | 85 |
| | New | 0.174 | 0.141 | 0.101 | 27 | 72 | 69 |
| SmartBay 2 (298 fish) | Ultralytics | 0.403 | 0.448 | 0.589 | 732 | 821 | 881 |
| | New | 0.491 | 0.589 | 0.624 | 282 | 749 | 500 |

SmartBay 1 scores low with both trackers because the detector misses most of its fish. The new
tracker's 69 tracks there are further from 92 than the old 85, but many of the old ones were the same
fish counted again. Every clip's scores are in
`data/outputs/tracker-replacement-20261231/score-held-out-ultralytics-vs-own-0.8-vs-own.json`.

### Does it join different fish by mistake?

Sometimes, as the old one did. Tracks holding three or more boxes of a second fish:

| Clips | Ultralytics | New |
|---|---|---|
| DIGI4ECO SmartBay | 94 of 853 | 77 of 491 |
| BrackishMOT, Round 3 boxes | 68 of 309 | 55 of 206 |
| BrackishMOT, VIAME boxes | 6 of 71 | 11 of 60 |

With Round 3's boxes there are fewer in total, but they are a bigger share, because tracks are longer. That is
the price of the 0.90 limit. At 0.80 the new tracker has fewer mixed tracks (70 and 48) but splits
more fish.

## Fish counts on ordinary SmartBay clips

Nobody has labelled these, so they show how much counts change, not which count is right.

| Clips | Ultralytics | New | Change |
|---|---|---|---|
| 4 SmartBay clips | 2,248 tracks | 1,442 | -36% |
| 209 Round 3 test windows | 26,750 tracks | 17,948 | -33% |

The new tracker reports 4 to 5% more boxes in these clips, so the drop comes from less splitting, not
from ignoring fish. **Do not compare counts made before and after this change.** Process a video
again if you need to compare it.

## Labelling settings

The labelling scripts use another setup (every frame, "botsort" settings). On DIGI4ECO SmartBay 2 with
Round 2's boxes, old and new are level: HOTA 0.477 and 0.475, IDF1 0.559 and 0.556, MOTA 0.650 and
0.650, switches 479 and 468, tracks 674 and 708. The old numbers match the ones recorded on
2026-11-15 exactly, which confirms the scoring.

## How it was kept fair

- The clip groups were fixed before any scoring. Settings were chosen only on BrackishMOT's tuning
  half and DIGI4ECO's Ancona and OBSEA clips, by one rule: the best average of HOTA and IDF1.
  12 combinations were tried in the last round. The held-out clips were then scored once.
- IDF1 and MOTA are checked against the project's `evaluate_mot`. HOTA is written from its published
  definition and checked on hand-worked cases. It is not the official TrackEval program.
- On the tuning clips Ancona and OBSEA, the new tracker is level, not better (HOTA 0.363 against 0.364).

### What this cannot show

- Only two labelled clips are from SmartBay, and most of the SmartBay evidence is one dense school.
- BrackishMOT is a different place, filmed by a different camera.
- Counts in dense schools are still too high: 500 tracks for 298 fish in SmartBay 2.

## The AWS image

`aithne-lambda:round3-20261231` (not pushed). Ultralytics cannot be imported in it, and no Ultralytics
files are in it. The full local AWS flow (`deploy/aws/test_images.py`) passed, on the GPU, with a 115 s
SmartBay upload:

| Image | Time in Lambda | Fish tracks saved |
|---|---|---|
| `round3-20261230` (Ultralytics) | 64 s | 1,112 |
| `round3-20261231` (new) | 69 s, then 61 s | 651 |

The first run of the new image also had to load its files from disk for the first time.

One file in the image, `app/workers/model_inference.py`, still has the line that loads Ultralytics
for the local YOLO detectors. It cannot run there, because Ultralytics is not installed and the AWS
site offers only SmartBay Round 3.

## What still uses Ultralytics

None of this runs on AWS. [Ultralytics says](https://www.ultralytics.com/license) models trained with
its code are AGPL-3.0 too, so changing only the loading code would not fix the YOLO models.

| Use | Where | Suggestion |
|---|---|---|
| Marine Institute, Murky Water A and B, Megalodon detectors | Model picker on a local GPU worker | **Remove from the app**, or keep them in a separate tool. SmartBay Round 3 stays |
| Fishial YOLOv12 detector | Model picker on a local GPU worker | **Remove too, or ask Fishial.** It loads without Ultralytics, but [YOLOv12's code is AGPL-3.0](https://github.com/sunsmarterjie/yolov12) and the weights' licence is not stated |
| SAM 3 detector and labelling | `scripts/sam3_autolabel.py`, `sam3_botsort.py`, `sam3_stages.py`, `smartbay_archive_scan/detector.py` | **Replace the code, keep SAM 3.** Hugging Face Transformers (Apache-2.0, already installed) includes SAM 3; [Meta's own code](https://github.com/facebookresearch/sam3) (SAM License) is the other choice. Check that it gives the same boxes first |
| YOLO training and testing | `scripts/fish_model.py`, `murky_water_detector.py`, `murky_water_onc.py`, `external_fish.py infer-megalodon` | **Move to a separate, optional tool**, or delete if finished with |
| Dependency lists | `pyproject.toml` (`train`, `models`), `scripts/sam3-requirements.txt`, `cloud-labelling-*-requirements.txt`, `Dockerfile.worker.viame` through `models` | Follow the choices above |

Removing Ultralytics from today's files does not remove it from the project's Git history.

## Run it again

```powershell
$env:FISHIAL_PREPROCESS='none'
.venv\Scripts\python.exe -m scripts.tracker_comparison track NEW_NAME
.venv\Scripts\python.exe -m scripts.tracker_comparison score ultralytics own NEW_NAME --group held-out
```

Credits: DIGI4ECO Underwater Fish Tracking Dataset, González-Villà et al. (2026), CC BY 4.0,
doi:10.5281/zenodo.20701225. BrackishMOT, Pedersen et al., CC BY-SA 4.0. SmartBay footage, Marine
Institute, CC BY 4.0.

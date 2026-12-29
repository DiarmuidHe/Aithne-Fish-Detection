# SmartBay round 3: January to June 2026, both cameras

Round 2's student was trained on June to December 2025 only. On the one 2026 clip checked (Cam 1,
2026-03-02 12:53, green murk) its agreement with SAM 3 was **0.53**: it found only 56% of SAM 3's
fish. Round 3 adds **every screenable January–June 2026 day of both cameras**, keeps the round 0–2
labels, and follows round 2's method: scan, select, label on four instances, merge and train on one.

Every number here is agreement with SAM 3's unreviewed labels, never accuracy.

**Outcome (2026-11-16):** the round 3 student beats round 2's on the same 122 test windows (0.789
against 0.779), with nearly all the gain on 2026 footage (0.776 against 0.744). The green-murk clip
went from **0.53 to 0.73**. 2025 held steady (0.797 against 0.801). The plan, with its cost
reasoning, is `docs/smartbay-round-3-plan.md` (local only).

## Decisions (2026-11-15)

| Setting | Value |
|---|---|
| Instances | 4 × g5.xlarge (the 16-vCPU quota): a base from the round 2 image (`ami-05f336952c73b226a`), 193 GB root; 3 labellers from the same image, 96 GB root; shutdown behaviour **Stop** on all |
| Hard cap | **€80**, of the €200 available |
| Days | All 2026 days in the archive: 145 Cam 1, 171 Cam 2, scanned at 30 PNGs and 3 MP4s a day (seed 17) |
| Windows | 3 per training day, 2 per test day; 10% expert and 15% test days per camera; **murky share 0.25** (was 0.15) |
| Forced role | Cam 1 2026-03-02 is *test*, so the 0.53 clip stays unseen |
| Training | RF-DETR Nano at 640 px, **10 h budget** (11 epochs), round 2's validation days kept plus 10% of the new training days |

## What ran (UTC)

| When | Step |
|---|---|
| 11-15, to 15:31 | Base set up and smoke-tested (Phase 1 of the plan) |
| 15:35–17:19 | Scan: base and 3 labellers (launched 15:42), each with its own day lists |
| 17:26 | Selection on the PC: 734 new windows |
| 17:39 | Labelling on all 4. The PC was then switched off: labellers pushed results to the base themselves |
| 23:46 | Base finished its shard; labellers' results arrived 23:47 and 23:59 |
| 23:59–00:00 | Merge into `round-3-train` |
| 11-16, 00:00–02:41 | Restore (the base lacked every window but its own shard's) |
| 02:41–04:18 | Dataset, then the probe epoch |
| 04:18–12:48 | Training, 11 epochs of about 46 minutes |
| 12:48–13:57 | Validation and test inference, threshold, evaluation |
| 13:57–14:31 | Baseline: round 2's student on the same 122 test windows |
| 14:25–14:33 | Pulled to the PC while the base was still up |
| 14:51 | Base stopped itself |

## 0. PC preparation

Bundles, in `data/outputs/smartbay-rounds/round-3/upload/` with a `.sha256` beside each:

```powershell
$env:FISHIAL_PREPROCESS='none'
.venv\Scripts\python.exe -m scripts.cloud_labelling.round2 base-bundle --round 3
.venv\Scripts\python.exe -m scripts.cloud_labelling.round2 previous-bundle --round 3 --with-student
```

`base-bundle` carries the code and the scan day lists; `previous-bundle --with-student` carries
round-2-train's labels and round 2's student (`checkpoint_best_total.pth`), which the baseline needs.
The day lists come from:

```powershell
.venv\Scripts\python.exe -m scripts.smartbay_label_selection --scan-plan 2026-01-01 2026-06-30 `
  --keep data/outputs/smartbay-rounds/round-2/selection
```

It writes `round-3/scan/cam{1,2}-days-<i>.txt` for `i` = 0–3, leaving out days already scanned on the
PC. Rebuild `base-bundle` after rerunning it.

## 1. Base instance

Launch a g5.xlarge from `fish-sam3-round2-base`, 200 GB root, key `fish-sam3-key`, group
`fish-sam3-ssh`, shutdown behaviour **Stop**. A clone of the image already holds SAM 3, both package
sets and the scanner, but none of round 2's restored windows.

On it: upload both bundles and check their SHA256s; unpack the code over `~/aithne` and run
`sha256sum --quiet -c SHA256SUMS`; unpack the labels into a scratch folder, check them there, then
`cp -an data ~/aithne/` so nothing is overwritten; run both bootstrap checks; scan one day per camera
as a smoke test.

The first reads from a restored snapshot are slow (about 4 MB/s for one reader). Parallel `cat` over
`sam3.pt` and the package folders warms them at about 29 MB/s.

## 2. Scan (all 4)

Launch 3 more g5.xlarge from the same image (96 GB root, Stop). Give each the code bundle only. On
each instance `i` (0 = base):

```bash
cd ~/aithne
S=data/outputs/smartbay-rounds/round-3/scan
tmux new-session -d -s scan "(scripts/cloud_labelling/run_scan_days.sh 1 $S/cam1-days-<i>.txt; scripts/cloud_labelling/run_scan_days.sh 2 $S/cam2-days-<i>.txt) 2>&1 | tee -a round3-scan.log"
```

About 39 s a day. Pull each instance's 2026 days to the PC (Git Bash). The pull replaces a local
file when the instance's copy is newer, so leave out the image's 2025 folders:

```bash
MSYS_NO_PATHCONV=1 ./.venv/Scripts/python.exe -m scripts.smartbay_archive_pull --host ubuntu@<IP> --remote /home/ubuntu/aithne/data/archive_scan --local data/archive_scan --once --exclude ".cloud-scan.lock" --exclude "SmartBayCam?_2025*" --exclude "*_scan_2025-*"
```

Two days could not be screened: Cam 1 2026-05-21 (no PNGs, and an MP4 that won't decode) and Cam 2
2026-02-10 (a corrupt MP4). The PC holds 144 of 145 Cam 1 and 170 of 171 Cam 2 days.

## 3. Choose the windows (PC)

```powershell
$env:FISHIAL_PREPROCESS='none'
.venv\Scripts\python.exe -m scripts.smartbay_label_selection `
  --keep data/outputs/smartbay-rounds/round-2/selection --add-camera SmartBayCam2 --only-new --murky-share 0.25
.venv\Scripts\python.exe -m scripts.cloud_labelling.round2 labelling-bundle --round 3 --shards 4
```

**734 new windows**: 352 Cam 1 and 382 Cam 2, spread over every month (Cam 1's June has 6).

- Cam 1's murky quota was met in full (91 of 91), and those windows are genuinely turbid with faint
  fish.
- Cam 2 found only 7 murky windows; strong windows filled the rest.
- Cam 1's light is mostly *low* (314) against round 0's cuts.

The labelling bundle (`aithne-round3-labelling.tgz`) gives each instance a SAM 3 budget of 55,200 s.

## 4. Label on 4 instances, with no PC relay

Round 2 relayed each labeller's results through the PC, which had to stay awake. Round 3 had the
labellers **push straight to the base** over the VPC's private network with
`scripts/cloud_labelling/push_shard.sh`. Set-up:

1. **You (console):** allow SSH from `172.31.0.0/16` in `fish-sam3-ssh`.
2. Make a new key pair for the push only. Put the private key on each labeller as
   `~/.ssh/aithne-shard`, and add the public key to the base's `~/.ssh/authorized_keys` as
   `from="172.31.0.0/16" <public key>`, so it works only inside the VPC.
3. On each labeller, add the base's host key for its private IP (`172.31.13.50` here) to
   `~/.ssh/known_hosts`, checked against the base's own key.

Upload the labelling bundle to all 4, check it and unpack it **once** (it carries a fresh journal).
Then, on the base:

```bash
tmux new-session -d -s label "AITHNE_ROUND=3 AITHNE_GUARD_MINUTES=540 scripts/cloud_labelling/run_round2.sh label 0 4 2>&1 | tee -a round3-label.log"
tmux new-session -d -s after "AITHNE_ROUND=3 AITHNE_TRAINING_HOURS=10 AITHNE_GUARD_MINUTES=960 AITHNE_EXTRA_SHARDS='data/outputs/smartbay-rounds/round-3-shards/1 data/outputs/smartbay-rounds/round-3-shards/2 data/outputs/smartbay-rounds/round-3-shards/3' scripts/cloud_labelling/run_round2.sh after-label 2>&1 | tee -a round3-after.log"
```

And on labeller `i` (1–3), labelling followed by the push in one session:

```bash
tmux new-session -d -s label "AITHNE_ROUND=3 AITHNE_GUARD_MINUTES=540 scripts/cloud_labelling/run_round2.sh label <i> 4 2>&1 | tee -a round3-label.log; AITHNE_ROUND=3 scripts/cloud_labelling/push_shard.sh 172.31.13.50 <i> 2>&1 | tee -a round3-push.log"
```

`push_shard.sh` packs `round-3` without videos, images or logs, copies it to the base, checks its
SHA256 there, unpacks it into `round-3-shards/<i>` and writes `.complete` last. It retries for 40
minutes, and the labeller stops 10 minutes after it ends. `after-label` waits up to 4 h for every
`.complete`.

The base labelled about 29 windows an hour with 2 workers. Labelling took 6.1–6.3 h on each
instance.

## 5. Merge, train and evaluate (base, unattended)

`after-label` ran all of this on its own:

- **Merge:** 1,190 windows (456 from rounds 0–2, 734 new); 708 of the 734 new ones labelled (96%,
  above the 90% gate); **1,026 kept**. The 164 excluded:
  - 123 where static suppression removed at least half of SAM 3's boxes (66 of them Cam 2 2026);
  - 26 that failed labelling (see Problems);
  - 15 *strong* windows SAM 3 left empty.

  Cam 2 2026 lost the most: 102 of 382 windows.
- **Restore:** 1,142 windows, 1,138 byte-identical to the archive. Four 2025 Cam 1 windows could not be
  checked against their source.
- **Dataset** (stride 5): train 817 windows (68,880 frames), validation 87 (7,440 frames, 36 days),
  test 122 (10,290 frames).
- **Training:** 11 epochs. Validation EMA mAP50:95 rose from 0.731 after the first epoch to **0.768**
  after the last, which is the kept checkpoint (SHA256 `963efccf…`). It was still rising, so a longer
  budget would probably help.
- **Threshold:** 0.45, chosen on validation before any test score (validation agreement 0.749).
- **Baseline:** round 2's student, at its own 0.45, on the same 122 test windows.

## 6. Copy back (PC, Git Bash)

Pull while the base is still up, so it needn't be restarted. The baseline only covers the test
windows, so it finishes about 35 minutes after training. Then the base stops 20 minutes later.

```bash
MSYS_NO_PATHCONV=1 ./.venv/Scripts/python.exe -m scripts.smartbay_archive_pull --host ubuntu@<base IP> \
  --remote /home/ubuntu/aithne/data/outputs/smartbay-rounds/round-3-train \
  --local data/outputs/smartbay-rounds/round-3-train --once \
  --exclude "*.jpg" --exclude "*.mp4" --exclude "*.ckpt" --exclude "checkpoint.pth" --exclude "checkpoint[0-9]*.pth" \
  --exclude "checkpoint_best_ema.pth" --exclude "models/*/probe/*" --exclude "*.part" --exclude "*.tmp" --exclude "*.lock"
MSYS_NO_PATHCONV=1 ./.venv/Scripts/python.exe -m scripts.smartbay_archive_pull --host ubuntu@<base IP> \
  --remote /home/ubuntu/aithne/data/outputs/smartbay-rounds/round-3 \
  --local data/outputs/smartbay-rounds/round-3/base --once \
  --exclude "*.mp4" --exclude "videos/*" --exclude "*.jpg" --exclude "*.png" --exclude "*.part" --exclude "*.tmp" --exclude "*.lock"
```

The pull copies nothing at all if any file changes while it runs. So, while the baseline is still
running, also exclude `student/baseline/*`, `journal.json` and `logs/baseline.log`, and pull again once
it ends. The pull ran at about 12 MB/s: 2.6 GB took about 5 minutes.

`round-3/base` gets the base's journal, logs and window records. The base's own
`~/aithne/round3-*.log` files went to `round-3/base/host-logs`. The labellers' shards were not pulled:
their labels are merged into `round-3-train`.

## Results

### Test windows: round 3 against round 2's student

| | Round 2 | Round 3 | Windows |
|---|---|---|---|
| **All** | 0.779 | **0.789** | 122 |
| 2025 | 0.801 | 0.797 | 51 |
| **2026** | 0.744 | **0.776** | 71 |
| 2026 murky | 0.678 | **0.736** | 13 |
| 2026 weak | 0.703 | 0.755 | 10 |
| Cam 1 | 0.793 | 0.804 | 76 |
| Cam 2 | 0.748 | 0.757 | 46 |

- **By window:** 56 better, 11 worse.
- **2026 by month:** every month rose by 0.02–0.06. The largest gains were March (0.73 to 0.78),
  April (0.77 to 0.81) and May (0.71 to 0.77).
- **2025 by month:** within ±0.02.
- **Murky windows:** round 3 matches 81% of SAM 3's boxes, against 75% for round 2. It also puts
  a box on fewer frames: 41%, against 46%.

**The 0.0 months are not failures.** December 2025 (1 test window) and June 2026 (3) show 0.0 for both
students. 26 test windows score 0 for both rounds, and 20 of them have no boxes from either the student
or SAM 3: empty water, where agreement is 0 by definition. Of the other six:

- in five, the student drew 2–16 boxes where SAM 3 drew none. On Cam 1 2025-07-04 04:46, round 2
  drew 391 such boxes and round 3 drew 7;
- in one (Cam 2 2025-11-07 08:01), SAM 3 has 10 boxes that neither student found.

### Local check (PC, RTX 5060 laptop)

```powershell
$env:FISHIAL_PREPROCESS='none'; $env:YOLO_OFFLINE='true'
.venv\Scripts\python.exe -m scripts.student_detector local-eval --render `
  --root data/outputs/smartbay-rounds/round-3-train `
  --video-dir data/outputs/sam3-local-20261115/videos/SmartBayCam1_2026-03-02_1253 `
  --video-dir data/outputs/sam3-botsort-20261014/videos/85ea19d4-db7b-4ed7-90a0-a8acccba2b0c `
  --video-dir data/outputs/sam3-botsort-20261014/videos/SmartBayCam1_2025-08-01_0000
```

| Clip | Round 2 | Round 3 | Notes |
|---|---|---|---|
| **Cam 1 2026-03-02 12:53**, green murk (test day) | 0.528 | **0.725** | SAM 3's boxes matched 56% to 78%; student's boxes matched 90% to 91%; frames with a box 40% to 52% |
| 85ea19d4 (Cam 2 2025-07-17, test day) | 0.770 | 0.775 | Test segment 0.767 to 0.774 |
| Cam 1 2025-08-01 00:00 (training day) | 0.717 | 0.713 | |

The renders are in `round-3-train/local-eval/<clip>/student-vs-sam3-labels.mp4`. The laptop ran at
16–21 FPS.

## Problems and fixes

- **The PC's public IP rotates** within its mobile provider's 80.233.x.x pool. A single-address SSH
  rule left 3 instances unreachable mid-scan. The fix was SSH from `80.233.0.0/16` in
  `fish-sam3-ssh`.
- **The scanner's 80 MB MP4 cap** failed late-May Cam 2 days, whose clips are about 82 MB.
  `MP4_MAX_BYTES` in `scripts/smartbay_archive_scan/workflow.py` is now 150 MB, and those days were
  rerun.
- **The PC couldn't stay on overnight**, so `push_shard.sh` replaced the PC relay (step 4).
- **Restore took 2.7 h**, against round 2's 0.5 h. The base was a fresh clone of the image, not round
  2's base, so it fetched round 2's windows and the labellers' windows from the archive. Restarting
  round 2's base, if it still exists, saves most of this.
- **26 Cam 2 windows failed labelling**, all from 22 May to 30 June 2026 (24 in June, 6 of them test
  windows). The base's four failures read `CutFailed: cut has 376 frames, expected 375`. The other 22
  are on the same days and are likely the same. Cam 2's late-May and June 2026 clips seem to give one
  extra frame in a 30 s cut. **Not fixed.** Look at a clip's frame timing and the cutter's check before
  round 4, then relabel these windows. Until then June 2026 has only 3 test windows.

## Cost

At $1.123 an hour per g5.xlarge, these figures come from the logs. The base's set-up time before its
last boot (15:15) is estimated.

| Item | Instance hours | Cost |
|---|---|---|
| Base: set-up, scan, labelling, restore, training, evaluation | about 25 | about $28 |
| 3 labellers: scan, waiting for the selection, labelling, push | about 25 (about 8.4 each) | about $28 |
| Disks, about 480 GB for a day, plus the image snapshot | | about $2 |
| **Total** | **about 50** | **about $58, about €53** |

That is within the €80 cap. Check Billing → Bills for the real figure. Stopped instances' disks keep
billing until they are terminated.

## Code (uncommitted at the time of the run)

- `scripts/smartbay_label_selection.py`:
  - Cam 1's days come from the 2025 ledger plus later years' day reports;
  - `--murky-share`;
  - `--scan-plan FIRST LAST`;
  - forced roles now apply to Cam 1, with 2026-03-02 as *test*.
- `scripts/cloud_labelling/round2.py`: `--round <n>` (previous round `round-<n-1>-train`),
  `--training-hours`, `base-bundle` and `previous-bundle --with-student`.
- `scripts/cloud_labelling/run_round2.sh`: `AITHNE_ROUND`, `AITHNE_PREVIOUS` and
  `AITHNE_TRAINING_HOURS`. It runs the baseline after training, and a baseline failure only logs.
- `scripts/cloud_labelling/relay_shards.sh`: `AITHNE_ROUND`.
- `scripts/cloud_labelling/push_shard.sh` (new): a labeller pushes its results to the base.
- `scripts/student_detector.py`: `round_eval.json` gains `by_period` (year and month), and the new
  `round-baseline --baseline-from <previous round>` writes `student/baseline_eval.json`.
- `scripts/smartbay_archive_scan/workflow.py`: `MP4_MAX_BYTES` = 150 MB.
- Tests: `tests/test_round2.py`, `tests/test_round_pipeline.py`,
  `tests/test_smartbay_label_selection.py`.

## Clean up (you, console)

- Terminate the base and labellers 1–3. Everything needed is on the PC.
- In `fish-sam3-ssh`, remove the `172.31.0.0/16` rule, the old single-IP rules and the port-0 rule.
  Keep `80.233.0.0/16` only if another round is coming soon.
- Deregister `fish-sam3-round2-base` (`ami-05f336952c73b226a`) and delete its snapshot (EC2 →
  Snapshots). It costs about $3 a month.
- Check EC2 → Instances and Volumes for anything left that you don't expect.

## Next

- Fix the 376-frame cut on Cam 2's late-May and June 2026 clips, then label those 26 windows.
- Training was still improving at epoch 11. In round 4, a 14–16 h budget costs only about $5–7 more
  than 10 h. Retraining on round 3's data alone would cost about $20 for restore plus training,
  unless the round 3 base is kept, which has the dataset and `last.ckpt`.
- SAM 3 is still the teacher. A reviewed check set from the expert days (never labelled or trained
  on) is the only route to real accuracy.

## Licences

Video: Marine Institute SmartBay Observatory, CC BY 4.0. SAM 3: Meta SAM License, which travels with
the student. RF-DETR and its COCO weights: Apache-2.0.

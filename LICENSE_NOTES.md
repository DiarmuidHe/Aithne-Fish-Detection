# License Notes

This project is a starter application that integrates with VIAME as an external processing worker.
It does not include VIAME, VIAME model weights, or third-party model artifacts.

- VIAME core is generally distributed under the BSD-3-Clause license.
- VIAME plugins, bundled dependencies, optional algorithms, and external model artifacts may carry
  different license terms.
- Model licenses must be audited before commercial distribution or hosted production use.
- This starter targets the bundled/default fish detection and tracking stack and avoids casually
  adding optional models with unclear or restrictive licensing.
- A final dependency and model-license audit should be completed before shipping a commercial
  product.

These notes are not legal advice and do not provide legal guarantees.

## Ownership

The project's own code, design and documentation are covered by [LICENSE](LICENSE): all rights
reserved. Everything below belongs to other people and keeps its own licence.

## Main third-party parts (checked 2026-12-30)

| Part | Used for | Licence |
|---|---|---|
| Ultralytics 8.4.175 | **Not in the AWS detection function since 2026-12-31.** Still used on a local GPU worker by the YOLO detectors and SAM 3, and by the YOLO training and SAM 3 labelling scripts | **AGPL-3.0, or a paid Enterprise licence** |
| Fish tracking (`app/services/box_tracking.py`) | Following fish between frames | This project's own code, written from the ByteTrack paper; uses NumPy and SciPy (BSD) |
| RF-DETR 1.11.2 | The SmartBay detection model | Apache-2.0 |
| SAM 3 | Labels the SmartBay model was trained on | SAM License (Meta): published research must acknowledge SAM 3; military and weapons uses are banned |
| SmartBay video (Marine Institute) | Training and live video | CC BY 4.0: credit is required |
| FUnIE-GAN | Optional image enhancement | MIT, in `app/vendor/funie_gan/LICENSE` |
| psycopg | Database connection | LGPL-3.0 |
| AWS Lambda Web Adapter 1.1.0 | Runs the website on Lambda (`Dockerfile.website-lambda`) | Apache-2.0 |

**Open problem:** Ultralytics says a project that uses its code must either be released in full
under AGPL-3.0 or buy an Enterprise licence (<https://www.ultralytics.com/license>). It says the
same about models trained with its code. The AWS images no longer contain Ultralytics, but this
repository still does not fully fit "all rights reserved", because these parts remain:

- The Marine Institute, Murky Water A and B, and Megalodon detectors: Ultralytics code and weights.
- SAM 3, as a detector and as a labeller: Meta's weights, run by Ultralytics code.
- `scripts/fish_model.py` and the murky-water scripts, which train and test YOLO models.
- Fishial's YOLOv12 detector does not load Ultralytics, but YOLOv12's own code is AGPL-3.0
  (<https://github.com/sunsmarterjie/yolov12>). Fishial's repository says MIT and gives no separate
  licence for the weights, so this one is unclear.

See `docs/tracker-replacement-results.md` for what is suggested for each.

Not checked yet: the full dependency list, and the licences of the other datasets
and optional models.

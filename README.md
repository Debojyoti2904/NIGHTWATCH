# NIGHTWATCH

### Evidence-grounded security anomaly detection for degraded CCTV archives

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-Computer%20Vision-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Local%20Dashboard-FF4B4B?logo=streamlit&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-Evidence%20Index-003B57?logo=sqlite&logoColor=white) ![Release](https://img.shields.io/badge/Scope-Archived%20CCTV-0D9488)

**HackAP Hackathon — Campus Vision AI Hackathon**  
**Theme:** Grounded Intelligence Across Live Feeds & Stored CCTV Archives  
**Problem 4:** Security Anomaly Detection (Loitering & Backtracking)

NIGHTWATCH is a local surveillance-analysis prototype that converts low-resolution, noisy CCTV recordings into structured security events and searchable visual evidence. It combines multi-view person detection, motion-aware tracking, operator-defined sensitive zones, temporal anomaly rules and an evidence-grounded natural-language investigation interface.

Instead of asking an operator to review an entire recording or trusting a language model to invent an interpretation of footage, NIGHTWATCH indexes observed movement and provides reproducible answers linked to camera identifiers, timestamps and image crops.

> **Submission scope:** This release supports archived CCTV analysis. Live IP-camera/RTSP monitoring and real-time alert delivery are future work, not claimed as delivered functionality. The recorded throughput demonstrates potential for real-time operation but does not establish live-stream performance.

## Project at a glance

| | |
|---|---|
| **Input** | Authorized MP4, AVI, MOV or MKV archive (up to 200 MB per upload) |
| **Challenge profile** | 240p, 3 FPS, synthetic monochrome noise and central glare |
| **Detection** | Loitering, Backtracking, After-Hours Entry near configured sensitive zones |
| **Output** | Timestamped historical alerts, named bounding-box labels, evidence crops and query results |
| **Measured archive throughput** | 9.97 FPS on a prior 426 × 240, 3 FPS industrial recording (GTX 1650) |
| **Source regression suite** | 173 passed, 3 skipped in the packaging environment |
| **Scope** | Archive-only prototype; live surveillance is explicitly future work |

**For reviewers:** [Installation](#installation) → [Four-stage workflow](#using-nightwatch) → [Sample LLM query](#natural-language-investigation) → [Evaluation](#evaluation-and-results) → [Limitations](#limitations-and-responsible-use).

## Table of contents

- [Problem and objectives](#problem-and-objectives)
- [Requirement coverage](#requirement-coverage)
- [System architecture](#system-architecture)
- [Technical methodology](#technical-methodology)
- [Installation](#installation)
- [Using NIGHTWATCH](#using-nightwatch)
- [Natural-language investigation](#natural-language-investigation)
- [Outputs and evidence](#outputs-and-evidence)
- [Evaluation and results](#evaluation-and-results)
- [Hackathon demonstration](#hackathon-demonstration)
- [Repository structure](#repository-structure)
- [Troubleshooting](#troubleshooting)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future development](#future-development)
- [Acknowledgements](#acknowledgements)

## Problem and objectives

Sensitive campus and industrial facilities, such as server rooms, power infrastructure and chemical storage, require monitoring for unusual movement near access points. Legacy CCTV systems can deliver low-quality video in which individual frames provide insufficient context to distinguish routine movement from prolonged presence or repeated path reversals.

Problem 4 calls for timestamped security alerts in the following format:

```text
[Timestamp, Zone_ID, Event: Loitering | Backtracking | After-Hours Entry]
```

The challenge specifically identifies three major visual difficulties:

- High-noise monochrome infrared footage with intense central hot-spot glare.
- Large coordinate changes between consecutive observations at 3–5 FPS.
- Environmental false alarms caused by moving branches, headlights and cast shadows.

The prescribed simulation converts recordings to grayscale, injects synthetic noise/grain, introduces radial exposure glare and decimates the frame rate to 3 FPS using FFmpeg.

NIGHTWATCH addresses the archived-recording portion of the challenge through a modular perception-to-evidence pipeline. Its objectives are to detect people, maintain camera-local movement histories, reason over observed zone visits, flag policy-defined events and answer operator questions without unsupported factual claims.

## Requirement coverage

| Hackathon requirement | NIGHTWATCH implementation | Submission status |
|---|---|---|
| Archived CCTV analysis | Independent preparation, analysis and investigation | Implemented and exercised on recorded footage |
| Real-time alerts / live feeds | Planned independent RTSP acquisition and streaming alert delivery | **Future work; not delivered** |
| Sensitive zones | Camera-specific polygon policy for server rooms, power infrastructure and chemical storage | Implemented |
| Loitering | Supported in-zone dwell threshold | Implemented; full-duration positive video validation pending |
| Backtracking | Sustained trajectory reversals within a time window | Implemented; controlled trajectory tests passed; positive end-to-end footage validation pending |
| After-hours entry | Confirmed outside-to-inside crossing during 22:00–05:00 | Implemented; controlled/replay validation, not a verified real nighttime field deployment |
| Required alert tuple | ISO 8601 timestamp, zone ID and named event | Implemented |
| Grayscale, noise, glare, 3 FPS | FFmpeg preparation with independently saved outputs | Implemented |
| Low-FPS coordinate jumps | Motion-aware association with appearance and geometry gates | Targeted tracking tests and recorded examples |
| Branches, headlights, shadows | Person-class detection, temporal corroboration and lighting-change/visibility gates | Mitigation implemented; independent negative-control evaluation pending |
| Grounded LLM query | Local FLAN-T5 encoder, constrained parser, LangChain retrieval and visual evidence | Implemented; controlled compound-query tests, limited local neural validation |

## System architecture

```mermaid
flowchart TD
    A[Archived CCTV recording] --> B[Prepare: FFmpeg simulation and normalization]
    B --> C[Saved prepared MP4 and manifest]
    C --> D[Read every prepared frame]
    P[Operator-defined polygon policy and recording clock] --> H
    D --> E[Raw and illumination-corrected views plus overlapping tiles]
    E --> F[YOLOv8n person detection and cross-view fusion]
    F --> G[Motion-aware one-to-one association and track confirmation]
    G --> H[Spatial membership and temporal security engine]
    H --> I[Named alerts and annotated recording]
    G --> J[(SQLite observation and crop index)]
    H --> J
    J --> K[Evidence verification and deterministic event replay]
    K --> L[Results: analytics, trajectories, alert timeline]
    Q[Operator natural-language question] --> M[Local FLAN-T5 encoder and intent classifier]
    Q --> N[Independent constrained query parser]
    M --> O[Intent cross-check and safe query plan]
    N --> O
    O --> R[LangChain retrieval pipeline]
    R --> K
    K --> S[Grounded answer with camera, time and evidence crops]
```

The perception, security and investigation layers are deliberately separated. The LLM interprets supported requests; it does not detect people, infer a facility's restricted status, generate security events or fabricate evidence. Camera operators define the policy, and the temporal engine applies it to observations.

### Technology stack

| Layer | Technology / approach |
|---|---|
| Video preparation | FFmpeg, H.264 MP4 |
| Frame decoding and rendering | OpenCV, NumPy |
| Person detection | Ultralytics YOLOv8n pretrained weights |
| Association | SciPy Hungarian assignment, motion/geometry/appearance gates |
| Spatial policy | Normalized polygons, OpenCV geometry |
| Temporal reasoning | Custom Python security state machine |
| Persistent evidence | SQLite, JPEG crops, SHA-256 integrity checks |
| Natural-language intent | Hugging Face `google/flan-t5-small` frozen encoder + ridge classifier |
| Query orchestration | LangChain Core, validated deterministic retrieval |
| Dashboard | Streamlit, custom polygon canvas, Pandas |
| Verification | Pytest, diagnostic logs, event evaluation CLI |

## Technical methodology

### 1. Independent CCTV preparation

The preparation stage does not invoke YOLO. It stores uploaded inputs in `data/raw/` and derived video in `data/degraded/`. A matching manifest records the source interval, settings, dimensions, FPS, duration and SHA-256 digests. Identical valid preparations can be reused without repeating conversion.

The default challenge profile is **240p, 3 FPS, monochrome IR-style simulation enabled**. The application also offers 360p/480p and 5/8 FPS when the source supports them; it does not upscale or manufacture extra temporal observations. The archived upload limit is 200 MB (200 MiB in the Python check).

The implemented FFmpeg filter first reduces FPS and spatial resolution. For simulation, it applies grayscale conversion, a radial intensity profile and temporal uniform noise. In simplified form, before noise and clipping:

```text
I_sim(x,y) = clip(0.62 * I_gray(x,y) + 155 * exp(-r²), 0, 255)
r² = (x - W/2)² / (0.055 * W²) + (y - H/2)² / (0.055 * H²)
```

The FFmpeg noise strength is 18; the prepared H.264 output uses CRF 35 and `yuv420p`. The simulation approximates a difficult legacy camera, not calibrated physical infrared imaging. The output is checked for resolution, FPS and duration before being accepted.

### 2. Multi-view person perception

A single pretrained YOLOv8n model is reused across views, rather than training a new detector. The default enhanced pipeline processes the raw full frame, an illumination-normalized full frame and four overlapping crops of the enhanced frame. Tile boxes are mapped back to the original image coordinates; detections truncated by artificial tile boundaries are rejected. IoU-based fusion retains a real highest-confidence detector box and records cross-view support.

This approach is intended to improve visibility and small-person detection in degraded images. It cannot reconstruct detail lost to complete saturation, severe occlusion or blur. It increases inference cost compared with a single-view detector.

### 3. Motion-aware tracking at low frame rates

The custom V1.6 tracker associates detector observations with existing track states using gated, one-to-one assignment, prioritizing confirmed tracks. Its association cost combines predicted-center distance, bounding-box IoU, crop appearance similarity and box-size change:

```text
C = 0.40 * distance_term + 0.28 * (1 - IoU)
  + 0.22 * appearance_term + 0.10 * size_term
```

The terms are normalized/clipped and hard gates reject physically implausible changes or ambiguous assignments. The tracker uses a lightweight 192-dimensional grayscale crop descriptor (8 × 24, mean-centered and L2-normalized), not biometric identification or a learned cross-camera ReID model.

Candidate tracks must acquire repeated motion, multiview or strong semantic support before receiving public IDs. Short-gap recovery is conservative, especially beyond two seconds. Prediction aids association only; predicted boxes are never treated as new evidence. Uncertain candidates do not contribute to confirmed dwell. Track IDs describe camera-local histories, not unique physical persons.

### 4. Sensitive-zone policy

The operator draws two adjacent, non-overlapping polygons on a reference frame: a monitoring **buffer** and a **restricted entrance/area**. Polygons are stored in normalized coordinates, with camera and asset identifiers. Policy reuse requires identical camera framing and a matching camera ID. Facility semantics are supplied by the operator; NIGHTWATCH does not infer that a door is a server-room entrance from appearance alone.

| Zone type | Events enabled |
|---|---|
| Outside / public | None |
| Monitoring buffer | Loitering, Backtracking |
| Restricted | Loitering, Backtracking, After-Hours Entry |

The zone anchor defaults to the bounding-box foot point in the dashboard. Center anchoring is selectable when appropriate for the viewpoint. Zone membership is confirmed across consecutive observations, and small boundary excursions do not accrue unsupported dwell.

### 5. Temporal anomaly detection

**Loitering.** The V2.1 security engine accumulates supported time only between consecutive, sufficiently close, in-zone observations for the same track and visit. For archive FPS `f`, the observation gap tolerance is `1.5/f` seconds. Larger gaps do not count as observed dwell; motion state is reset when continuity is lost. Visits expire after the configured gap (default 3 seconds).

```text
Dwell = sum(delta_t for contiguous, confirmed in-zone observation pairs)
Alert when supported dwell >= configured threshold
```

The dashboard defaults to 20 seconds for short demonstrations; use 180 seconds for the challenge's three-minute scenario. The natural-language filter “more than 3 minutes” uses a strict `> 180 seconds` condition, distinct from the alert threshold's inclusive comparison.

**Backtracking.** The engine smooths the last three observations using a median and measures motion in frame-width units (aspect-corrected). A reversal requires sufficient displacement (default 2.5% of image width), a direction change of at least 135 degrees, two consistent opposite-direction segments, and a minimum one-second interval between counted reversals. Three qualifying reversals within 60 seconds trigger an alert by default. This is a geometric image-plane measurement, not calibrated metric distance.

**After-hours entry.** An observed outside-to-inside transition followed by confirmation inside a restricted polygon triggers an alert if the crossing occurred during the fixed local overnight window **22:00–05:00**. A person first detected inside a restricted zone is not treated as having proven entry. Daytime presence alone does not constitute after-hours entry.

Each alert type is emitted at most once per active visit. The engine reports policy-defined movement patterns, not criminal intent.

### 6. Environmental false-alarm mitigation

Motion alone does not create a security alert. Person-class detector observations, crop visibility checks, temporal confirmation, multiview agreement and scene-wide lighting-change rejection provide complementary checks. Stationary people can still be confirmed by persistent semantic evidence, so motion is not a mandatory condition for loitering.

These mechanisms mitigate certain noise and illumination failures; they do not guarantee rejection of every branch, headlight or shadow. Independent environmental tests remain necessary.

### 7. Evidence grounding and investigation

The evidence ledger stores frame inventories, confirmed observations, crop paths and hashes, bounding boxes, source offsets, timestamps, lightweight descriptors, zone visits and alerts. The query path verifies evidence and reconstructs temporal events from the observation ledger. It withholds answers if required evidence is missing, inconsistent or corrupted.

The local FLAN-T5 encoder supplies text embeddings to a regularized ridge classification head fitted on 70 authored examples across seven supported intents. The independent query parser preserves supported location, duration, nighttime and event constraints. The model's predicted intent is cross-checked against that parser. LangChain Core composes interpretation and verified retrieval; the returned factual answer is deterministic, not unconstrained generated prose or SQL.

This separation makes answers auditable and prevents the language model from inventing a security incident merely because a question implies one. Integrity checks detect inconsistencies but do not establish authenticity of footage or resistance to deliberate coordinated tampering.

## Installation

### Prerequisites

- Python 3.10 or 3.11 recommended (Python 3.10+ syntax required).
- FFmpeg with `libx264` on `PATH` (also install `ffprobe` for diagnostics).
- Git for cloning/version control.
- A compatible PyTorch installation; CUDA is recommended for performance, CPU is supported.
- Internet access for first-time dependency and model downloads. No cloud inference, paid API, API key or Ollama is required afterwards.

The development benchmark used Windows 10, an NVIDIA GTX 1650 with 4 GB VRAM, and PyTorch 2.5.1+cu121. Other hardware is not comprehensively benchmarked.

### Windows / PowerShell quick start

Clone this repository using its GitHub **Code → HTTPS** URL, or extract the source release to a clean folder. Run the following from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activation is blocked, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below, or use your existing activated environment.

**Install PyTorch first** for the desired hardware. For the tested CUDA 12.1 configuration, with a compatible NVIDIA driver:

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only use, instead install the corresponding CPU wheels:

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies using the root requirements file (it includes both existing dependency lists):

```powershell
python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
python -c "import torch, cv2; print(torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('OpenCV:', cv2.__version__)"
```

If FFmpeg is missing, install it from [the official download page](https://ffmpeg.org/download.html), add its `bin` directory to `PATH` and reopen your terminal.

### Download the pretrained models

Download YOLOv8n weights once into the repository root using Ultralytics, then cache FLAN-T5-small locally:

```powershell
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
python -m nightwatch.grounded_llm --download
```

Confirm that `yolov8n.pt` exists in the project root. FLAN-T5-small is cached through Hugging Face (roughly 308 MB of model weights, plus tokenizer and dependencies); the **200 MB limit applies to video uploads**, not model downloads. The local investigation layer loads the cached language model on CPU. No custom model checkpoint or training dataset is needed for the fitted intent head.

### Test and launch

```powershell
python -m pytest -q tests_nightwatch
python -m streamlit run nightwatch_dashboard.py --server.port 8502
```

Open [http://localhost:8502](http://localhost:8502). For a private local-only binding, add `--server.address 127.0.0.1` to the Streamlit command. Do not expose private footage or an unauthenticated dashboard to a public network.

## Using NIGHTWATCH

The dashboard has four stages. Preparation and analysis are deliberately independent.

| Stage | Operator action | Result |
|---|---|---|
| 01 Prepare | Upload original footage; choose output FPS/height, simulation and optional trim | Saved normalized recording and manifest |
| 02 Analyse | Select prepared footage; configure camera, asset, polygons and recording clock; run analysis | Tracked and annotated recording, indexed observations, events |
| 03 Results | Open/reverify a completed run; inspect alerts, visit details, trajectories and diagnostics | Verified report and downloadable artifacts |
| 04 Ask NIGHTWATCH | Ask a supported natural-language question about the selected verified run | Grounded answer with visual evidence and query details |

### Step 1 — Prepare

Upload an MP4, AVI, MOV or MKV up to 200 MB, or select a video already in `data/raw/`. Use a source at least 240 pixels high and 3 FPS. Choose 3 FPS, 240p and enable **Simulate monochrome IR noise and centre glare** to reproduce the challenge profile. Optionally trim a continuous interval; do not loop or slow a video to manufacture loitering duration. Click **Prepare video** and wait for completion. Existing native degraded footage can be normalized with simulation disabled.

### Step 2 — Analyse

Select the saved clip from `data/degraded/`. Choose a camera ID and sensitive asset (Server Room, Power Infrastructure or Chemical Storage). Draw vertices for the buffer, finish the polygon, then draw and finish the restricted polygon. Use the reference-frame slider only to improve placement; it does not select the analysed duration. Save or reuse policy JSON only for matching framing.

Set the recording date, time and UTC offset of the **first frame of the prepared clip** (include any source trim offset). Use Known recording time only when known. Otherwise choose Simulated demonstration time, and leave the simulated asset flag enabled when the location is fictional. For a nighttime scenario, 23:00 lies within the fixed overnight policy. Set the dwell threshold to 180 seconds for the challenge; a shorter threshold such as 10 or 20 seconds is acceptable for a separately disclosed short demo. In Advanced settings, select NVIDIA GPU if CUDA is available or CPU otherwise, and Foot or Center zone anchoring as appropriate.

Click **Analyse recording** at the bottom. The selected prepared input bypasses repeated FFmpeg input conversion, but the system still encodes an annotated output for browser playback. Progress displays frame counts and processing stages.

### Step 3 — Results

Review the verified metrics, annotated recording, alert timeline, zone occupancy, dwell statistics, trajectories and visit details. Open a previous completed analysis to investigate it again. Use Reverify evidence if needed. Export the verified report and diagnostics ZIP.

| Visual label | Meaning |
|---|---|
| Green `#ID OUTSIDE` | Confirmed track outside monitored zones |
| Blue `#ID BUFFER` | Confirmed monitoring-buffer presence |
| Orange `#ID RESTRICTED` | Confirmed restricted-zone presence, not necessarily an alert |
| Yellow `?` | Candidate or pending zone confirmation |
| Red with named event | Active visit with a confirmed policy alert |

Labels include supported dwell and reversal counts where applicable. Multiple events can appear on the same active visit. Zone outlines are yellow (buffer) and red (restricted). Older annotated MP4s retain their baked-in labels; reanalyse to produce the updated annotations.

### Step 4 — Ask NIGHTWATCH

Open a completed evidence-verified run in Results, then open the investigation tab. Select a suggested question or enter your own supported question. Click **Ask NIGHTWATCH**, review the answer and supporting observations, and export the answer JSON with evidence references.

The query details identify whether neural intent classification agreed, whether the deterministic fallback was used, and whether LangChain orchestration was available. A fallback is explicitly disclosed rather than represented as successful neural inference.

## Natural-language investigation

The exact sample question from Problem 4 is supported by the constrained query grammar:

> Show all individuals who stayed near the server room for more than 3 minutes between 10:00 PM and 5:00 AM, and note if they changed direction repeatedly.

The intended structured interpretation is:

```json
{
  "intent": "duration",
  "filters": {
    "zone": "asset:server_room",
    "min_seconds": 180.0,
    "night_only": true,
    "event": null,
    "repeated_only": false
  }
}
```

The query evaluates supported nighttime dwell greater than 180 seconds for matching configured asset-zone visits, reporting direction reversals as an additional finding. People are not excluded merely because they did not reverse direction. Separate visits are not silently merged into a unique-person identity. Results are scoped to the selected recording. The supported overnight window is fixed at 22:00–05:00 local recording time.

Other supported questions include:

| Question | Intent |
|---|---|
| Summarize the security activity in this recording | Overview |
| List people who stayed for more than 10 seconds | Duration |
| Who stayed the longest? | Longest supported visit |
| Show loitering alerts | Loitering |
| Show backtracking alerts | Backtracking |
| Show after-hours entry alerts | After-hours entry |
| Show people who changed direction repeatedly | Repeated reversals |

A short clip or daytime recording cannot support a positive three-minute nighttime result. A verified empty result is a valid answer, not an error. Unsupported questions are rejected. The system is constrained structured video investigation, not unrestricted video question answering.

## Outputs and evidence

The security engine emits the required event name, zone identifier and timestamp, along with additional context such as camera, track and source offset. For example, the following is an **illustrative**, not measured, alert:

```json
{
  "timestamp": "2026-12-02T23:03:05+05:30",
  "zone_id": "server_room_buffer",
  "event": "Loitering",
  "camera_id": "CAM_DEMO_01",
  "track_id": 2
}
```

The principal generated files are:

| Artifact | Purpose |
|---|---|
| `data/raw/` | Original uploaded footage |
| `data/degraded/` | Prepared MP4, JSON manifest and FFmpeg log |
| `nightwatch_output/events.sqlite` | Persistent visits, alerts and observation/evidence index |
| `nightwatch_output/backend_jobs/` | Isolated job manifests, policies, logs, reports and previews |
| `annotated.mp4`, `preview.mp4` | Annotated output and browser-compatible playback |
| `events.jsonl`, `run.json` | Event stream and run configuration |
| `observations.csv`, `visit_observations.csv` | Per-frame confirmed/candidate observations and visit state |
| `detection_audit.csv`, `track_links.csv`, `identity_summary.json` | Association and detection diagnostics |
| `frame_metrics.csv` | Frame-loop latency, detection counts and visibility statistics |
| Evidence JPEGs and associated metadata | Visual support for observations and events |
| `verified_report.json`, `investigation.json` | Exportable reports and query/evidence references |

Reports include camera, timestamps and supporting crops/bounding boxes. Generated outputs can contain sensitive personal imagery and are intentionally excluded from version control. Preserve the database and associated job/crop directories together; moving or deleting the evidence may cause verification to fail.

## Evaluation and results

### Recorded-footage benchmark

The following measurements were recorded during development on a degraded industrial clip using the GTX 1650 4 GB GPU and the same underlying perception/security engine. They are **not** results from the latest annotation release independently re-run on the GPU.

| Metric | Observed result |
|---|---:|
| Input resolution | 426 × 240 |
| Input rate / duration | 3 FPS / 76 s |
| Processed frames | 228 / 228 |
| Frame-loop throughput | 9.97 FPS |
| Logged frame-loop time | 22.86 s |
| Median frame-loop latency | 87.94 ms |
| Full backend analysis elapsed | 30.27 s |
| Recording duration / backend time | 2.51× |
| Confirmed observations | 187 |
| Confirmed public track histories | 6 |
| Verified zone visits | 10 |
| Longest supported visit | 11 s |

The benchmark used simulated daytime clock and asset configuration, with a 20-second dwell threshold; no anomaly alert was produced in that run. It therefore demonstrates throughput, observation indexing and tracking behavior, not positive anomaly recall. A targeted association regression reduced fragmentation of one worker's history from three public IDs to one; no population-wide identity accuracy is inferred.

### Controlled and regression evaluation

| Evaluation | Result | Interpretation |
|---|---|---|
| Archive event-label release regression suite | **173 passed, 3 skipped** | Local source regression suite; skipped optional-dependency tests are not counted as passes |
| Neural intent benchmark: original authored questions | 7/7 | Small task-specific benchmark |
| Neural intent benchmark: additional authored holdout | 13/14 | One classification error |
| Combined authored intent questions | **20/21 (95.24%)** | Intent classification only, not detector accuracy or independent generalization |
| Exact compound-query controlled fixtures | 4/4 | 181 s at night matched; exactly 180 s and daytime rejected; reversals reported without excluding non-reversing visits |
| Controlled backtracking | Positive and negative trajectory tests at 3, 5 and 8 FPS | Temporal-rule validation, not a measured full-video accuracy result |

The compound-query experiments used synthetic observations and the deterministic retrieval path; they do not establish a positive three-minute CCTV example or neural inference accuracy on that exact question. No independently annotated event precision, recall, F1, MOTA/IDF1 or environmental false-alarm rate is claimed.

Reproduce the regression and authored neural intent evaluation:

```powershell
python -m pytest -q tests_nightwatch
python -m nightwatch.intent_classifier
```

The second command requires cached FLAN-T5 weights. The ridge head is fitted on CPU when first needed.

### Independent event evaluation

The repository includes `nightwatch/evaluate.py` to compare generated alerts against independently annotated expected event types, zone IDs and onset offsets. Prepare a ground-truth JSON list (the following value is only an example; replace it with independent annotations):

```json
[
  {"event": "Loitering", "zone_id": "server_room_buffer", "offset_sec": 185.0}
]
```

```powershell
python -m nightwatch.evaluate --ground-truth ground_truth.json --run YOUR_RUN_ID --tolerance 5 --out nightwatch_output/evaluation.json
```

The evaluator produces one-to-one greedy event matches within the onset tolerance, true/false positives, false negatives, precision, recall, F1 and mean absolute onset error. It does not validate identity continuity; evaluate that separately. Independently label the footage before examining predictions. Include true negatives and adverse visual conditions, not only successful examples.

## Hackathon demonstration

A concise demonstration should show the entire evidence lifecycle, not just bounding boxes:

1. Open a short authorized original CCTV recording and generate the 240p/3 FPS noisy grayscale version.
2. Select the prepared file, set a camera and asset, and draw both polygons. Explain why restricted-zone semantics are operator-defined.
3. Analyse the clip, show named track states and any verified events, and inspect trajectories and timestamps. Clearly label any simulated clock and facility policy.
4. Ask a supported question, show the camera/time/crops behind the answer, and open query details to distinguish neural agreement from fallback.
5. Present recorded throughput and regression results with their scope and limitations.

For a **positive** three-minute demonstration, use an authorized continuous recording longer than 180 seconds in which a person remains in a zone long enough to accumulate supported dwell. Use an actual known nighttime clock or a disclosed simulated clock. For backtracking, stage repeated sustained traversals inside a buffer, alongside a straight-walking negative control. For after-hours entry, demonstrate an observed crossing rather than first detection inside. Test separate environmental footage with moving vegetation, shadows and headlights. Do not claim these acceptance tests have been completed merely because the corresponding rules exist.

No demo footage or model weights are distributed in this source release. Use footage that you are authorized to process and share.

## Repository structure

```text
NIGHTWATCH/
├── README.md
├── .gitignore
├── .gitattributes
├── requirements.txt               # Combined dependency entry point
├── .streamlit/config.toml
├── nightwatch_dashboard.py        # Four-tab archive interface
├── nightwatch/
│   ├── requirements.txt           # Core dependencies
│   ├── requirements-llm.txt       # Local investigation dependencies
│   ├── prepared_video.py         # Independent preparation and manifests
│   ├── simulate.py                # FFmpeg simulation CLI
│   ├── jobs.py                    # Isolated analysis jobs and video encoding
│   ├── run.py                     # Frame processing and artifact generation
│   ├── perception.py              # Multiview detector and tracker V1.6
│   ├── vision_utils.py            # Illumination, motion and crop utilities
│   ├── preprocess.py              # Enhancement utilities
│   ├── security_policy.py         # Policy validation and zone/event rules
│   ├── polygon_policy.py          # Polygon policy construction
│   ├── zone_canvas/index.html     # Interactive polygon drawing
│   ├── engine.py                  # Shared temporal primitives
│   ├── security_engine.py         # Security state machine V2.1
│   ├── store.py                   # SQLite persistence
│   ├── evidence.py                # Evidence inventories and verification
│   ├── backend.py                 # Analysis/retrieval service
│   ├── analytics.py               # Statistics and diagnostic export
│   ├── presentation.py            # Recording clock and event annotations
│   ├── query.py / local_query.py  # Validated query constraints
│   ├── grounded_llm.py            # Local FLAN-T5 model loading
│   ├── intent_classifier.py       # Frozen encoder + fitted ridge head
│   ├── investigation.py           # One-click grounded investigation
│   ├── evaluate.py                # Independent event evaluation CLI
│   └── ...                        # CLI utilities and example policies
├── tests_nightwatch/              # Regression tests
├── data/                          # Generated locally; ignored by Git
├── yolov8n.pt                      # Downloaded locally; ignored by Git
└── nightwatch_output/              # Generated locally; ignored by Git
```

## Troubleshooting

| Symptom | Resolution |
|---|---|
| FFmpeg not found | Install FFmpeg, add `bin` to PATH, restart the terminal and check `ffmpeg -version`. |
| Missing `yolov8n.pt` | Download weights into the repository root, then retry. |
| CUDA unavailable / out of memory | Check the driver and PyTorch CUDA build; choose CPU or lower the prepared resolution. Avoid other GPU workloads. |
| AVI preparation metadata mismatch | The decoded FPS, height or duration may differ from the request. Inspect `ffprobe` metadata and the preparation log. Try converting to a standard H.264 MP4 without intentionally changing time. Do not disable the validation. |
| Cannot analyse yet | Complete both valid non-overlapping polygons and enter a valid recording clock. |
| Unexpected zero alerts | Check actual supported dwell, observed entry, timestamps, polygon placement and reversal counts. No alert may be the correct result. |
| Old annotations show only track IDs | Reanalyse the prepared clip using this release; old MP4 labels cannot change retroactively. |
| Neural fallback shown | Verify FLAN-T5 weights are cached and LLM dependencies are installed; see query details. |
| Evidence withheld | Keep original job directories and crops intact; reverify. Do not bypass evidence integrity checks. |

## Limitations and responsible use

- This is an archived CCTV hackathon prototype, not a production surveillance, access-control or emergency response system. The live-feed objective is not satisfied by this release. Legacy low-level capture options in the source are experimental and outside the supported dashboard/investigation workflow.
- Synthetic IR-style degradation is not a replacement for evaluation on native nighttime cameras. Severe glare, occlusions, crowding, steep overhead views and low contrast can cause missed detections, false confirmations or fragmented tracks.
- The recorded throughput and controlled rule tests do not establish detection precision, event recall or general reliability. Positive long-duration footage, environmental negative controls and field evaluation remain necessary.
- Recording timestamps and sensitive-asset semantics are operator-provided. The system cannot authenticate those inputs. Missing observations are not credited as verified dwell.
- Track IDs are session-local; there is no face recognition, biometric identity matching or cross-camera person identification. The image descriptor is handcrafted, not a learned semantic visual embedding.
- The language layer supports a constrained set of intents, filters and one selected verified recording. It may reject unfamiliar wording or fall back to deterministic interpretation. It is not a general-purpose multimodal video reasoning system.
- Loitering and reversals are policy-defined review signals, not proof of wrongdoing. Require human review before intervention or consequential decisions. Process only authorized footage, restrict evidence access, minimize retention and never publish private footage, credentials or personal imagery without permission.

## Future development

| Priority | Planned capability |
|---|---|
| P0 | Independent RTSP/IP-camera live acquisition, receipt/capture timestamp handling, bounded buffering and immediate alert dispatch |
| P0 | Continuous evidence commits and live-session LLM retrieval while retaining the archive workflow |
| P0 | Independent positive anomaly and environmental negative-control evaluation, including long-duration nighttime loitering |
| P1 | Improved robustness under steep overhead cameras, severe occlusion and crowding |
| P1 | Configurable site policies and production-ready access control, retention, health monitoring and deployment safeguards |

Future live mode should reuse the same perception and temporal intelligence while isolating each camera's tracking state. Real-time performance must be measured on actual network feeds before it is claimed.

## Repository hygiene

This release has one authoritative `README.md` at the repository root. The source archive excludes prior patches, model weights, footage, evidence databases and generated outputs. Extract it into an empty directory for a clean submission rather than merging it into a development tree. The original per-module dependency lists remain the source of truth; the root `requirements.txt` includes both for convenience. Implementation comments explain key invariants without altering the archive algorithms.

## Acknowledgements

Developed for **HackAP Hackathon — Campus Vision AI Hackathon**, Problem 4. NIGHTWATCH builds on open-source tooling and pretrained models:

- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) — pretrained person detection.
- [Google FLAN-T5-small](https://huggingface.co/google/flan-t5-small) — pretrained text encoder.
- [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), [SciPy](https://scipy.org/) and [NumPy](https://numpy.org/) — inference and numerical processing.
- [FFmpeg](https://ffmpeg.org/) — video preparation and encoding.
- [LangChain](https://github.com/langchain-ai/langchain), [Streamlit](https://streamlit.io/) and [SQLite](https://www.sqlite.org/) — investigation, interface and evidence persistence.
- [VIRAT Video Dataset](https://viratdata.org/) — surveillance research footage explored during development; no dataset media is redistributed here.

Pretrained models and third-party components retain their respective licenses. Review their terms and any hackathon submission rules before redistribution or commercial use. No project-specific open-source license is asserted here; the repository owner must select an appropriate license if intended.

---

**NIGHTWATCH — Observe movement. Verify evidence. Investigate with context.**

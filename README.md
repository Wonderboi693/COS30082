# Smart Biometric Attendance & Workplace Emotion Recognition System

End-to-end, real-time facial attendance and affective state monitoring system built for **COS30082 (Computer Vision)** at Swinburne University of Technology. The system unifies face detection, proximity gating, presentation attack detection (anti-spoofing), 1:1 / 1:N identity verification, knowledge-distilled emotion recognition, and stateful temporal fusion behind both a **FastAPI Web Dashboard** and an **OpenCV Desktop HUD**.

---

## 1. System Architecture

Every incoming webcam frame or uploaded image flows through a sequential, fail-closed pipeline:

```mermaid
flowchart LR
    A["Camera / Upload Frame"] --> B["Haar Cascade Face Detector"]
    B --> C{"Proximity Gate<br/>min(w, h) >= 110 px?"}
    C -- "No" --> R1["Reject: FACE_TOO_FAR"]
    C -- "Yes (2.2x Context Crop)" --> D{"AntiSpoofNet Gate<br/>(MSU-MFSD, tau=0.25)"}
    D -- "Spoof" --> R2["Short-Circuit:<br/>SPOOF_ATTACK_DETECTED"]
    D -- "Live" --> E["Embedding Extractor<br/>(Triplet / Softmax / ArcFace)"]
    E --> F["1:N Gallery Lookup / 1:1 Verify<br/>(cosine >= 0.62)"]
    E --> G["Emotion Engine<br/>(Distilled ResNet18, 7 classes)"]
    F --> H["AdaptiveSecurityFusion<br/>(5-frame liveness, EMA emotion, gated EMA template)"]
    G --> H
    H --> I["OpenCV HUD & FastAPI Web UI<br/>+ Attendance CSV"]
```

### Repository Layout

```text
COS30082/
├── checkpoints/                 # Pretrained & fine-tuned model weights
├── data/                        # Datasets, Haar cascades, and enrolled gallery
├── docs/                        # LaTeX reports, figures, and Week 12 interview scripts
│   ├── group_project_report.tex
│   ├── individual_innovation_report.tex
│   ├── sections/
│   ├── innovation_sections/
│   └── figures/
├── frontend/
│   ├── app.py                   # OpenCV Desktop HUD ([E] Enroll, [R] Reset, [Q] Quit)
│   └── web/                     # Single-page Web Dashboard (HTML/CSS/JS)
├── scripts/                     # Standalone module test & evaluation scripts
├── src/
│   ├── config.py                # Global paths, hyperparameters, and default thresholds
│   ├── pipeline.py              # Unified FaceAnalysisPipeline (HUD & CLI)
│   ├── anti_spoofing/           # AntiSpoofNet & LivenessDetector (MSU-MFSD)
│   ├── verification/            # Triplet (MetricFaceNet), Softmax, ArcFace & IdentityGallery
│   ├── emotion/                 # ConvNeXt-Tiny teacher, KD ResNet18 student & EmotionDetector
│   ├── innovations/             # AdaptiveSecurityFusion (temporal smoothing + gated EMA updates)
│   └── api/                     # FastAPI backend (main.py, engine.py, gallery.py, models.py, settings.py)
├── tests/
│   └── test_api.py              # End-to-end FastAPI TestClient suite
├── requirements.txt             # Core PyTorch / OpenCV dependencies
└── requirements-web.txt         # FastAPI, Uvicorn, scikit-learn, pytest, httpx
```

---

## 2. Benchmark Results Summary

All metrics below are verified in [docs/sections/03_results.tex](docs/sections/03_results.tex).

### Face Verification (CMU 11-785 Validation — 8,805 Pairs)

| Method | Dim | Params | ROC-AUC (%) | EER (%) | Dataset $\tau_{\text{EER}}$ | Live Op. Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triplet (`MetricFaceNet`)** | **256** | **11.30M** | **96.52** | **9.46** | `0.3333` | **`0.62`** |
| Softmax (`FaceEmbedder`) | 512 | 11.44M | 89.94 | 17.57 | `0.2008` | `0.2007` |
| ArcFace (`FaceEmbedder`) | 512 | 11.44M | 87.29 | 20.66 | `0.2392` | `0.2391` |

> **Why `0.62` for live Triplet operation?** On unconstrained webcam captures, genuine matches score `0.90–0.97`, whereas impostors sharing similar ambient lighting or eyewear can score `~0.51` and pass the raw `0.3333` dataset EER threshold. Tightening the default to `0.62` (adjustable via the Web UI slider or `FACE_THRESHOLD`) rejects `~0.51` impostors as `UNKNOWN` while passing genuine live frames.

### Anti-Spoofing (MSU-MFSD Validation — 24 Samples, 11.23M Params)

- **Validation ROC-AUC:** `100.0%` (`0.00%` APCER, `0.00%` BPCER, `0.00%` ACER at $\tau = 0.65$; bona fide mean `0.9583`, spoof mean `0.3627`).
- **Live Webcam Calibration:**
  - **$2.2\times$ per-face context crop** (or full frame in `FaceAnalysisPipeline`) to preserve phone bezels, paper edges, and screen moiré.
  - **`FACE_LIVENESS_THRESHOLD` = `0.25`** (default in both `src/api/settings.py` and `src/pipeline.py`), separating close-up phone screen replays (`~0.23`) from live webcam frames with glasses glare (`0.27–0.34`).
  - **Proximity Gate (`min(w, h) >= 110 px`):** Blocks far-field screen replays (`FACE_TOO_FAR`) where optical low-pass anti-aliasing attenuates OLED pixel grids.
  - **Online Template Anti-Poisoning Gate (`AdaptiveSecurityFusion`):** Requires `liveness >= 0.70` and `similarity >= 0.75` (`should_update_template()`) before performing $\beta = 0.05$ EMA gallery centroid updates, preventing same-environment screen replays (`~0.54` liveness) from poisoning enrolled templates.

### Facial Emotion Recognition (RAF-DB Test — 7,178 Images, RTX 4060 Latency)

| Model | Params | Test Acc. (%) | Macro-F1 (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| ResNet34 (4-ep. warm-up) | 21.34M | -- | 28.05 (val) | -- |
| ConvNeXt-Tiny (Teacher) | 27.91M | 69.35 | 68.27 | 1.69 |
| **ResNet18 (Distilled Student)** | **11.24M** | **69.94** | **68.59** | **1.05** |

---

## 3. Quickstart & Setup

### Environment Setup

Using `.venv` with `uv` (or `pip`):

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-web.txt
```

### Checkpoint Placement (`checkpoints/`)

Ensure the trained weights are placed in `checkpoints/`:

- `checkpoints/best_metric.pth` — Triplet (`MetricFaceNet`) verification backbone
- `checkpoints/best_softmax.pt` — Softmax (`FaceEmbedder`) verification backbone
- `checkpoints/best_arcface.pt` — ArcFace (`FaceEmbedder`) verification backbone
- `checkpoints/best_antispoof.pt` — MSU-MFSD `AntiSpoofNet` liveness gatekeeper
- `checkpoints/best_emotion.pt` / `checkpoints/best_emotion_distill_student.pt` — RAF-DB emotion recognition weights

### Launch FastAPI + Web Dashboard

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (interactive API docs at `/docs`). The Web Dashboard provides **6 tabs**:

1. **Live check-in:** Real-time webcam verification (1:N), liveness spoof alerts (`SPOOF?`), live emotion readout, model selector, cosine threshold slider, and automatic cooldown-gated attendance logging.
2. **Enroll:** Register a new person from one or more uploaded/captured face images.
3. **Verify 1:1:** Direct pairwise similarity check between two uploaded face images.
4. **People:** Inspect enrolled identities, thumbnails, and delete records.
5. **Attendance:** View daily attendance check-in logs saved under `outputs/attendance_logs/`.
6. **Models:** Hot-swap between `triplet`, `softmax`, `arcface`, and `classification` (saved face crops are automatically re-embedded without re-enrollment).

**Environment Variable Overrides:**

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FACE_MODEL` | `""` (auto: `triplet`) | Active recognition backend (`triplet`, `softmax`, `arcface`, `classification`) |
| `FACE_THRESHOLD` | `""` (model default: `0.62` for Triplet) | Override cosine match threshold |
| `FACE_LIVENESS_THRESHOLD` | `0.25` | Live anti-spoofing gate threshold |
| `FACE_ENABLE_EMOTION` | `1` | Set to `0` to disable emotion inference |
| `FACE_DEVICE` | `auto` | Compute device (`auto`, `cpu`, `cuda`) |

### Launch OpenCV Desktop HUD

```bash
.venv/bin/python -m frontend.app
```

*(On Wayland Linux desktops, `frontend/app.py` automatically configures `QT_QPA_PLATFORM=xcb` if unset.)*

**Keyboard Controls:**
- `[E]` — Enroll the current live face into `data/gallery/`
- `[R]` — Reset `AdaptiveSecurityFusion` temporal liveness and emotion buffers
- `[Q]` — Quit the HUD

---

## 4. Testing, Reports & Team Credits

### Running Tests

```bash
.venv/bin/pytest tests/test_api.py -q
```

### Compiling LaTeX Reports

From `docs/`, compile either report twice with `pdflatex`:

```bash
cd docs
pdflatex -interaction=nonstopmode group_project_report.tex && pdflatex -interaction=nonstopmode group_project_report.tex
pdflatex -interaction=nonstopmode individual_innovation_report.tex && pdflatex -interaction=nonstopmode individual_innovation_report.tex
```

### Team Contributions (COS30082)

| Team Member | Module Ownership |
| :--- | :--- |
| **Nguyen Lam Minh Huy** | Anti-Spoofing Gatekeeper (`AntiSpoofNet`, $2.2\times$ context cropping, `110 px` proximity gate), Unified `FaceAnalysisPipeline`, OpenCV Desktop HUD, and Individual Innovation (`AdaptiveSecurityFusion`) |
| **Bui Hoang Nguyen Khang** | Softmax & ArcFace Embedders, FastAPI Backend (`src/api/`), and Web Dashboard (`frontend/web/`) |
| **Nguyen Huyen Trang** | Facial Emotion Recognition (ConvNeXt-Tiny Teacher Training & ResNet18 Knowledge Distillation) |
| **Cung Duy Cuong** | Face Verification Engine & Triplet Metric Learning Pipeline (`MetricFaceNet`) |

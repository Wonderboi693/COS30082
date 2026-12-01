# COS30082 Week 12 Tutorial Interview Script (10 Marks)

**Presenter:** Nguyen Lam Minh Huy  
**Project:** Smart Biometric Attendance & Workplace Emotion Recognition System  
**Individual Innovation:** `AdaptiveSecurityFusion` (`src/innovations/adaptive_fusion.py`)

---

## 1. 60-Second Project Pitch & System Architecture

> "We built an end-to-end, real-time Smart Biometric Attendance and Workplace Emotion Recognition system that runs on both an OpenCV Desktop HUD and a FastAPI Web Dashboard.
>
> Every incoming frame passes through a strict six-stage sequential pipeline:
> 1. **Haar Cascade Face Detection** localizes the primary face.
> 2. **Proximity Gate (`min(w, h) >= 110 px`)** rejects distant faces (`FACE_TOO_FAR`) before expensive inference.
> 3. **Anti-Spoofing Gatekeeper (`AntiSpoofNet`)** evaluates a **$2.2\times$ per-face context crop** around the face. If the frame is flagged as a spoof, the pipeline **short-circuits immediately**—skipping identity embedding, gallery lookup, and emotion inference.
> 4. **Face Verification (`Triplet` / `Softmax` / `ArcFace`)** extracts an L2-normalized embedding for 1:1 verification or 1:N cosine-similarity matching against the enrolled gallery (default operational threshold `0.62`).
> 5. **Distilled Emotion Recognition (`ResNet18`)** classifies the live face into 7 RAF-DB expressions in `1.05 ms` on GPU.
> 6. **`AdaptiveSecurityFusion`** applies 5-frame liveness stabilization, EMA emotion smoothing, and confidence-gated online template updates before logging attendance."

**Why short-circuit on spoof?**  
It enforces fail-closed security (a presentation attack never reaches gallery matching or attendance logging) and saves embedding + emotion compute on rejected frames.

---

## 2. My Core Group Contributions (Anti-Spoofing & Integration)

- **Model & Dataset:** Trained `AntiSpoofNet` (64×64-adapted ResNet18 + 2-layer MLP head) on **MSU-MFSD**, achieving **100.0% validation ROC-AUC** (`0.00%` APCER/BPCER/ACER at $\tau = 0.65$).
- **Why $2.2\times$ Context Cropping Replaced Tight Crops:** Tight $64 \times 64$ Haar crops strip away phone bezels, paper edges, and background moiré—causing live webcam scores to collapse to `0.05–0.13`. Expanding to a **$2.2\times$ per-face context crop** preserves peripheral spoof cues while keeping the subject centered.
- **Domain-Shift Threshold Calibration (`0.25–0.28`):** Because webcam sensors differ from MSU-MFSD, we calibrated $\tau_{\text{live}} = 0.25$ (previously `0.28`), sitting cleanly between close-up phone screen replays (`0.23`) and live webcam frames with glasses glare (`0.27–0.34`).
- **Optical Low-Pass Aliasing & Proximity Gate (`min(w, h) >= 110 px`):** When a phone replay is held at mid-range, camera optics and MJPEG compression low-pass-filter the OLED pixel grid, raising its liveness score to `0.61`. Enforcing `min(w, h) >= 110 px` forces subjects close enough for moiré/texture cues to remain visible and blocks far-field attacks early.
- **Unified Pipeline & Frontend:** Built `FaceAnalysisPipeline` (`src/pipeline.py`) and the OpenCV Desktop HUD (`frontend/app.py`).

---

## 3. Model Comparisons & Trade-Offs (Teammate Modules + Joint Analysis)

| Module | Model | Params | Val / Test Metric | Latency | Key Trade-Off |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Verification** | **Triplet (`MetricFaceNet`)** | 11.30M | **96.52% AUC, 9.46% EER** ($\tau_{\text{EER}}=0.3333$) | Real-time | Native $64\times 64$ stride-1 stem avoids upsampling blur; open-set generalization |
| Verification | Softmax (`FaceEmbedder`) | 11.44M | 89.94% AUC, 17.57% EER ($\tau_{\text{EER}}=0.2008$) | Real-time | Closed-set cross-entropy; $112\times 112$ upsampling hurts native $64\times 64$ sharpness |
| Verification | ArcFace (`FaceEmbedder`) | 11.44M | 87.29% AUC, 20.66% EER ($\tau_{\text{EER}}=0.2392$) | Real-time | Additive angular margin ($m=0.35, s=32$), also constrained by $64\to 112$ upsampling |
| **Emotion** | ConvNeXt-Tiny (Teacher) | 27.91M | 69.35% Acc, 68.27% F1 | 1.69 ms | High capacity, slower inference |
| Emotion | **ResNet18 (Distilled)** | **11.24M** | **69.94% Acc, 68.59% F1** | **1.05 ms** | **$2.48\times$ smaller, $1.61\times$ faster**, +0.59% accuracy via KD ($\alpha=0.7, T=4.0$) |

**Why Metric Learning (`Triplet` / `ArcFace`) over `Softmax`?**  
Closed-set `Softmax` optimizes class boundaries for the 4,000 training identities; adding a new employee would require retraining the classification head. Metric learning (`Triplet` / `ArcFace`) directly structures the unit hypersphere so **unseen employees enroll in one shot** via cosine similarity.

---

## 4. My Individual Innovation (`AdaptiveSecurityFusion`, 10 Marks)

**Problem:** Stateless per-frame inference suffers from (1) transient liveness dips from motion blur/glare, (2) high-frequency emotion label flickering, and (3) gradual template drift as lighting/eyewear change.

**Three-Stage Solution (`src/innovations/adaptive_fusion.py`, `8.78 µs` CPU overhead):**
1. **Dual-Condition Liveness Stabilization ($W = 5$):** Maintains a 5-frame FIFO mean $\bar{s}_t = \frac{1}{k_t}\sum r_i$. Access requires **both** the instantaneous score and the smoothed score to clear $\tau_{\text{live}}$ (`0.25`), absorbing brief dips without letting a single spoof frame piggyback.
2. **Recursive EMA Emotion Smoothing ($\alpha = 0.6$):** Updates $\mathbf{p}_t = 0.6\,\hat{\mathbf{p}}_t + 0.4\,\mathbf{p}_{t-1}$, eliminating frame-to-frame flicker while adapting to real expression changes in 2–3 frames.
3. **Strict Dual-Gated Online Template Maintenance ($\beta = 0.05$):** Updates the enrolled centroid via L2-normalized EMA $\tilde{\mathbf{e}} = (1 - \beta)\mathbf{e}_{\text{old}} + \beta\mathbf{e}_{\text{probe}}$ **only when** `should_update_template()` passes **both** $\text{liveness} \ge 0.70$ and $\text{sim} \ge 0.75$.
   - **Ablation Results:** Cosine similarity on drifted probes improves from **`0.7819` $\rightarrow$ `0.8011`** while maintaining exact unit norm (`1.000000`) and **`0.00%` drift** under spoof (`0.54 < 0.70`) or impostor (`0.40 < 0.75`) attacks.

---

## 5. Live Demo Walkthrough & Rapid-Fire Tutor Q&A

### Live Demo Order (FastAPI Web Dashboard / OpenCV HUD)
1. **Normal Desk Distance Check-In (`Live check-in`):** Stand at normal desk distance ($\ge 110\text{ px}$ face box). Show green bounding box, live identity match (`0.90–0.97` $\ge 0.62$), liveness score, and live emotion display.
2. **1:1 Impostor Rejection (`Verify 1:1`):** Compare two different people (even with similar glasses/lighting scoring `~0.51`). Point out that `0.51 < 0.62` cleanly rejects as `UNKNOWN` / non-match.
3. **Near-Field Phone Screen Spoof (`Live check-in`):** Hold a phone replay close to the webcam. Show the real-time **`SPOOF?`** alert (`liveness ~0.23 < 0.25`) short-circuiting identity matching.
4. **Attendance Log (`Attendance` tab):** Show the cooldown-gated CSV check-in record with timestamp, matched employee, similarity, and emotion.

### Rapid-Fire Tutor Q&A (6 Anticipated Questions)

1. **Q: Why did you raise the Triplet match threshold from `0.3333` (EER) to `0.62`?**  
   *A:* `0.3333` is the EER on aligned $64 \times 64$ CMU 11-785 validation crops. On live webcam frames, genuine matches score `0.90–0.97`, while impostors wearing similar glasses under the same room lighting can score `~0.51`. Setting `0.62` sits cleanly in that margin, rejecting `0.51` impostors without hurting genuine recall, and remains adjustable via the Web UI slider.

2. **Q: Why is `min_liveness_for_update = 0.70` higher than the live access threshold `0.25`?**  
   *A:* Same-environment phone replays share the room's wall texture and lighting inside the $2.2\times$ crop, which can elevate passive 2D RGB liveness scores to `~0.54`. Separating the **access gate** (`0.25`) from the **template update gate** (`liveness >= 0.70` and `sim >= 0.75`) ensures borderline or replay frames can never trigger EMA updates and poison the enrolled gallery.

3. **Q: Why did `Triplet` (`96.52%`) outperform `ArcFace` (`87.29%`) and `Softmax` (`89.94%`)?**  
   *A:* `MetricFaceNet` was initialized from the 4,000-class supervised backbone with a native $64 \times 64$ stride-1 stem, whereas `FaceEmbedder` (`Softmax`/`ArcFace`) uses a standard ImageNet stem requiring $64 \times 64 \rightarrow 112 \times 112$ upsampling, which introduces interpolation blur.

4. **Q: How did the distilled `ResNet18` emotion student beat its larger `ConvNeXt-Tiny` teacher?**  
   *A:* Soft teacher logits ($\alpha=0.7, T=4.0$) act as dark-knowledge regularization on noisy RAF-DB labels, letting the 11.24M ResNet18 generalize slightly better (`69.94%` vs `69.35%`) while cutting GPU latency from `1.69 ms` to `1.05 ms`.

5. **Q: What happens if an attacker holds a phone screen far away so OLED moiré disappears?**  
   *A:* We observed mid-range replays scoring `0.61` due to optical low-pass anti-aliasing. To counter this, Stage 0 enforces a `min(w, h) >= 110 px` proximity gate (`FACE_TOO_FAR`), forcing subjects close enough for screen artifacts to remain detectable.

6. **Q: How does `AdaptiveSecurityFusion` avoid state bleed when a new person steps in front of the camera?**  
   *A:* Both frontends call `fusion.reset_session()` whenever zero faces (or multiple faces in the Web API) are detected, or when `[R]` is pressed on the HUD, clearing `_liveness_history` and `_emotion_ema`.

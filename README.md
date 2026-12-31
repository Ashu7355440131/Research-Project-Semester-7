# ErgoLift — Physics-Informed & Autonomous Vision Ergonomic Risk Assessment System

A full-stack biomechanics and occupational safety instrumentation platform that combines **classical mechanics (Part II)**, **autonomous vision-based object weight estimation**, **Revised NIOSH & REBA clinical benchmarks**, and **strictly causal Spatial-Temporal Graph Convolutional Networks (ST-GCN)** across a local **Python/PyTorch backend** and a **React + Vite workstation frontend**.

> **Academic Documentation:** The complete formal paper (equations, proofs, dataset audits, causal model results, and live Auto-Detect Vision verification) is compiled in [`docs/ErgoLift_Research_Paper.pdf`](docs/ErgoLift_Research_Paper.pdf) with LaTeX source in [`docs/ErgoLift_Research_Paper.tex`](docs/ErgoLift_Research_Paper.tex).

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Theoretical & Mathematical Foundations](#2-theoretical--mathematical-foundations)
   - [2.1 Why Kinematic Posture Alone Is Insufficient](#21-why-kinematic-posture-alone-is-insufficient)
   - [2.2 Five Vision-Compatible Physical Formulations (Factors 1–5)](#22-five-vision-compatible-physical-formulations-factors-15)
   - [2.3 Unified Compact Physics-Driven Risk Score (0–100)](#23-unified-compact-physics-driven-risk-score-0100)
   - [2.4 Revised NIOSH Lifting Equation (RNLE) & REBA Adjustments](#24-revised-niosh-lifting-equation-rnle--reba-adjustments)
   - [2.5 Autonomous Vision Object Weight Estimation (Auto-Detect Vision ρ·V)](#25-autonomous-vision-object-weight-estimation-auto-detect-vision-ρv)
   - [2.6 Stage 1–4 Multi-Camera CCTV Preprocessing Pipeline](#26-stage-14-multi-camera-cctv-preprocessing-pipeline)
   - [2.7 Deep Learning Models (ST-GCN v4, v5, and CausalPhysicsSTGCN)](#27-deep-learning-models-st-gcn-v4-v5-and-causalphysicsstgcn)
3. [Key Features](#3-key-features)
4. [Prerequisites & Installation](#4-prerequisites--installation)
5. [How to Run](#5-how-to-run)
6. [How to Test & Verify Everything](#6-how-to-test--verify-everything)
7. [HTTP API Reference](#7-http-api-reference)
8. [Measured Benchmark Results](#8-measured-benchmark-results)
9. [Research Boundaries & Limitations](#9-research-boundaries--limitations)

---

## 1. Project Structure

```text
ErgoLift_Web_Showcase/
├── README.md
├── docs/
│   ├── ErgoLift_Research_Paper.pdf        # Full 10-page publication-style research paper
│   ├── ErgoLift_Research_Paper.tex        # Standalone LaTeX source
│   ├── build_paper.py                     # Reproducible paper/PDF build script
│   ├── paper_render.html                  # Typeset KaTeX + SVG render source
│   └── assets/
│       └── live_vision_verify.jpg         # Live Auto-Detect Vision verification capture
├── ErgoLift_Showcase/                     # Local Python/PyTorch inference & HTTP server
│   ├── app.py                             # Loopback HTTP server (127.0.0.1:8000) & REST API
│   ├── physics_engine.py                  # Core Factors 1–5 & Eq. (16)–(17) physics engine
│   ├── cctv_pipeline.py                   # Stages 1–4 raw CSV audit, 10 Hz resampling & NI/REBA
│   ├── train_physics_stgcn.py             # Trainer/evaluator for CausalPhysicsSTGCN (W01–W03 / W04)
│   ├── inference.py                       # Unified ST-GCN v4, v5 & CausalPhysicsSTGCN inference
│   ├── requirements.txt                   # Core Python dependencies (numpy, torch, sklearn, requests)
│   ├── requirements-video.txt             # Video extractor deps (mediapipe, opencv)
│   ├── model/
│   │   ├── ergolift_physics_stgcn.pt      # Causal Physics-Informed ST-GCN weights (15-pt + 8 physics)
│   │   ├── ergolift_physics_stats.json    # Training-only normalizers & W04 evaluation metrics
│   │   ├── ergolift_weight_v5.pt          # Weight-Aware ST-GCN v5 weights (15-pt NIOSH AI)
│   │   ├── ergolift_weight_v5_stats.json  # V5 training-only normalizer stats
│   │   ├── attention_stgcn_v4.pt          # UW-IOM 25-joint Attention ST-GCN v4 weights
│   │   ├── metrics.json                   # Historical UW-IOM v4 held-out test benchmarks
│   │   ├── raw_cctv_audit.json            # Precomputed Stage 1–4 & Part II physics audit table
│   │   └── risk_results.csv               # Benchmark model comparison CSV
│   ├── samples/
│   │   ├── raw_cctv_worker_pose_data.csv  # 2,524-frame raw multi-camera 3D pose CSV (VID_01–VID_06)
│   │   ├── processed_demo_replay.json     # Resampled 10 Hz root-centered CCTV replay bundle
│   │   ├── P06.npz, P09.npz, P17.npz, P18.npz  # Held-out UW-IOM Kinect 25-joint samples
│   │   └── ap_0016.{mp4,npz}, gd_0023.{mp4,npz} # SAFELIFT RGB videos & extracted MediaPipe poses
│   ├── uw_stgcn/                          # Original UW-IOM ST-GCN model definitions
│   └── static/                            # Synced production build of frontend/dist
└── frontend/                              # React 19 + Vite + MediaPipe Tasks Vision UI
    ├── package.json
    ├── vite.config.js                     # Dev proxy to http://127.0.0.1:8000
    ├── public/
    │   ├── models/efficientdet_lite0.tflite # Quantized int8 ObjectDetector for Auto-Detect Vision
    │   ├── wasm/                          # Cached MediaPipe WASM runtime files
    │   └── offline/                       # Full offline fallback bundle (JSON/CSV/videos/samples)
    └── src/
        ├── App.jsx                        # Main state coordinator & real-time MediaPipe loop
        ├── utils/
        │   ├── physics.js                 # Browser mirror of Part II physics engine (60 FPS)
        │   ├── visionWeight.js            # Auto-Detect Vision (self-calibration + ObjectDetector + ROI)
        │   ├── ergonomics.js              # 15-joint kinematics, RNLE/REBA & CSV timeline exporter
        │   └── api.js                     # Backend API client with automatic offline bundle fallback
        └── components/
            ├── TopBar.jsx                 # Mode navigation & PyTorch backend connection indicator
            ├── ControlToolbar.jsx         # Source selector, 3 load input modes, presets, task controls
            ├── MotionStage.jsx            # Canvas skeleton renderer, lever/force vectors & weight HUD
            ├── TimelineChart.jsx          # 3-channel interactive signal scrubber (Score/Torque/NIOSH)
            ├── InspectorPanel.jsx         # Tabbed SI telemetry (Factors 1–5, Score Effect, NIOSH/AI)
            └── ValidationView.jsx         # Held-out ST-GCN metrics, CSV audit & Tables 2–6 summary
```

---

## 2. Theoretical & Mathematical Foundations

All equations below are implemented consistently in both Python (`ErgoLift_Showcase/physics_engine.py`) and JavaScript (`frontend/src/utils/physics.js`). Standard gravitational acceleration is $g = 9.81\text{ m/s}^2$, and workers are represented via a standardized **15-joint 3D Y-up schema** (`nose`, bilateral `shoulder`, `elbow`, `wrist`, `hip`, `knee`, `ankle`, `foot`) root-centered at the mid-hip.

### 2.1 Why Kinematic Posture Alone Is Insufficient

Two workers exhibiting identical trunk flexion ($\theta_{\text{trunk}}$) and knee bend can experience vastly different L5/S1 spinal disc compression depending on whether they lift an empty carton ($0\text{ kg}$) or an industrial crate ($18\text{ kg}$), how quickly they accelerate it upward ($a_y$), how far they reach horizontally ($r$), and how stress concentrates across their palms ($P_{\text{palm}}$).

### 2.2 Five Vision-Compatible Physical Formulations (Factors 1–5)

1. **Factor 1 — Static Mass & Weight via Density–Volume Formulation:**
   Given bounding-box dimensions $(L, W, H)$ in meters and material/SKU bulk density $\rho\ (\text{kg/m}^3)$:
   $$V = L \cdot W \cdot H \quad [\text{m}^3], \qquad m = \rho \cdot V \quad [\text{kg}], \qquad W_{\text{static}} = m \cdot g \quad [\text{N}]$$
   Static base pressure on a horizontal surface/pallet is $P_{\text{base}} = W_{\text{static}}/(L\cdot W) = \rho g H\ [\text{Pa}]$.

2. **Factor 2 — Dynamic Lifting Force & Effective Mass (Newton’s 2nd Law):**
   The $+Y$-upward wrist midpoint $y_{\text{wr}}(t) = \frac{1}{2}(y_{\text{l\_wrist}} + y_{\text{r\_wrist}})$ is causally smoothed with an Exponential Moving Average ($\alpha = 0.35$). Across valid consecutive frames satisfying $10^{-4}\text{ s} < \Delta t \le 0.30\text{ s}$ (gaps reset derivatives):
   $$v_y(t) = \frac{y_{\text{wr}}(t) - y_{\text{wr}}(t - \Delta t)}{\Delta t}, \qquad a_y(t) = \operatorname{clip}\!\left(\frac{\tilde{v}_y(t) - \tilde{v}_y(t - \Delta t)}{\Delta t},\,-6.0,\,+6.0\right)\ [\text{m/s}^2]$$
   $$F_{\text{dyn}}(t) = \max\big(0,\, m\cdot(g + a_y(t))\big)\ [\text{N}], \qquad m_{\text{eff}}(t) = \frac{F_{\text{dyn}}(t)}{g}\ [\text{kg}]$$

3. **Factor 3 — Lumbar L5/S1 Torque via Lever Equilibrium (Inverse Dynamics):**
   Horizontal reach lever arm $r(t)$ on the floor $(XZ)$ plane between causally smoothed wrists and mid-hip:
   $$r(t) = \operatorname{clip}\!\left(\sqrt{(x_{\text{wr}}-x_{\text{hp}})^2 + (z_{\text{wr}}-z_{\text{hp}})^2},\,0.15,\,0.85\right)\ [\text{m}]$$
   $$\tau_{\text{static}}(t) = W_{\text{static}}\cdot r(t), \qquad \tau_{\text{dyn}}(t) = F_{\text{dyn}}(t)\cdot r(t)\ [\text{N}\cdot\text{m}]$$
   Opposing erector spinae muscle tension scales as $F_{\text{muscle}} \approx \tau_{\text{dyn}} / 0.05\text{ m} = 20\,\tau_{\text{dyn}}$ (ergonomic limit: **$\tau_{\max} = 150\text{ N}\cdot\text{m}$**).

4. **Factor 4 — Mechanical Work, Energy & Concentric Lifting Power (Work–Energy Theorem):**
   With hand height above ankle reference $h(t) = \operatorname{clip}(y_{\text{wr}} - y_{\text{an}},\,0.05,\,1.80)\ [\text{m}]$:
   $$E_p(t) = m g h(t), \qquad E_k(t) = \tfrac{1}{2}m v_y(t)^2\ [\text{J}], \qquad P_{\text{mech}}(t) = \max\big(0,\,F_{\text{dyn}}(t)\cdot \max(0, v_y(t))\big)\ [\text{W}]$$
   (High-exertion sustained power limit: **$250\text{ W}$**.)

5. **Factor 5 — Palmar Contact Pressure & 3D Trunk Inclination Kinematics:**
   Using two-hand adult palm contact area $A_{\text{palm}} = 0.018\text{ m}^2$ ($180\text{ cm}^2$) and torso vector $\mathbf{v}_{\text{trunk}} = \mathbf{p}_{\text{mid\_sh}} - \mathbf{p}_{\text{mid\_hp}}$:
   $$P_{\text{palm, dyn}}(t) = \frac{F_{\text{dyn}}(t)}{1000\cdot A_{\text{palm}}}\ [\text{kPa}] \quad (\text{limit: } 15\text{ kPa}), \qquad \theta_{\text{trunk}}(t) = \arccos\!\left(\operatorname{clip}\!\left(\frac{\mathbf{v}_{\text{trunk}}\cdot \hat{\mathbf{y}}}{\|\mathbf{v}_{\text{trunk}}\|+10^{-8}},-1,1\right)\right)\frac{180}{\pi}$$

### 2.3 Unified Compact Physics-Driven Risk Score (0–100)

Each physical factor is normalized by its safety limit and combined via convex biomechanical priority weights ($\sum w_i = 1.00$), with trunk angle gated by $\mathbb{I}(m > 0.1)$ so unloaded bending does not trigger false heavy-lift alarms:

$$\text{Risk}(t) = 100 \cdot \operatorname{clip}\!\left(0.10\frac{m}{23} + F_{\text{dyn}}\!\left[\frac{0.25}{23g} + \frac{0.30\,r}{150} + \frac{0.10\,v_{\text{up}}}{250} + \frac{0.10}{15000\,A_{\text{palm}}}\right] + 0.15\frac{\theta_{\text{trunk}}}{60}\,\mathbb{I}(m > 0.1),\, 0,\, 1\right)$$

| Term | Weight ($w_i$) | Threshold | Operational Band Rule |
| :--- | :---: | :---: | :--- |
| Lumbar Torque ($\tau_{\text{dyn}}$) | **0.30** | $150\text{ N}\cdot\text{m}$ | **`Safe`**: $\text{Risk}(t) < 35.0$ |
| Dynamic Force ($F_{\text{dyn}}$) | **0.25** | $225.63\text{ N}$ ($23g$) | **`Warning`**: $35.0 \le \text{Risk}(t) < 65.0$ |
| Trunk Inclination ($\theta_{\text{trunk}}$) | **0.15** | $60^\circ$ (gated) | **`High Risk`**: $\text{Risk}(t) \ge 65.0$ |
| Static Mass ($m$) | **0.10** | $23\text{ kg}$ (NIOSH LC) | |
| Concentric Lift Power ($P_{\text{mech}}$) | **0.10** | $250\text{ W}$ | |
| Two-Hand Palm Pressure ($P_{\text{palm}}$) | **0.10** | $15\text{ kPa}$ ($15,000\text{ Pa}$) | |

### 2.4 Revised NIOSH Lifting Equation (RNLE) & REBA Adjustments

Alongside the physics score, the system computes classical occupational ergonomics:
- **Recommended Weight Limit**: $\text{RWL} = 23 \cdot HM \cdot VM \cdot DM \cdot AM \cdot FM \cdot CM$, where $HM = \min(1, 25/H)$, $VM = \max(0, 1 - 0.003|V - 75|)$, $AM = \max(0, 1 - 0.0032\,\theta_{\text{twist}})$, frequency multiplier $FM$ is derived from lifts/min, and coupling multiplier $CM \in \{1.00\text{ Good}, 0.95\text{ Fair}, 0.90\text{ Poor}\}$.
- **Lifting Index**: $\text{LI} = m / \text{RWL}$ (triggers Warning at $\text{LI} > 1.0$, High Risk at $\text{LI} > 1.5$, or stoop posture violation $\theta_{\text{trunk}} > 45^\circ$ with $\theta_{\text{knee}} < 30^\circ$ under load $\ge 5\text{ kg}$).
- **REBA Load & Shock Penalties**: adds $+1$ ($5\text{–}10\text{ kg}$) or $+2$ ($>10\text{ kg}$) plus $+1$ shock penalty when wrist speed exceeds $1.5\text{ m/s}$ under load.

### 2.5 Autonomous Vision Object Weight Estimation (`Auto-Detect Vision ρ·V`)

Implemented in [`frontend/src/utils/visionWeight.js`](frontend/src/utils/visionWeight.js) without predefined weights during live webcam tracking:

1. **Metric Pixel-to-Meter Calibration ($s_{\text{m/px}}$):** Compares 3D world distances vs. 2D image pixel distances across visible shoulder (`11–12`), upper-arm (`11–13`, `12–14`), and torso (`11–23`, `12–24`) baselines using a causally smoothed median ($\alpha = 0.25$, clamped to $[3.5\times 10^{-4}, 8.5\times 10^{-3}]\text{ m/px}$).
2. **Path A — Semantic `ObjectDetector` (`efficientdet_lite0.tflite` int8):** Detects objects near wrists/index fingers `[15, 16, 19, 20]`, looks up class-specific bulk density $\rho$ (e.g., `bottle`: $950\text{ kg/m}^3$, `backpack`: $320\text{ kg/m}^3$, `suitcase`: $380\text{ kg/m}^3$, `book`: $750\text{ kg/m}^3$, `laptop`: $980\text{ kg/m}^3$, `cell phone`: $1100\text{ kg/m}^3$) and depth ratio $r_{\text{depth}}$, then evaluates $m = \rho \cdot L \cdot W \cdot H$.
3. **Path B — Inter-Wrist ROI Contour Fallback:** For plain unlabeled cardboard cartons/parcels not in COCO-80, bilateral wrist span ($0.12\text{ m} \le \|\mathbf{p}_{\text{l\_wr}} - \mathbf{p}_{\text{r\_wr}}\| \le 0.78\text{ m}$) defines container width $W_{\text{box}}$ while a $48\times 48$ vertical spatial edge-gradient scan measures vertical parcel height $H_{\text{box}}$ and rejects low-texture background air ($0.00\text{ kg}$ baseline when empty-handed).
4. **Causal Span Stabilization:** Blends instantaneous $\hat{m}_{\text{inst}}(t)$ with the running holding-span mean and clears back to $0.00\text{ kg}$ after 5 ungrasped frames.

### 2.6 Stage 1–4 Multi-Camera CCTV Preprocessing Pipeline

Implemented in [`ErgoLift_Showcase/cctv_pipeline.py`](ErgoLift_Showcase/cctv_pipeline.py) processing `samples/raw_cctv_worker_pose_data.csv` (`2,524` raw frames across `VID_01`–`VID_06`, workers `W01`–`W04`, cameras `CAM_01`–`CAM_03`, mixed `25`/`30 FPS`):
- **Stage 1 (Audit):** Flags `26` failed-pose NaN rows, `91` occluded raw frames ($\text{vis} < 0.50$ in `VID_06`), and `2` dropped-frame gaps ($\Delta t > 0.30\text{ s}$ in `VID_03` & `VID_06`).
- **Stage 2 (Clean & Resample):** Drops NaN rows, splits across $>0.30\text{ s}$ gaps into `8` continuous spans, resamples uniformly to **`10 Hz`** (`891` frames), applies Savitzky–Golay denoising ($\text{win}=7, \text{poly}=2$), enforces the 10-joint essential visibility gate (`861` valid / `30` occluded suppressed frames), and mid-hip root-centers all 15 joints (`0` remaining NaNs).
- **Stages 3–4:** Extracts biomechanics, RNLE, REBA adjustments, Part II physics channels, and ST-GCN evaluations.

### 2.7 Deep Learning Models (ST-GCN v4, v5, and `CausalPhysicsSTGCN`)

| Checkpoint | Schema & Channels | Temporal Context | Training / Test Split | Role |
| :--- | :--- | :--- | :--- | :--- |
| [`ergolift_physics_stgcn.pt`](ErgoLift_Showcase/model/ergolift_physics_stgcn.pt) | 15 joints $\times$ 6 ch + **8 physics features** ($m, F_{\text{dyn}}, m_{\text{eff}}, r, \tau_{\text{dyn}}, P_{\text{mech}}, P_{\text{palm}}, \theta_{\text{trunk}}$) | Strictly causal (`kernel_t=5`, left-pad `4`, zero lookahead) | `W01–W03` Train / Unseen `W04` Test | Predicts Compact Risk Band (`Safe`/`Warning`/`High Risk`) + Score (`0–100`) |
| [`ergolift_weight_v5.pt`](ErgoLift_Showcase/model/ergolift_weight_v5.pt) | 15 joints $\times$ 6 ch + 8 bio/load features | Causal 8-frame sliding window | `W01–W03` Train / Unseen `W04` Test | Weight-aware NIOSH Risk Band & Lifting Index ($\text{LI}$) regression |
| [`attention_stgcn_v4.pt`](ErgoLift_Showcase/model/attention_stgcn_v4.pt) | 25 Kinect joints $\times$ 6 ch + engineered kinematics | Overlapping 32-frame windows | UW-IOM subject split (Test: `P06, P09, P17, P18`) | Historical UW-IOM REBA (`1–15`) & Low/Medium band prediction |

---

## 3. Key Features

- **Dual Operation Modes:**
  - **CCTV Replay Mode:** Inspect `VID_01`–`VID_06` (15-joint CCTV), `P06`/`P09`/`P17`/`P18` (25-joint UW-IOM Kinect), `ap_0016`/`gd_0023` (33-joint SAFELIFT RGB + MP4 video), or upload custom `.npz` / `.mp4` / `.mov` / `.avi` / `.webm` clips (up to 100 MB / 3 min).
  - **Live Webcam Mode:** Real-time browser MediaPipe 15-joint tracking + `ObjectDetector` (`Auto-Detect Vision ρ·V`), live PyTorch backend inference over `/api/live-infer`, and occlusion safety gating.
- **Three Load Specification Modes:**
  - **Auto-Detect (Vision ρ·V):** Default in Live Webcam; automatically measures held object/box dimensions and computes $m = \rho V$ with zero predefined weight.
  - **Density × Volume (ρ·L·W·H):** Choose SKU material presets (`Cardboard 250`, `Plastic 400`, `Dense Crate 600`, `Metal 1200`) or edit $\rho, L, W, H$ manually.
  - **Direct Mass (m):** Instant preset pills (`0`–`25 kg`) + optional **`Weight Only on Lift`** gating (keeps load at `0 kg` while upright/`Idle`, activates load when lifting).
- **On-Stage Biomechanical Overlays:** Draws L5/S1 hip-to-wrist lever arm caliper ($r$), dynamic lifting force arrow ($F_{\text{dyn}}$), detected object bounding box with live $m(t)$, and `IDLE` vs. `LIFTING <m> kg` status badge.
- **3-Channel Synchronized Timeline & Tabbed Telemetry:** Switch chart signals between `Compact Risk (0–100)`, `Torque & Eff. Mass`, and `NIOSH & ST-GCN`, and inspect **Factors 1–5 (SI threshold bars)**, **Score Effect (live Eq. 16 6-term breakdown)**, **NIOSH/AI models**, alert feed, and **CSV timeline export**.
- **Works With or Without Running Python Server:** Automatically falls back to bundled static inference assets in `frontend/public/offline/` when the Python backend is offline.

---

## 4. Prerequisites & Installation

- **OS:** Windows 10/11 (PowerShell)
- **Python:** **Python 3.11** (required for pre-installed PyTorch CPU environment, or Python 3.10–3.12 with `ErgoLift_Showcase/requirements.txt`)
- **Node.js:** Node 18+ & `npm` (only required if rebuilding/modifying the React frontend or running the Vite dev server)

### Install Dependencies (First-Time Only)

```powershell
# 1. Python dependencies (using py -3.11 or a venv)
cd C:\Users\ashut\Downloads\ErgoLift_Web_Showcase\ErgoLift_Showcase
py -3.11 -m pip install -r requirements.txt
py -3.11 -m pip install pandas scipy   # needed for cctv_pipeline.py raw CSV processing

# (Optional) Only if uploading raw .mp4/.mov/.avi/.webm videos for pose extraction:
py -3.11 -m pip install -r requirements-video.txt

# 2. Frontend dependencies (only needed for frontend dev / rebuild)
cd ..\frontend
npm install
```

---

## 5. How to Run

### Option A — Full Production App (Single Command Recommended)

Serves both the **PyTorch inference API** and the **built React interface** from `http://127.0.0.1:8000`:

```powershell
cd C:\Users\ashut\Downloads\ErgoLift_Web_Showcase
py -3.11 ErgoLift_Showcase\app.py
```

Open **`http://127.0.0.1:8000`** in Chrome or Edge.  
*(Optional custom port: `py -3.11 ErgoLift_Showcase\app.py 8080`.)*

### Option B — Live React Development Mode (Two Terminals)

Use this when editing React components in `frontend/src`:

- **Terminal 1 (PyTorch API Backend on port 8000):**
  ```powershell
  cd C:\Users\ashut\Downloads\ErgoLift_Web_Showcase\ErgoLift_Showcase
  py -3.11 app.py
  ```
- **Terminal 2 (Vite Hot-Reload UI on port 5173, proxying `/api` to port 8000):**
  ```powershell
  cd C:\Users\ashut\Downloads\ErgoLift_Web_Showcase\frontend
  npm run dev
  ```

Open **`http://localhost:5173`** in your browser.

### Rebuilding & Syncing Frontend Static Assets

After editing React code in `frontend/src`, update `ErgoLift_Showcase/static/` so Option A serves the latest build:

```powershell
cd C:\Users\ashut\Downloads\ErgoLift_Web_Showcase\frontend
npm run build
Remove-Item -Path "..\ErgoLift_Showcase\static\assets\*" -Force -ErrorAction SilentlyContinue
Copy-Item -Path "dist\*" -Destination "..\ErgoLift_Showcase\static\" -Recurse -Force
```

---

## 6. How to Test & Verify Everything

Run all commands below from `C:\Users\ashut\Downloads\ErgoLift_Web_Showcase`:

### 6.1 Verify Stage 1–4 Raw CSV Preprocessing & Physics Tables

```powershell
py -3.11 ErgoLift_Showcase\cctv_pipeline.py
```
Expected summary output:
- `raw_frames_total`: `2524`, `nan_rows_total`: `26`, `occluded_rows_total`: `91`, `gaps_total`: `2`
- `stage2`: `8` continuous spans, `891` 10 Hz frames (`861` valid, `30` occluded, `0` remaining NaNs)
- Updates `ErgoLift_Showcase/model/raw_cctv_audit.json` and `frontend/public/offline/raw_cctv_audit.json`.

### 6.2 Re-Train & Verify `CausalPhysicsSTGCN` on Unseen Worker `W04`

```powershell
py -3.11 ErgoLift_Showcase\train_physics_stgcn.py
```
Expected output:
- Trains strictly causally on `W01–W03` and evaluates on unseen `W04` (`761` valid frames)
- Reports accuracy **`99.87%`**, observed Macro-F1 **`0.9974`**, and Compact Risk Score MAE **`5.20 / 100`**.

### 6.3 End-to-End HTTP Backend & Inference Smoke Test

Starts a temporary server on port `8124`, tests all GET/POST endpoints, density overrides, and terminates cleanly:

```powershell
py -3.11 -c "
import subprocess, time, urllib.request, json, sys, numpy as np
proc = subprocess.Popen([sys.executable, 'ErgoLift_Showcase/app.py', '8124'])
try:
    for _ in range(30):
        try:
            if urllib.request.urlopen('http://127.0.0.1:8124/api/samples', timeout=2).status == 200:
                break
        except Exception:
            time.sleep(0.4)
    for p in ['/', '/api/metrics', '/api/v5-stats', '/api/physics-stats', '/api/raw-audit', '/models/efficientdet_lite0.tflite']:
        assert urllib.request.urlopen(f'http://127.0.0.1:8124{p}', timeout=5).status == 200, p
    d = json.loads(urllib.request.urlopen('http://127.0.0.1:8124/api/sample?id=VID_02&rho=600&L=0.4&W=0.3&H=0.25', timeout=5).read())
    assert abs(d['weight_kg'] - 18.0) < 0.05 and 'physics_series' in d
    w = np.zeros((10, 33, 3)).tolist(); vis = np.ones((10, 33)).tolist(); ts = [i * 0.1 + 1.0 for i in range(10)]
    req = urllib.request.Request('http://127.0.0.1:8124/api/live-infer', data=json.dumps({'timestamps_s': ts, 'world_landmarks': w, 'visibility': vis, 'weight_kg': 15.0, 'strict_full_body': True}).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    out = json.loads(urllib.request.urlopen(req, timeout=5).read())
    assert out['eligible'] and out['physics']['eligible']
    print('ALL API & INFERENCE CHECKS PASSED | Sample Live Physics Score:', out['physics']['score'], '| AI Band:', out['physics']['ai_band'])
finally:
    proc.terminate(); proc.wait(timeout=5)
"
```

### 6.4 Verify Browser Auto-Detect Vision Estimator (`visionWeight.js`)

```powershell
node --input-type=module -e "
import { createVisionWeightTracker, updateVisionWeightEstimate } from './frontend/src/utils/visionWeight.js';
const t = createVisionWeightTracker();
const lm2d = Array.from({length: 33}, () => ({ x: 0.5, y: 0.5, visibility: 0.98 }));
lm2d[11]={x:0.35,y:0.35,visibility:0.98}; lm2d[12]={x:0.65,y:0.35,visibility:0.98};
lm2d[15]={x:0.44,y:0.62,visibility:0.98}; lm2d[16]={x:0.56,y:0.62,visibility:0.98};
const lm3d = Array.from({length: 33}, () => ({ x: 0, y: 0, z: 0 }));
lm3d[11]={x:-0.20,y:-0.50,z:0}; lm3d[12]={x:0.20,y:-0.50,z:0};
const res = updateVisionWeightEstimate(t, {
  videoEl: { videoWidth: 640, videoHeight: 480 }, lm2d, lm3d,
  detections: [{ categories: [{ categoryName: 'backpack', score: 0.82 }], boundingBox: { originX: 230, originY: 185, width: 150, height: 195 } }],
  isHoldingGesture: true
});
console.log(res.label, '| dims:', [res.L.toFixed(2), res.W.toFixed(2), res.H.toFixed(2)], '| mass:', res.massKg.toFixed(2), 'kg');
"
```

### 6.5 Interactive Live Webcam Verification Checklist
1. Open **`http://127.0.0.1:8000`** (or **`http://localhost:5173`**) $\rightarrow$ click **Live Webcam** $\rightarrow$ **Start Camera**.
2. Confirm load mode is **Auto-Detect (Vision ρ·V)** and telemetry shows **`SCANNING · 0.00 kg`** when empty-handed.
3. Uncheck **Strict Full-Body (Vis ≥ 0.5)** if testing seated at a laptop desk, or step back $2\text{–}3\text{ m}$ with full body visible and leave it checked.
4. Hold up an everyday object (e.g., water bottle, smartphone, book, backpack, or two-handed parcel): confirm bounding box, estimated volume $V$, density $\rho$, mass $m(t)$, and cascading updates to $F_{\text{dyn}}$, $\tau_{\text{dyn}}$, `Compact Risk(t)`, and alerts.

---

## 7. HTTP API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/samples` | Lists available replay clips (`VID_01`–`VID_06`, `P06/P09/P17/P18`, `ap_0016`, `gd_0023`) |
| `GET` | `/api/sample?id=VID_02&weight_kg=15&lpm=2&grip=0.95` | Runs ST-GCN + NIOSH + Physics inference; accepts optional `rho`, `L`, `W`, `H` overrides |
| `GET` | `/api/metrics` | Returns historical UW-IOM `AttentionPaperSTGCN` validation/test benchmark JSON |
| `GET` | `/api/v5-stats` | Returns `WeightAwareSTGCNV5` training normalization stats |
| `GET` | `/api/physics-stats` | Returns `CausalPhysicsSTGCN` training normalizers & held-out `W04` evaluation metrics |
| `GET` | `/api/raw-audit` | Returns Stage 1–4 dataset audit and Table 2–5 physics verification across `VID_01`–`VID_06` |
| `GET` | `/api/results-csv` | Returns benchmark model comparison rows from `model/risk_results.csv` |
| `POST` | `/api/live-infer` | Accepts 2–128 live MediaPipe 3D frames (`timestamps_s`, `world_landmarks`, `visibility`, `weight_kg`, `strict_full_body`) and returns `v4`, `v5`, and `physics` outputs |
| `POST` | `/api/upload?name=...&experimental=0\|1` | Accepts `.npz` (Kinect/MediaPipe) or video uploads (`.mp4/.mov/.avi/.webm`, max 100 MB) |

---

## 8. Measured Benchmark Results

- **Raw CCTV Preprocessing (`raw_cctv_worker_pose_data.csv`):** `2,524` raw frames $\rightarrow$ `26` NaN rows dropped $\rightarrow$ `8` continuous spans across `2` gaps $\rightarrow$ `891` `10 Hz` frames (`861` valid, `30` occluded suppressed).
- **`CausalPhysicsSTGCN` Held-Out Unseen Worker (`W04`, `761` valid frames):**
  - Risk Band Accuracy: **`99.87%`** (`646/646` `Safe`, `114/115` `Warning`; `0` ground-truth `High Risk` frames present in `W04`)
  - Observed-Class Macro-F1: **`0.9974`**
  - Compact Risk Score MAE: **`5.20 / 100`**
- **Auto-Detect Vision (`visionWeight.js` + `physics.js`) Controlled Scaling:**
  - `Empty Hands` $\rightarrow$ `0.00 kg`, Score `0.0` (`Safe`)
  - `Handheld Device (cell phone)` $\rightarrow$ `0.39 kg` (`0.77 kg` close-range live webcam capture), Score `2.2` (`Safe`)
  - `Filled Bottle` ($a_y=1.2\text{ m/s}^2$) $\rightarrow$ `1.81 kg`, Score `8.7` (`Safe`)
  - `Loaded Backpack` ($a_y=3.8$, $\theta=28^\circ$) $\rightarrow$ `8.35 kg`, $\tau_{\text{dyn}} = 51.1\text{ N}\cdot\text{m}$, Score `41.5` (`Warning`)
  - `Heavy Suitcase` ($a_y=4.5$, $r=0.55$, $\theta=48^\circ$) $\rightarrow$ `13.17 kg`, $\tau_{\text{dyn}} = 103.7\text{ N}\cdot\text{m}$, Score `72.7` (`High Risk`)
- **Historical UW-IOM (`AttentionPaperSTGCN` v4):** Held-out Kinect accuracy **`69.66%`**, REBA MAE **`0.6407`**, 3-band macro F1 **`0.4597`** across `7,198` frames (`P06, P09, P17, P18`).

---

## 9. Research Boundaries & Limitations

- Designed as a local research & engineering instrumentation prototype (binds strictly to `127.0.0.1` with no cloud upload). Not certified for clinical diagnosis or OSHA statutory compliance.
- Monocular `Auto-Detect Vision` estimates thickness $L$ from semantic object aspect ratios or bilateral wrist span rather than true metric depth sensors; transparent or unusually hollow objects with atypical density relative to their outer bounding volume can over/underestimate true mass unless overridden via `Density × Volume` or `Direct Mass`.
- Held-out `W04` evaluation (`VID_05`, `VID_06`) contains `Safe` and `Warning` samples only; unseen `High Risk` neural generalization awaits heavier multi-worker factory test recordings.

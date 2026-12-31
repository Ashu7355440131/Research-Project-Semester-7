# ErgoLift — ST-GCN ergonomic-risk web showcase

Local Python backend + responsive HTML/CSS/JavaScript dashboard. **No retraining is needed.** The checkpoint is the exact `stgcn/attention_stgcn_v4.pt` from your uploaded Colab results ZIP (epoch 7). The default demo runs real inference on a held-out UW-IOM recording; the browser shows the animated skeleton, risk timeline, estimated angles, recorded REBA labels, and your measured training results.

## Windows / VS Code

Extract this ZIP. Open a terminal in `ErgoLift_Showcase` (the folder containing `app.py`). Use Python 3.10–3.12 for broad package compatibility.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If you use CMD instead of PowerShell, activate with `.venv\Scripts\activate.bat`. If PowerShell blocks script execution, use CMD or run `.venv\Scripts\python.exe` directly. If `py -3.12` is not installed, use an available compatible Python installation.

Open **http://127.0.0.1:8000**. To stop, press Ctrl+C. No Node.js or npm is required. If port 8000 is in use, run `python app.py 8080` and open port 8080 instead. The model runs on CPU; GPU is not necessary for the demo.

## Demo options

* **Kinect:** select P06, P09, P17 or P18. Each sample contains the longest labeled continuous span from that held-out participant with original coordinates and published targets. Inference uses the exact model architecture, saved training-only normalizer, 10 Hz resampling, root centering, velocity/biomechanical features and overlapping 32-frame windows. The model does not receive the reference labels. Press Play, scrub through the timeline, or export CSV.
* **SAFELIFT:** select regular/oblique RGB examples. Included videos and actual MediaPipe pose archives work offline without installing MediaPipe. The app shows visible landmarks and estimated joint angles. The optional experimental preview uses a provisional 33-to-25 joint map; it suppresses risk outputs when required landmarks have visibility below 0.5 or when fewer than two resampled frames are available. Both example videos have substantial occlusion, so they can legitimately return no risk estimates.
* **Upload a Kinect NPZ:** must contain `skeleton_xyz_m` of shape `(F,25,3)` and `timestamps_s` of shape `(F,)`, in metres and seconds using the same assumed Kinect-v2 order and camera coordinates as training. Optional `reba` is only for display, never model input. Do not upload the rotation-only Kinect dataset as XYZ.
* **Upload a MediaPipe NPZ:** `timestamps_s`, `pose_normalized`, `pose_world_estimated`, `visibility` from the Colab extractor.
* **Upload a new RGB video:** before launching, install `pip install -r requirements-video.txt`. At first video upload the app downloads the official MediaPipe Pose Landmarker Lite task model over HTTPS. This requires internet access. MP4 (H.264) recommended for browser playback, max 100 MB and 3 minutes. Other accepted video containers may decode in OpenCV but not play in every browser. No uploads are sent to an external server; processing occurs locally. The model asset download is the only network request made by the application itself. Bundled demos need no asset download.

## Measured model results

Historical held-out UW-IOM risk accuracy **69.6582%**, MAE **0.64073**, macro F1 (3 bands) **0.45974**, 7,198 evaluated frames. These are from the uploaded experiment, not new RGB results. See `model/metrics.json`. The risk head predicts Low or Medium. Published targets cover REBA 1–7 only and are constant within participant/activity groups. The reported test set has been examined in earlier iterations.

## Limitations / research boundary

- This is a demonstration, not a validated occupational safety system. No safe/unsafe certification, maximum lifting capacity, injury probability or recommended weight limit is predicted.
- Object mass can be entered as display/export metadata only; it does not affect model predictions.
- RGB coordinates differ from Kinect. The optional bridge is uncalibrated, approximate, and not independently validated. Geometry and visibility are estimates, not expert annotations. The app does not invent full REBA inputs. Scores are deliberately withheld when visibility is insufficient. Even fully visible RGB frames do not have validated risk predictions.
- Additional Kinect rotations and SAFELIFT do not have verified compatible REBA labels; no unified model has been trained on those data.
- The original V4 model uses non-causal temporal context; the demo is offline clip analysis, not real-time safety monitoring.
- The dashboard is a local prototype only, not designed for public deployment. Keep the server bound to loopback. Do not load untrusted PyTorch checkpoints.

## Files

`app.py` local HTTP backend, `inference.py` exact model inference + separate RGB adapter, `uw_stgcn/` original architecture sources, `model/` your checkpoint and measured metrics/plots, `samples/` actual held-out sample skeletons and two RGB clips with extracted poses, `static/` web UI. `reference/` original extractor for reference only. No full training data is needed to launch.

Research basis: Yan et al. (AAAI 2018) ST-GCN; Parsa & Banerjee (WACV 2021) MTL-ERA and published UW-IOM REBA scores; SAFELIFT video dataset. This is an adaptation, not an exact paper reproduction. Dataset redistribution/use remains subject to original dataset terms; bundled samples are for your local research demonstration.

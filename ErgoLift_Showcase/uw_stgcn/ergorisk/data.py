"""UW-IOM Kinect skeletons + published frame-wise REBA targets.

All source archives remain read-only. REBA scores MUST be aligned by label_line_idx,
not by the ordinal position of a labeled skeleton frame.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import json
import zipfile

import numpy as np
import requests

PIDS = [f"P{i:02d}" for i in range(1, 21)]
TRAIN = ["P01", "P02", "P03", "P04", "P05", "P07", "P10", "P11", "P12", "P13", "P16", "P19"]
VAL = ["P08", "P14", "P15", "P20"]
TEST = ["P06", "P09", "P17", "P18"]
SPLITS = {"train": TRAIN, "val": VAL, "test": TEST}

# Confirmed by direct inspection of the public MTL-ERA repository on 2026-11-22.
# In particular, P08 has 1,783 REBA lines but only 1,756 labeled skeleton frames.
EXPECTED_REBA_LENGTHS = [1424, 1446, 1105, 1756, 1381, 1637, 1328, 1783, 1459, 1754,
                         2291, 2234, 1481, 2069, 1546, 2382, 1791, 1531, 1842, 1351]

REBA_BASE = ("https://raw.githubusercontent.com/BehnooshParsa/MTL-ERA/"
             "master/Data/UW/RebaScoreFrameWise")
EDGES = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]


def check_splits():
    for i, a in enumerate(SPLITS):
        for b in list(SPLITS)[i + 1:]:
            assert not (set(SPLITS[a]) & set(SPLITS[b])), (a, b)
    assert set(TRAIN + VAL + TEST) == set(PIDS)


def fetch_reba_scores(dest: str | Path) -> Path:
    """Only downloads genuine research REBA scores; never synthesizes labels."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for pid, expected in zip(PIDS, EXPECTED_REBA_LENGTHS):
        path = dest / f"{pid[1:]}.txt"
        if path.is_file():
            values = np.atleast_1d(np.loadtxt(path, dtype=np.float64))
            if len(values) != expected:
                raise ValueError(f"Existing {path}: {len(values)} lines, expected {expected}")
            continue
        url = f"{REBA_BASE}/{pid[1:]}.txt"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        values = np.atleast_1d(np.loadtxt(BytesIO(response.content), dtype=np.float64))
        if len(values) != expected or not np.isfinite(values).all() or not np.all((1 <= values) & (values <= 15)):
            raise ValueError(f"REBA download for {pid} failed validation; refusing to use it")
        # Save only after successful validation.
        path.write_bytes(response.content)
    return dest


def load_npz_from_archive(archive: str | Path):
    """Read NPZ directly from the ZIP; do not extract, modify, or write originals."""
    archive = Path(archive)
    if not archive.exists():
        raise FileNotFoundError(f"Dataset ZIP not found: {archive}")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        for pid in PIDS:
            hits = [n for n in names if Path(n).name == pid + ".npz" and not n.startswith("__MACOSX")]
            if len(hits) != 1:
                raise ValueError(f"Expected exactly one {pid}.npz in ZIP, found {len(hits)}")
            with np.load(BytesIO(zf.read(hits[0])), allow_pickle=False) as f:
                required = {"skeleton_xyz_m", "timestamps_s", "label_id", "label_line_idx", "video_frame_idx"}
                if not required.issubset(f.files):
                    raise ValueError(f"{pid}: missing keys {required - set(f.files)}")
                arrays = {k: f[k].copy() for k in required}
            yield pid, arrays


def load_subjects(archive: str | Path, scores_dir: str | Path, print_audit: bool = True):
    score_dir = Path(scores_dir)
    subjects = {}
    audit = []
    for pid, obj in load_npz_from_archive(archive):
        score_path = score_dir / f"{pid[1:]}.txt"
        if not score_path.is_file():
            raise FileNotFoundError(f"Missing genuine REBA labels: {score_path}. Run --stage download first.")
        scores = np.atleast_1d(np.loadtxt(score_path, dtype=np.float64))
        expected = EXPECTED_REBA_LENGTHS[int(pid[1:]) - 1]
        if len(scores) != expected or not np.isfinite(scores).all() or np.min(scores) < 1 or np.max(scores) > 15:
            raise ValueError(f"{pid}: invalid score file length or values; expected {expected}, got {len(scores)}")
        xyz = np.asarray(obj["skeleton_xyz_m"], dtype=np.float32)
        t = np.asarray(obj["timestamps_s"], dtype=np.float64)
        class_id = np.asarray(obj["label_id"], dtype=np.int32)
        idx = np.asarray(obj["label_line_idx"], dtype=np.int32)
        video_idx = np.asarray(obj["video_frame_idx"], dtype=np.int32)
        f = len(t)
        if xyz.shape != (f, 25, 3) or class_id.shape != (f,) or idx.shape != (f,):
            raise ValueError(f"{pid}: unexpected array shape")
        if not (np.isfinite(xyz).all() and np.isfinite(t).all() and (np.diff(t) > 0).all()):
            raise ValueError(f"{pid}: invalid coordinates/timestamps")
        valid = class_id >= 0
        if (idx[valid] < 0).any() or (idx[valid] >= len(scores)).any():
            raise ValueError(f"{pid}: label_line_idx exceeds score lines; inspect alignment manually")
        if (idx[~valid] >= 0).any():
            # Some archives may have a valid label-line index with no class: do not assume safe alignment.
            raise ValueError(f"{pid}: unlabeled frames have nonnegative label_line_idx")
        if len(np.unique(idx[valid])) != valid.sum():
            raise ValueError(f"{pid}: duplicate label_line_idx among labeled frames")
        if (np.diff(idx[valid]) <= 0).any():
            raise ValueError(f"{pid}: non-increasing label_line_idx")
        target = np.full(f, np.nan, dtype=np.float32)
        target[valid] = scores[idx[valid]].astype(np.float32)
        subjects[pid] = {"xyz": xyz, "timestamps": t, "labels": class_id,
                         "label_line_idx": idx, "video_frame_idx": video_idx,
                         "valid": valid, "reba": target}
        skipped_lines = len(scores) - len(np.unique(idx[valid]))
        audit.append({"pid": pid, "raw_frames": f, "labeled_frames": int(valid.sum()),
                      "reba_file_lines": len(scores), "unused_reba_lines": int(skipped_lines),
                      "score_min": float(np.min(target[valid])), "score_max": float(np.max(target[valid])),
                      "gaps_over_0_3s": int(np.sum(np.diff(t) > .3))})
    if len(subjects) != 20:
        raise ValueError(f"Expected 20 participants, found {len(subjects)}")
    if sum(x["raw_frames"] for x in audit) != 34923 or sum(x["labeled_frames"] for x in audit) != 33564:
        raise ValueError("Frame totals differ from corrected dataset audit; inspect the ZIP")
    if print_audit:
        print("Genuine frame-wise REBA target audit (no activity->risk mapping)")
        for row in audit:
            print(row)
        all_scores = np.concatenate([s["reba"][s["valid"]] for s in subjects.values()])
        print("Total aligned targets", len(all_scores), "range", np.min(all_scores), np.max(all_scores))
        print("Observed risk-score counts", dict(sorted(Counter(all_scores.astype(int)).items())))
        if np.max(all_scores) < 8:
            print("LIMITATION: no ground-truth REBA >=8; cannot validate High/Very-High risk predictions")
    return subjects, audit


def continuous_spans(subjects, gap_s: float = .30):
    """Break at missing risk labels and time gaps, NOT at activity changes.

    Activity transitions can be important risk transitions; don't force label purity
    because the supervised target is REBA, not the 17 activity class IDs.
    """
    spans = []
    for pid, s in subjects.items():
        good = s["valid"]
        t = s["timestamps"]
        start = None
        count = 0
        for i in range(len(t)):
            broken = i == 0 or not good[i-1] or (t[i] - t[i-1] > gap_s)
            if start is not None and (not good[i] or broken):
                spans.append({"pid": pid, "span_id": f"{pid}_span{count:03d}",
                              "xyz": s["xyz"][start:i], "time": t[start:i],
                              "reba": s["reba"][start:i],
                              "source_frame_idx": np.arange(start, i, dtype=np.int32),
                              "activity": s["labels"][start:i]})
                count += 1
                start = None
            if good[i] and start is None:
                start = i
        if start is not None:
            i = len(t)
            spans.append({"pid": pid, "span_id": f"{pid}_span{count:03d}",
                          "xyz": s["xyz"][start:i], "time": t[start:i],
                          "reba": s["reba"][start:i],
                          "source_frame_idx": np.arange(start, i, dtype=np.int32),
                          "activity": s["labels"][start:i]})
    assert sum(len(x["reba"]) for x in spans) == sum(int(s["valid"].sum()) for s in subjects.values())
    assert all(len(x["reba"]) > 0 and np.isfinite(x["reba"]).all() for x in spans)
    assert all(not (np.diff(x["time"]) > gap_s + 1e-12).any() for x in spans)
    return spans


def resample_spans(spans, hz: int = 10):
    """Interpolate positions; assign REBA using nearest *observed* labeled sample.

    This creates a 10-Hz proxy target, not additional independently measured REBA labels.
    The label remains traceable to an original source frame. Never extrapolates.
    """
    out = []
    for s in spans:
        t = s["time"]
        if len(t) == 1:
            grid = t[:1].copy()
        else:
            count = 1 + int(np.floor((t[-1] - t[0]) * hz + 1e-9))
            grid = t[0] + np.arange(count, dtype=np.float64) / hz
            grid = grid[grid <= t[-1] + 1e-9]
            if len(grid) == 0:
                raise ValueError(f"Empty resampled span {s['span_id']}")
        if len(t) == 1:
            xyz = s["xyz"][:1].copy()
            nearest = np.zeros(1, dtype=np.int32)
        else:
            xyz = np.stack([np.interp(grid, t, s["xyz"][:, j, c])
                            for j in range(25) for c in range(3)], axis=1).reshape(-1, 25, 3).astype(np.float32)
            pos = np.searchsorted(t, grid, side="left")
            prev = np.clip(pos - 1, 0, len(t) - 1)
            nxt = np.clip(pos, 0, len(t) - 1)
            nearest = np.where(abs(t[prev] - grid) <= abs(t[nxt] - grid), prev, nxt)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Nonfinite interpolation in {s['span_id']}")
        centered = xyz - xyz[:, 0:1, :]
        if not np.allclose(centered[:, 0], 0, atol=1e-6):
            raise ValueError("Root centering failed")
        y = s["reba"][nearest].astype(np.float32)
        if len(grid) >= 2 and np.max(np.abs(np.diff(grid) - 1/hz)) > 1e-5:
            raise ValueError("Nonuniform resampling")
        out.append({"pid": s["pid"], "span_id": s["span_id"], "time": grid,
                    "x": centered.astype(np.float32), "y": y,
                    "source_frame_idx": s["source_frame_idx"][nearest],
                    "activity": s["activity"][nearest],
                    "n_raw": len(t)})
    assert len(spans) == len(out)
    return out


def fit_train_normalizer(streams):
    points = [s["x"].reshape(-1, 3) for s in streams if s["pid"] in TRAIN]
    z = np.concatenate(points, axis=0)
    mean = z.mean(axis=0).astype(np.float32)
    std = np.maximum(z.std(axis=0), 1e-5).astype(np.float32)
    return mean, std


def write_audit_json(path, audit, streams=None):
    output = {"reba_source": REBA_BASE, "participants": audit, "risk_target": "frame-wise REBA score"}
    if streams is not None:
        output["10hz_stream_count"] = len(streams)
        output["10hz_frame_count"] = int(sum(len(s["y"]) for s in streams))
        output["ineligible_span_count_lt2frames"] = sum(len(s["y"]) < 2 for s in streams)
        output["score_range"] = [float(min(float(s["y"].min()) for s in streams)),
                                 float(max(float(s["y"].max()) for s in streams))]
        output["split_risk_bands"] = {part: dict(Counter(reba_band(float(y)) for s in streams
                                    if s["pid"] in pids for y in s["y"])) for part, pids in SPLITS.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(output, indent=2))


def reba_band(score: float) -> str:
    """Standard REBA levels; applies to scores, not an individual's lifting capacity."""
    k = int(np.clip(np.rint(score), 1, 15))
    if k == 1: return "Negligible"
    if k <= 3: return "Low"
    if k <= 7: return "Medium"
    if k <= 10: return "High"
    return "Very high"

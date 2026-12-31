"""
Train Causal Physics-Informed ST-GCN (`ergolift_physics_stgcn.pt`, Section 1.9.2).

Architecture:
  - 15-joint anatomical adjacency A_NORM with learnable symmetric edge gating
  - 3 strictly causal ST-GCN blocks (kernel_t = 5, left-pad = k_t - 1 = 4, zero future lookahead)
  - Soft joint attention pooling fused with the 8 physics-derived features:
      [static_mass_kg, f_dyn_N, m_eff_kg, lever_arm_m, tau_dyn_Nm, p_mech_W, p_palm_kPa, trunk_deg]
  - Dual output heads:
      - risk_head (3 classes: Safe <35, Warning 35-65, High Risk >=65) via class-weighted CE
      - score_head (Compact Risk Score 0-100) via Smooth L1 regression
  - Participant-independent split: Train W01-W03, Held-out Unseen Test W04
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from torch.utils.data import DataLoader, Dataset

import cctv_pipeline as cp
import physics_engine as pe

BASE = Path(__file__).resolve().parent
JOINTS_15 = cp.JOINTS_15
BONES_15 = [
    [0, 1], [0, 2], [1, 2], [1, 3], [3, 5], [2, 4], [4, 6],
    [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [11, 13], [8, 10], [10, 12], [12, 14],
]

RISK_TO_IDX = {'Safe': 0, 'Warning': 1, 'High Risk': 2}
IDX_TO_RISK = {0: 'Safe', 1: 'Warning', 2: 'High Risk'}
TRAIN_WORKERS = ['W01', 'W02', 'W03']
TEST_WORKERS = ['W04']


def build_normalized_adjacency() -> np.ndarray:
    v = len(JOINTS_15)
    a = np.eye(v, dtype=np.float32)
    for i, j in BONES_15:
        a[i, j] = 1.0
        a[j, i] = 1.0
    deg = a.sum(axis=1, keepdims=True)
    return a / np.maximum(deg, 1e-6)


class CausalPhysicsSTGCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, a_init: np.ndarray, kernel_t: int = 5, dropout: float = 0.12):
        super().__init__()
        self.register_buffer('A', torch.tensor(a_init, dtype=torch.float32))
        self.edge_logits = nn.Parameter(torch.zeros_like(self.A))
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.kernel_t = kernel_t
        self.tconv = nn.Conv2d(out_ch, out_ch, kernel_size=(kernel_t, 1))
        self.norm = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e_sym = 0.5 * (self.edge_logits + self.edge_logits.T)
        a_adapt = self.A * (1.0 + 0.5 * torch.tanh(e_sym))
        h = torch.einsum('bctv,vw->bctw', x, a_adapt)
        h = self.proj(h)
        h = F.pad(h, (0, 0, self.kernel_t - 1, 0))
        h = self.tconv(h)
        h = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.gelu(self.drop(h) + self.res(x))


class CausalPhysicsSTGCN(nn.Module):
    def __init__(self, a_init: np.ndarray, phys_dim: int = 8, num_classes: int = 3):
        super().__init__()
        self.block1 = CausalPhysicsSTGCNBlock(6, 32, a_init)
        self.block2 = CausalPhysicsSTGCNBlock(32, 64, a_init)
        self.block3 = CausalPhysicsSTGCNBlock(64, 64, a_init)
        self.attn_fc = nn.Linear(64, 1)
        self.phys_skip = nn.Sequential(
            nn.Linear(phys_dim, 32),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(64 + 32, 64),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.risk_head = nn.Linear(64, num_classes)
        self.score_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor, phys: torch.Tensor):
        h = x.permute(0, 3, 1, 2)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        z = h.permute(0, 2, 3, 1)
        alpha = torch.softmax(self.attn_fc(z), dim=2)
        pooled = (alpha * z).sum(dim=2)
        p_emb = self.phys_skip(phys)
        fused = self.fusion(torch.cat([pooled, p_emb], dim=-1))
        score_pred = 100.0 * torch.sigmoid(self.score_head(fused).squeeze(-1))
        return self.risk_head(fused), score_pred


class WindowDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return [torch.from_numpy(arr) for arr in self.samples[idx]]


def prepare_dataframe():
    df_raw = pd.read_csv(cp.DEFAULT_CSV_PATH)
    df_clean = cp.preprocess_to_10hz(df_raw)

    all_rows = []
    for _, sp in df_clean.groupby('span_id', sort=True):
        sp = sp.sort_values('frame_10hz_idx').reset_index(drop=True)
        pts = np.stack([sp[[f'{j}_x', f'{j}_y', f'{j}_z']].to_numpy(dtype=np.float32) for j in JOINTS_15], axis=1)
        weights = sp['object_weight_kg'].to_numpy(dtype=np.float32)
        times = sp['timestamp_s'].to_numpy(dtype=np.float64)
        valid = sp['is_valid_frame'].to_numpy(dtype=bool)
        phys = pe.compute_physics_sequence(pts, weights, times_s=times, valid_mask=valid)
        for col_i, col_name in enumerate(pe.PHYSICS_FEATURE_NAMES):
            sp[col_name] = phys['features_8'][:, col_i]
        sp['compact_risk_score'] = phys['score'].astype(np.float32)
        sp['compact_risk_band'] = phys['band']
        all_rows.append(sp)
    return pd.concat(all_rows, ignore_index=True)


def build_windows(df_in, worker_list, pos_mu, pos_std, phys_mu, phys_std, win_len=32, stride=4):
    samples = []
    sub = df_in[df_in['worker_id'].isin(worker_list)]
    for _, sp in sub.groupby('span_id', sort=True):
        sp = sp.sort_values('frame_10hz_idx').reset_index(drop=True)
        t_len = len(sp)
        if t_len < win_len:
            continue
        pos = np.stack([sp[[f'{j}_x', f'{j}_y', f'{j}_z']].to_numpy(dtype=np.float32) for j in JOINTS_15], axis=1)
        pos_norm = (pos - pos_mu) / pos_std
        vel = np.zeros_like(pos)
        vel[1:] = np.tanh((pos[1:] - pos[:-1]) / (3.0 * cp.DT))
        vel[0] = vel[1]
        x_6ch = np.concatenate([pos_norm, vel], axis=-1).astype(np.float32)

        phys_arr = ((sp[pe.PHYSICS_FEATURE_NAMES].to_numpy(dtype=np.float32) - phys_mu) / phys_std).astype(np.float32)
        mask = sp['is_valid_frame'].to_numpy(dtype=np.bool_)
        y_cls = sp['compact_risk_band'].map(RISK_TO_IDX).fillna(-1).to_numpy(dtype=np.int64)
        y_score = sp['compact_risk_score'].to_numpy(dtype=np.float32)

        for start in range(0, t_len - win_len + 1, stride):
            end = start + win_len
            if not (mask[start:end] & (y_cls[start:end] >= 0)).any():
                continue
            samples.append((
                x_6ch[start:end],
                phys_arr[start:end],
                y_cls[start:end],
                y_score[start:end],
                mask[start:end],
            ))
    return samples


def train():
    torch.manual_seed(42)
    np.random.seed(42)
    df = prepare_dataframe()
    a_norm = build_normalized_adjacency()

    train_valid = df[df['worker_id'].isin(TRAIN_WORKERS) & df['is_valid_frame']]
    pos_train = np.stack([train_valid[[f'{j}_x', f'{j}_y', f'{j}_z']].to_numpy(dtype=np.float32) for j in JOINTS_15], axis=1)
    pos_mu = pos_train.mean(axis=(0, 1))
    pos_std = pos_train.std(axis=(0, 1)) + 1e-6
    phys_mu = train_valid[pe.PHYSICS_FEATURE_NAMES].to_numpy(dtype=np.float32).mean(axis=0)
    phys_std = train_valid[pe.PHYSICS_FEATURE_NAMES].to_numpy(dtype=np.float32).std(axis=0) + 1e-6

    train_samples = build_windows(df, TRAIN_WORKERS, pos_mu, pos_std, phys_mu, phys_std, win_len=32, stride=4)
    test_samples = build_windows(df, TEST_WORKERS, pos_mu, pos_std, phys_mu, phys_std, win_len=32, stride=8)

    train_loader = DataLoader(WindowDataset(train_samples), batch_size=16, shuffle=True)
    test_loader = DataLoader(WindowDataset(test_samples), batch_size=16, shuffle=False)

    model = CausalPhysicsSTGCN(a_norm, phys_dim=len(pe.PHYSICS_FEATURE_NAMES), num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)

    y_tr_all = train_valid['compact_risk_band'].map(RISK_TO_IDX).dropna().to_numpy(dtype=np.int64)
    counts = np.bincount(y_tr_all, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1.0), dtype=torch.float32)
    weights = weights / weights.mean()

    ce_fn = nn.CrossEntropyLoss(weight=weights)
    score_fn = nn.SmoothL1Loss(beta=2.0)

    ckpt_path = BASE / 'model' / 'ergolift_physics_stgcn.pt'
    best_loss = float('inf')

    for epoch in range(1, 81):
        model.train()
        total = 0.0
        for xb, pb, ycb, ysb, mb in train_loader:
            optimizer.zero_grad()
            logits, spred = model(xb, pb)
            valid = mb & (ycb >= 0)
            if valid.sum() == 0:
                continue
            loss = ce_fn(logits[valid], ycb[valid]) + 0.14 * score_fn(spred[valid], ysb[valid])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
        scheduler.step()
        avg = total / max(1, len(train_loader))
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
    model.eval()

    all_true, all_pred, score_errs = [], [], []
    with torch.inference_mode():
        for xb, pb, ycb, ysb, mb in test_loader:
            logits, spred = model(xb, pb)
            preds = logits.argmax(dim=-1).numpy()
            valid = mb.numpy() & (ycb.numpy() >= 0)
            all_true.extend(ycb.numpy()[valid].tolist())
            all_pred.extend(preds[valid].tolist())
            score_errs.extend(np.abs(spred.numpy()[valid] - ysb.numpy()[valid]).tolist())

    acc = float(accuracy_score(all_true, all_pred))
    f1 = float(f1_score(all_true, all_pred, average='macro', zero_division=0))
    mae = float(np.mean(score_errs))
    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2]).tolist()

    stats = {
        'model_name': 'CausalPhysicsSTGCN',
        'checkpoint': 'ergolift_physics_stgcn.pt',
        'causal_kernel_t': 5,
        'causal_left_pad': 4,
        'joints': JOINTS_15,
        'physics_cols': pe.PHYSICS_FEATURE_NAMES,
        'pos_mu': pos_mu.tolist(),
        'pos_std': pos_std.tolist(),
        'phys_mu': phys_mu.tolist(),
        'phys_std': phys_std.tolist(),
        'risk_labels': IDX_TO_RISK,
        'train_workers': TRAIN_WORKERS,
        'test_workers': TEST_WORKERS,
        'train_windows': len(train_samples),
        'test_windows': len(test_samples),
        'test_accuracy': round(acc, 4),
        'test_macro_f1': round(f1, 4),
        'test_score_mae': round(mae, 3),
        'test_confusion': cm,
        'evaluated_frames': len(all_true),
    }

    for out_path in (
        BASE / 'model' / 'ergolift_physics_stats.json',
        BASE.parent / 'frontend' / 'public' / 'offline' / 'ergolift_physics_stats.json',
    ):
        out_path.write_text(json.dumps(stats, indent=2), encoding='utf-8')

    print(f'Trained {ckpt_path.name} | Held-out W04 Acc={acc*100:.2f}% | MacroF1={f1:.4f} | Score MAE={mae:.2f}/100')
    print(classification_report(all_true, all_pred, labels=[0, 1, 2], target_names=['Safe', 'Warning', 'High Risk'], zero_division=0))


if __name__ == '__main__':
    train()

"""Leakage-resistant subject-split risk regression with unique-frame evaluation."""
from __future__ import annotations
import json
from collections import defaultdict, Counter
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .data import SPLITS, fit_train_normalizer, reba_band
from .model import STGCNRiskRegressor


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(streams, split_name, seq_len=32, stride=16):
    """Cover every time index, including tail; no window crosses a gap or participant."""
    selected = set(SPLITS[split_name])
    windows = []
    skip = []
    for s in streams:
        if s['pid'] not in selected:
            continue
        n = len(s['y'])
        if n < 2:
            skip.append((s['span_id'], n))
            continue
        max_start = max(0, n - seq_len)
        starts = list(range(0, max_start + 1, stride))
        if not starts or starts[-1] != max_start:
            starts.append(max_start)
        for begin in starts:
            stop = min(begin + seq_len, n)
            windows.append({'pid': s['pid'], 'id': s['span_id'], 'begin': begin,
                            'xyz': s['x'][begin:stop], 'target': s['y'][begin:stop],
                            'time': s['time'][begin:stop]})
    return windows, skip


class WindowDataset(Dataset):
    def __init__(self, windows, mean, std, seq_len=32):
        self.windows = windows
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        w = self.windows[i]
        n = len(w['target'])
        if n > self.seq_len:
            raise ValueError('Window longer than temporal model input')
        x = np.zeros((self.seq_len, 25, 3), np.float32)
        y = np.zeros(self.seq_len, np.float32)
        mask = np.zeros(self.seq_len, np.bool_)
        x[:n] = (w['xyz'] - self.mean) / self.std
        y[:n] = w['target']
        mask[:n] = True
        return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask), i)


def loader_for(windows, mean, std, seq_len, batch_size=32, shuffle=False):
    ds = WindowDataset(windows, mean, std, seq_len=seq_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def eval_per_unique_frame(model, loader, windows, device):
    """Average overlapped-window predictions and count each 10 Hz frame ONCE."""
    model.eval()
    by_id = defaultdict(lambda: [[], np.nan, None])
    with torch.no_grad():
        for x, y, m, idx in loader:
            pred = model(x.to(device), m.to(device)).cpu().numpy()
            yy, mm = y.numpy(), m.numpy()
            for bi, wi in enumerate(idx.tolist()):
                w = windows[wi]
                for step in range(int(mm[bi].sum())):
                    key = (w['id'], w['begin'] + step)
                    slot = by_id[key]
                    slot[0].append(float(pred[bi, step]))
                    slot[1] = float(yy[bi, step])
                    slot[2] = w['pid']
    rows = [{'id': k[0], 'resampled_idx': k[1], 'pred': float(np.mean(v[0])),
             'true': v[1], 'pid': v[2]} for k, v in sorted(by_id.items())]
    return rows


def summarize_predictions(rows, baseline=None):
    target = np.asarray([r['true'] for r in rows], dtype=float)
    pred = np.clip(np.asarray([r['pred'] for r in rows], dtype=float), 1., 15.)
    if target.size == 0:
        raise RuntimeError('No evaluation frames')
    metrics = {'n_unique_frames': int(target.size),
               'mae': float(np.mean(np.abs(pred-target))),
               'rmse': float(np.sqrt(np.mean((pred-target)**2))),
               'within_1_score': float(np.mean(np.abs(pred-target) <= 1.)),
               'observed_min_score': float(target.min()),
               'observed_max_score': float(target.max())}
    if baseline is not None:
        metrics['median_baseline_mae'] = float(np.mean(np.abs(target - baseline)))
    true_band = [reba_band(y) for y in target]
    pred_band = [reba_band(p) for p in pred]
    metrics['risk_band_accuracy'] = float(np.mean(np.asarray(true_band) == np.asarray(pred_band)))
    metrics['true_risk_bands'] = dict(Counter(true_band))
    metrics['predicted_risk_bands'] = dict(Counter(pred_band))
    metrics['per_pid_mae'] = {
        pid: float(np.mean([abs(max(1, min(15, r['pred'])) - r['true']) for r in rows if r['pid'] == pid]))
        for pid in sorted({r['pid'] for r in rows})}
    if metrics['observed_max_score'] < 8:
        metrics['critical_limitation'] = ('The evaluation set contains no REBA 8-15 targets; high-risk '
                                         'or very-high-risk performance CANNOT be measured.')
    return metrics


def train_model(streams, output_dir, epochs=25, batch_size=32, lr=1e-3, seq_len=32,
                stride=16, seed=20261122, patience=7):
    seed_everything(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    train_streams = [s for s in streams if s['pid'] in SPLITS['train']]
    if not train_streams:
        raise ValueError('No training streams')
    mean, std = fit_train_normalizer(streams)
    # REBA median baseline from training participant frames only, before overlap.
    baseline = float(np.median(np.concatenate([s['y'] for s in train_streams])))
    loaders = {}
    windows = {}
    for split in SPLITS:
        w, skipped = make_windows(streams, split, seq_len, stride)
        if not w:
            raise ValueError(f'No usable windows in {split}')
        windows[split] = w
        loaders[split] = loader_for(w, mean, std, seq_len, batch_size, shuffle=(split=='train'))
        print(f'{split}: {len(w)} windows; excluded <2-frame spans: {len(skipped)}')
    model = STGCNRiskRegressor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    best_state = None
    best_val = float('inf')
    stale = 0
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for x, y, m, _ in loaders['train']:
            x, y, m = x.to(device), y.to(device), m.to(device)
            optimizer.zero_grad()
            p = model(x, m)
            loss = nn.functional.smooth_l1_loss(p[m], y[m], reduction='mean')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_rows = eval_per_unique_frame(model, loaders['val'], windows['val'], device)
        val_metrics = summarize_predictions(val_rows, baseline)
        record = {'epoch': epoch, 'train_smoothL1': float(np.mean(losses)),
                  'val_mae': val_metrics['mae'], 'val_rmse': val_metrics['rmse']}
        history.append(record)
        print(f"Epoch {epoch:02d} | train SmoothL1 {record['train_smoothL1']:.4f} | "
              f"val MAE {record['val_mae']:.4f} | RMSE {record['val_rmse']:.4f}")
        if val_metrics['mae'] < best_val - 1e-5:
            best_val = val_metrics['mae']
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print('Early stopping on validation MAE')
                break
    if best_state is None:
        raise RuntimeError('Training produced no checkpoint')
    model.load_state_dict(best_state)
    results = {'device': str(device), 'baseline_train_score_median': baseline,
               'validation_best_mae': best_val, 'history': history,
               'splits': SPLITS, 'seq_len': seq_len, 'stride': stride,
               'targets': 'published frame-wise REBA scores via label_line_idx'}
    for name in ('val', 'test'):
        rows = eval_per_unique_frame(model, loaders[name], windows[name], device)
        results[name] = summarize_predictions(rows, baseline)
        (output_dir / f'{name}_predictions.json').write_text(json.dumps(rows, indent=2))
        print(f'{name.upper()} results:', json.dumps(results[name], indent=2))
    torch.save({'model_state': model.state_dict(), 'normalizer_mean': torch.from_numpy(mean),
                'normalizer_std': torch.from_numpy(std), 'seq_len': seq_len,
                'train_subjects': SPLITS['train'], 'val_subjects': SPLITS['val'],
                'test_subjects': SPLITS['test'],
                'label_source': 'BehnooshParsa/MTL-ERA/Data/UW/RebaScoreFrameWise',
                'task': 'framewise_REBA_regression', 'model': 'STGCNRiskRegressor'},
               output_dir / 'best_reba_stgcn.pt')
    (output_dir / 'metrics.json').write_text(json.dumps(results, indent=2))
    return results


def load_checkpoint(path, device='cpu'):
    # Only load checkpoints YOU created or otherwise trust. weights_only prevents arbitrary pickle imports.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('task') != 'framewise_REBA_regression':
        raise ValueError('Not a REBA regression checkpoint')
    model = STGCNRiskRegressor().to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint


def predict_stream(model, ckpt, stream, device='cpu', stride=16):
    seq_len = int(ckpt['seq_len'])
    max_start = max(0, len(stream['x'])-seq_len)
    starts = list(range(0, max_start+1, stride))
    if not starts or starts[-1] != max_start:
        starts.append(max_start)
    mean = np.asarray(ckpt['normalizer_mean'], dtype=np.float32)
    std = np.asarray(ckpt['normalizer_std'], dtype=np.float32)
    accum = np.zeros(len(stream['x']), dtype=np.float64)
    count = np.zeros(len(stream['x']), dtype=np.int32)
    with torch.no_grad():
        for start in starts:
            n = min(seq_len, len(stream['x'])-start)
            x = np.zeros((1, seq_len, 25, 3), np.float32)
            mask = np.zeros((1, seq_len), bool)
            x[0,:n] = (stream['x'][start:start+n] - mean[None,None,:]) / std[None,None,:]
            mask[0,:n] = True
            p = model(torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device))
            accum[start:start+n] += p[0,:n].cpu().numpy()
            count[start:start+n] += 1
    if (count == 0).any():
        raise RuntimeError('Coverage gap in prediction windows')
    return np.clip(accum/count, 1, 15)

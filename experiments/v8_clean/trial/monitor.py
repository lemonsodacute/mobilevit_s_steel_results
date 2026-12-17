"""Train/validation diagnostics. Signal only, never edits the optimizer or best checkpoint."""
from statistics import mean
import math

KEYS = ('train_loss', 'val_loss', 'train_acc', 'val_acc', 'val_f1', 'lrs')


def analyze(h):
    n = h['epoch']
    if not 1 <= n <= 80 or any(len(h[k]) != n or not all(map(math.isfinite, h[k])) for k in KEYS):
        raise ValueError('Incomplete or non-finite history')
    if any(not 0 <= v <= 1 for k in ('train_acc','val_acc','val_f1') for v in h[k]):
        raise ValueError('Expected train/validation metrics as fractions')
    best = 0
    for j in range(1, n):
        diff = h['val_f1'][j] - h['val_f1'][best]
        if diff > 1e-5 or (abs(diff) <= 1e-5 and h['val_loss'][j] < h['val_loss'][best]):
            best = j
    if h['best_epoch'] != best+1 or h['best_val_macro_f1'] != h['val_f1'][best]:
        raise ValueError('Stored winner differs from validation selection rule')
    windows = []
    alerts = []
    for stop in range(10, n+1, 10):
        metrics = {key: mean(h[key][stop-10:stop]) for key in KEYS[:-1]}
        metrics.update(start=stop-9, end=stop, gap_pp=100*(metrics['train_acc']-metrics['val_acc']))
        windows.append(metrics)
        if len(windows) >= 3:
            a, b, c = windows[-3:]
            if (a['train_loss'] > b['train_loss'] > c['train_loss']
                    and a['val_loss'] < b['val_loss'] < c['val_loss']
                    and a['val_f1'] > b['val_f1'] > c['val_f1']):
                alerts.append(stop)
    return dict(epoch=n, best_epoch=best+1, best_val_f1=h['val_f1'][best],
                min_val_loss_epoch=h['val_loss'].index(min(h['val_loss']))+1,
                windows=windows, review_at_epochs=alerts)

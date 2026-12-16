"""Compare one locked three-seed experiment with the archived V7 validation curves."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from monitor import analyze
from scripts.mobilevit_v7_lite_epochs import save_record


def compare(folder):
    ref = json.loads((Path(__file__).parent / 'reference_val.json').read_bytes())
    rows = []
    for seed in (42, 123, 2026):
        source = folder / f'seed{seed}'
        h = json.loads((source/'history.json').read_bytes())
        meta = json.loads((source/'config.json').read_bytes())
        if (h['epoch'] != 80 or meta['seed'] != seed or
                meta['config']['recipe']['name'] != 'v7_lite_clean' or
                meta['config']['run_type'] != 'full'):
            raise ValueError('Expected a completed V7 Lite run')
        for variant, curve in (('V7 Clean',ref[str(seed)]),('V7 Lite',h)):
            c = analyze(curve)
            late = c['windows'][-1]
            rows.append(dict(variant=variant, seed=seed, best_epoch=c['best_epoch'],
                             val_f1_best_pct=100*c['best_val_f1'], val_f1_last10_pct=100*late['val_f1'],
                             val_loss_last10=late['val_loss'], train_val_gap_last10_pp=late['gap_pp'],
                             review_at_epochs=c['review_at_epochs']))
    result = {}
    for key in ('val_f1_best_pct','val_f1_last10_pct','val_loss_last10','train_val_gap_last10_pp'):
        a, b = ([r[key] for r in rows[i::2]] for i in [0,1])
        delta = [n-o for n,o in zip(b,a)]
        result[key] = dict(baseline_mean=mean(a), baseline_sd=stdev(a), trial_mean=mean(b),
                           trial_sd=stdev(b), paired_deltas=delta, delta_mean=mean(delta))
        print(f"{key}: {mean(a):.4f} ± {stdev(a):.4f} -> {mean(b):.4f} ± {stdev(b):.4f}  Δ {mean(delta):+.4f}")
    target = folder / 'handoff'
    save_record(target/'validation_compare.json',dict(rows=rows,summary=result))
    with (target/'validation_compare.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result

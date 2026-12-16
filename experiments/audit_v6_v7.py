"""Check V6 Clean and V7 Clean from the archived runs. CPU only, no training."""
import csv
import json
import math
from pathlib import Path
import statistics as stats
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parent
# V7 implements both variants. Strict loading checks the archived parameter layouts.
sys.path.insert(0, str(ROOT / 'v7'))
from src.models.mobilevit_s_variants import MobileViTSVariant

SEEDS = [42, 123, 2026]


def read(path):
    return json.loads(path.read_bytes())


def macro(cm):
    return stats.mean(200 * row[i] / (sum(row) + sum(r[i] for r in cm))
                      for i, row in enumerate(cm))


@torch.inference_mode()
def audit(variant):
    path = ROOT / variant / 'clean'
    env = read(path / 'environment.json')
    cfg = yaml.safe_load((path / 'configs/mobilevit_s.yaml').read_text(encoding='utf-8'))
    assert cfg['cache_in_ram'] is False and env['cache_in_ram'] is True
    assert all(env[k] == v for k,v in cfg.items() if k != 'cache_in_ram')
    assert env['early_stopping_patience'] == 0 and env['epochs'] == 80
    assert [r['seed'] for r in env['runs']] == SEEDS
    assert all(r['verified_data']['zero_leakage_overlap'] == 0 for r in env['runs'])
    with (path / 'summary.csv').open(encoding='utf-8-sig') as file:
        summary = {r['split']:r for r in csv.DictReader(file)}
    scores = {k:[] for k in summary}
    assert len(scores) == 7
    for seed in SEEDS:
        name = f'mobilevit_s_{variant}'
        base = f'{name}_seed{seed}'
        h = read(path / 'histories' / f'{base}_history.json')
        ev = read(path / 'evaluation' / f'{base}_evaluation.json')
        ck = torch.load(path / 'checkpoints' / f'{base}_best.pth', weights_only=True, map_location='cpu')
        assert ck['seed'] == seed == ev['seed'] == h['seed']
        assert ck['best_epoch'] == h['best_epoch'] == ev['best_epoch']
        assert h['epoch'] == 80 and all(len(h[k]) == 80 for k in ('train_loss','val_loss','val_f1','lrs'))
        winner = 0
        for j in range(1,80):
            diff = h['val_f1'][j] - h['val_f1'][winner]
            if diff > 1e-5 or (abs(diff) <= 1e-5 and h['val_loss'][j] < h['val_loss'][winner]):
                winner = j
        assert winner + 1 == ck['best_epoch']
        model = MobileViTSVariant(name, **ck['model_kwargs']).eval()
        model.load_state_dict(ck['model_state_dict'], strict=True)
        maps = []
        if variant == 'v7':
            for stage in list(model.backbone.stages)[2:5]:
                layer = stage.ms.context
                assert layer.kernel_size == (7,7) and layer.padding == (3,3) and layer.padding_mode == 'zeros'
                layer.register_forward_pre_hook(lambda module, args: maps.append(tuple(args[0].shape[-2:])))
            assert sum(p.numel() for p in model.gate.parameters()) == 492160
        pred = model(torch.zeros(2,3,224,224))
        assert pred.shape == (2,6) and torch.isfinite(pred).all()
        assert maps == ([(28,28),(14,14),(7,7)] if variant == 'v7' else [])
        for k, vals in scores.items():
            split = ev['splits'][k]
            value = macro(split['confusion_matrix'])
            assert math.isclose(value, split['macro_f1'], abs_tol=1e-5)
            vals.append(value)
        blur = ev['splits']['test_blur']
        assert ev['class_names'][0] == 'crazing'
        print(variant, seed, 'best', winner+1, 'epochs',h['epoch'], 'Blur',round(scores['test_blur'][-1],4),
              'crazing row',blur['confusion_matrix'][0], '7x7 inputs', maps)
    for k, vals in scores.items():
        assert math.isclose(stats.mean(vals), float(summary[k]['macro_f1_mean']),abs_tol=1e-6)
        assert math.isclose(stats.stdev(vals), float(summary[k]['macro_f1_std']),abs_tol=1e-6)
    return scores


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    torch.set_num_threads(2)
    a, b = audit('v6'), audit('v7')
    for split in a:
        print(split, 'V7 - V6 (pp)', round(stats.mean(b[split])-stats.mean(a[split]),4))

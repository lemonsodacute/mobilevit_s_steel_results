"""Audit a V8 Clean submission (unpacked Kaggle ZIP) without a GPU."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

import torch
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "trial"))
from monitor import analyze
from macro_f1 import SEEDS, team_csv, team_scores
from scripts.mobilevit_handoff import check_history, verify_model
from src.engine.v8 import RECIPE
from src.models.mobilevit_s_variants import MobileViTSVariant


@torch.inference_mode()
def verify_fusion(best):
    model = MobileViTSVariant("mobilevit_s_v8", **best["model_kwargs"]).eval()
    model.load_state_dict(best["model_state_dict"], strict=True)
    stages = model.backbone.stages
    for idx in (2, 3, 4):
        rep = stages[idx].ms.rep
        assert rep.branch_id is not None and not rep.use_activation
        assert rep.branch_1x5[0].kernel_size == (1, 5)
        assert rep.branch_5x1[0].kernel_size == (5, 1)
    x = torch.randn((2,3,224,224), generator=torch.Generator().manual_seed(best["seed"]))
    logits, features = model(x), model.extract_features(x)
    model.switch_to_deploy()
    assert all(stages[i].ms.rep.deploy for i in (2, 3, 4))
    fused = model(x)
    torch.testing.assert_close(logits, fused, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(features, model.extract_features(x), rtol=1e-4, atol=1e-4)
    print("Fusion check, max absolute logit error", (logits-fused).abs().max().item())



ROOT = Path(__file__).resolve().parent
SIZES = {"val": 342, "test_neu_clean": 360, "test_enriched": 210, "test_glare": 360,
         "test_blur_7px": 360, "test_blur_11px": 360, "test_blur": 720}
COLUMNS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
HARDWARE = ("params_m", "macs_g", "gpu_latency_ms")


def verify(folder):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    torch.set_num_threads(2)

    def read(name):
        return json.loads((folder / name).read_bytes())

    def table(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    for line in (folder / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        file = (folder / name).resolve()
        assert file.is_relative_to(folder.resolve())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == checksum, name
    env = read("environment.json")
    assert env["code_sha256"] == "dc0b94f024f0e1e5d053a82dcf7b52155f5880d01e307006a461f071aff5f45e"
    assert hashlib.sha256((folder / "source_v8.zip").read_bytes()).hexdigest()==env["code_sha256"]
    with zipfile.ZipFile(folder / "source_v8.zip") as source:
        assert source.testzip() is None
        for name in source.namelist():
            assert source.read(name) == (ROOT / "trial" / name).read_bytes(), name
            if (folder / name).is_file():
                assert source.read(name) == (folder / name).read_bytes(), name
    assert env["manifest_lock_sha256"]=="24c30d0f721b0a5d4360b46dd22411ca9e8f60c2b131fd192fd1e01fb2313f09"
    assert read('v8_data_audit.json')['review']==[]
    assert all(rec['physical_batch_size']==32 and rec['epoch']==80 and 'T4' in rec['gpu'] for rec in env['runs'])
    assert [rec["seed"] for rec in env["runs"]] == list(SEEDS)
    assert all(rec["verified_data"]["zero_leakage_overlap"] == 0 for rec in env["runs"])
    assert env["recipe"] == RECIPE and env["seeds"] == list(SEEDS)
    assert env["optimizer"] == "AdamW" and env["model_name"] == "mobilevit_s_v8"
    assert env["loss"] == "CrossEntropyLoss(label_smoothing=0.05)"
    assert env["scheduler"] == "LambdaLR-warmup-cosine"
    cfg = yaml.safe_load((ROOT / "trial/configs/mobilevit_s.yaml").read_text())
    assert all(env[k] == v for k, v in cfg.items())
    ref = json.loads((ROOT.parent / 'v6_blurpool/results/environment.json').read_bytes())
    for name in (*cfg, "manifest_lock_sha256", "timm", "torch", "amp", "optimizer", "loss", "scheduler"):
        if name != 'recipe':
            assert ref[name] == env[name], name
    for name, value in ref['recipe'].items():
        if name != 'name':
            assert env['recipe'][name] == value, name
    assert read("transfer.json")["source_epoch"] == {}
    epochs = read("histories/all_epochs.json")
    assert len(epochs) == 240
    assert len(list(folder.glob("histories/seed*/epochs/epoch_*.json"))) == 240
    assert len(list(folder.glob("checkpoints/*_best.pth"))) == 3
    metrics = table("metrics.csv")
    summary = table("summary.csv")
    assert len(metrics) == 21 and len(summary) == 7
    assert {r["split"] for r in summary} == set(SIZES)
    reports = []
    for seed in SEEDS:
        base = f"mobilevit_s_v8_seed{seed}"
        report = read(f"evaluation/{base}_evaluation.json")
        reports.append(report)
        assert report["seed"] == seed and report["recipe"] == RECIPE
        assert "T4" in report["evaluation_device"] and report["latency_batch_size"] == 1
        assert all(math.isfinite(report[k]) and report[k] > 0 for k in HARDWARE)
        assert set(report["splits"]) == set(SIZES)
        blur7, blur11, combined = [
            report["splits"][split]["confusion_matrix"]
            for split in ("test_blur_7px", "test_blur_11px", "test_blur")
        ]
        assert combined == [[x + y for x, y in zip(a, b)] for a, b in zip(blur7, blur11)], seed
        path = folder / "checkpoints" / f"{base}_best.pth"
        verify_model(path, seed, "mobilevit_s_v8")
        best = torch.load(path, map_location="cpu", weights_only=True)
        h = read(f"histories/{base}_history.json")
        check_history(h, best)
        verify_fusion(best)
        assert read(f"histories/seed{seed}/learning_check.json")==analyze(h)
        kernels = [v for k,v in best['model_state_dict'].items() if k.endswith('.kernel')]
        assert [tuple(v.shape[-2:]) for v in kernels]==[(5,5)]+[(3,3)]*4
        for kernel in kernels:
            taps = torch.tensor([1., 4., 6., 4., 1.] if kernel.shape[-1] == 5 else [1., 2., 1.])
            expected = torch.outer(taps, taps) / taps.sum().square()
            assert torch.equal(kernel, expected.expand_as(kernel))
        assert math.isclose(report["params_m"],5.521284) and math.isclose(report['macs_g'],1.487290832)
        assert h["seed"] == seed and h["epoch"] == 80
        assert report["best_epoch"] == best["best_epoch"] == h["best_epoch"]
        rows = [r for r in epochs if r["seed"] == seed]
        assert [r["epoch"] for r in rows] == list(range(1, 81))
        for i, row in enumerate(rows, 1):
            assert row == read(f"histories/seed{seed}/epochs/epoch_{i:03d}.json")
            assert row["recipe"] == "v8_clean"
            assert row["repmsdw_stages"] == [2,3,4] and row["model"] == "mobilevit_s_v8"
            for key in ("train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lrs"):
                assert len(h[key]) == 80 and h[key][i-1] == row["lr" if key == "lrs" else key]
        for split, n in SIZES.items():
            item = report["splits"][split]
            cm = item["confusion_matrix"]
            assert len(cm) == 6 and all(len(r) == 6 for r in cm)
            assert sum(map(sum, cm)) == item["num_samples"] == n
            tp = [cm[i][i] for i in range(6)]
            true = [sum(r) for r in cm]
            pred = [sum(r) for r in zip(*cm)]
            for label, t, total, predicted in zip(report["class_names"], tp, true, pred):
                assert math.isclose(item["per_class_f1"][label], 200*t/(total+predicted), abs_tol=1e-5)
            values = (sum(tp) / n,
                      statistics.mean(2*t/(a+b) for t, a, b in zip(tp, true, pred)),
                      statistics.mean(t/b if b else 0 for t, b in zip(tp, pred)),
                      statistics.mean(t/a for t, a in zip(tp, true)))
            for key, value in zip(COLUMNS, values):
                assert math.isclose(item[key], 100*value, abs_tol=1e-5), (seed, split, key)
            row, = [r for r in metrics if int(r["seed"]) == seed and r["split"] == split]
            for key in COLUMNS + HARDWARE:
                assert math.isclose(float(row[key]), (item if key in COLUMNS else report)[key])
        print(f"PASS seed {seed}, 80 epochs, best {h['best_epoch']}, strict model, 7 splits")
    for r in summary:
        for k in COLUMNS + HARDWARE:
            vals = [float(m[k]) for m in metrics if m["split"] == r["split"]]
            assert math.isclose(statistics.mean(vals), float(r[k+"_mean"]), abs_tol=1e-9)
            assert math.isclose(statistics.stdev(vals), float(r[k+"_std"]), abs_tol=1e-9)
    assert team_csv(team_scores(reports)) == (folder / "macro_f1.csv").read_text()
    print(team_csv(team_scores(reports)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results")
    verify(parser.parse_args().folder)

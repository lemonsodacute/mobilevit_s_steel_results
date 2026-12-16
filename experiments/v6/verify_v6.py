"""Verify the independent V6 runs and recompute test accuracy on CPU."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.models.mobilevit_s_variants import MobileViTSVariant
from macro_f1 import SEEDS, team_csv, team_scores


def read(path):
    return json.loads((ROOT / path).read_bytes())


@torch.inference_mode()
def verify():
    if not __debug__:
        raise RuntimeError("Please enable Python assertions")
    torch.set_num_threads(2)
    for name, sha in read("ARTIFACTS_SHA256.json").items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    cfg = read("environment.json")
    assert cfg["batch_size"] == 32 and cfg["pretrained"] is False
    assert cfg["epochs"] == 80 and cfg["seeds"] == [42, 123, 2026]
    assert cfg["recipe"]["name"] == "v6_ms_ca_blur_ema"
    assert cfg["code_sha256"] == "a2b517aaa75041be58bf765df962dceaf3554dd203fe5df86a4cd9fa7e0da497"
    reports = [read(f"evaluation/mobilevit_s_v6_seed{s}_evaluation.json") for s in SEEDS]
    scores = team_scores(reports)
    assert team_csv(scores) == (ROOT / "macro_f1.csv").read_text(encoding="utf-8")
    print("PASS | Macro-F1 (%)", {k: round(v, 2) for k, v in scores["mean"].items()})
    rows = read("histories/all_epochs.json")
    assert len(rows) == 240
    summary = read("v6_accuracy.json")
    targets = {"test_enriched":210,"test_blur_7px":360,"test_blur_11px":360}
    hits = {key:[] for key in targets}
    x = torch.linspace(-1, 1, 2*3*224*224).reshape(2, 3, 224, 224)
    with zipfile.ZipFile(ROOT / "histories/epochs_json.zip") as z:
        assert z.testzip() is None and json.loads(z.read("all_epochs.json")) == rows
        for seed in cfg["seeds"]:
            base = f"mobilevit_s_v6_seed{seed}"
            ck = torch.load(ROOT / "checkpoints" / (base+".pth"), map_location="cpu", weights_only=True)
            h = read(f"histories/{base}_history.json")
            report = read(f"evaluation/{base}_evaluation.json")
            assert ck["recipe"] == cfg["recipe"] == report["recipe"]
            assert seed == h["seed"] == ck["seed"] == report["seed"]
            assert 80 == h["epoch"]
            records = [r for r in rows if r["seed"] == seed]
            assert [r["epoch"] for r in records] == list(range(1, 81))
            best = 0
            for i, r in enumerate(records):
                assert r == read(f"histories/seed{seed}/epochs/epoch_{i+1:03}.json")
                assert r == json.loads(z.read(f"seed{seed}/epochs/epoch_{i+1:03}.json"))
                for k in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lrs"):
                    assert len(h[k]) == 80 and math.isfinite(h[k][i])
                    assert h[k][i] == r["lr" if k == "lrs" else k]
                diff = h["val_f1"][i] - h["val_f1"][best]
                if diff > 1e-5 or (abs(diff) <= 1e-5 and h["val_loss"][i] < h["val_loss"][best]):
                    best = i
                assert r["best_epoch"] == best+1
            assert ck["best_epoch"] == best+1 == h["best_epoch"] == report["best_epoch"]
            assert ck["val_macro_f1"] == h["val_f1"][best]
            model = MobileViTSVariant(ck["model_name"], **ck["model_kwargs"]).eval()
            model.load_state_dict(ck["model_state_dict"], strict=True)
            for out, shape in ((model(x), (2,6)), (model.extract_features(x), (2,640))):
                assert out.shape == shape and torch.isfinite(out).all()
            assert len(report["splits"]) == 7
            for name, metrics in report["splits"].items():
                cm = metrics["confusion_matrix"]
                assert len(cm) == 6 and all(len(row) == 6 for row in cm)
                n = sum(map(sum, cm))
                correct = sum(cm[j][j] for j in range(6))
                assert n == metrics["num_samples"]
                assert math.isclose(metrics["accuracy"], 100*correct/n, abs_tol=1e-5)
                if name in hits:
                    assert n == targets[name]
                    item = summary["splits"][name]["seeds"][len(hits[name])]
                    assert item["correct"] == correct and item["seed"] == seed
                    assert item["best_epoch"] == best+1 and item["total"] == n
                    assert math.isclose(item["macro_f1_pct"], metrics["macro_f1"])
                    assert math.isclose(item["accuracy_pct"], 100*correct/n)
                    hits[name].append(correct)
            print(f"PASS seed {seed} | 80 epochs | best {best+1} | strict (2,6) and (2,640)")
    for name, values in hits.items():
        expected = summary["splits"][name]
        n = targets[name]
        trials = n * 3
        assert len(values) == 3 and sum(values) == expected["correct"]
        assert trials == expected["trials"]
        assert math.isclose(expected["mean_accuracy_pct"], 100*sum(values)/trials)
        assert math.isclose(expected["sample_std_pct"], statistics.stdev(100*c/n for c in values))
        assert (10*sum(values) > 9*trials) == expected["above_90"]

    assert summary["all_above_90"] == all(r["above_90"] for r in summary["splits"].values())
    print("PASS | 240 JSON records, histories, EMA winners and archived accuracy verified")


if __name__ == "__main__":
    verify()

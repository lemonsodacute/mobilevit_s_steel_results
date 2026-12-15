"""Verify the independent V5 runs and recompute Enriched accuracy on CPU."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from src.models.mobilevit_s_variants import MobileViTSVariant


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
    assert cfg["recipe"]["name"] == "v5_texture_ema"
    assert cfg["code_sha256"] == "b7ac9ae54a50f3c9048b8d0ff90d265bead37823536f316a83ce8f15bb002f1e"
    rows = read("histories/all_epochs.json")
    assert len(rows) == 240
    hits = []
    x = torch.linspace(-1, 1, 2*3*224*224).reshape(2, 3, 224, 224)
    with zipfile.ZipFile(ROOT / "histories/epochs_json.zip") as z:
        assert z.testzip() is None and json.loads(z.read("all_epochs.json")) == rows
        for seed in cfg["seeds"]:
            base = f"mobilevit_s_ms_se_seed{seed}"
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
                if name == "test_enriched":
                    assert n == 210
                    hits.append(correct)
                    print(f"PASS seed {seed} | 80 epochs | best {best+1} | {correct}/{n}")
    summary = read("v5_enriched.json")
    assert hits == [r["correct"] for r in summary["seeds"]]
    assert len(hits) == 3 and sum(hits) == summary["correct"]
    assert math.isclose(summary["mean_accuracy_pct"], 100*sum(hits)/630)
    assert math.isclose(summary["sample_std_pct"], statistics.stdev(100*c/210 for c in hits))
    assert (sum(hits) > 567) == summary["above_90"]
    print(f"Enriched accuracy {100*sum(hits)/630:.4f}% | 240 JSON | strict | (2,6) (2,640)")


if __name__ == "__main__":
    verify()

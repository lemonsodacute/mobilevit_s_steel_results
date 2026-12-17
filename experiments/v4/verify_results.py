"""Verify the published MobileViT-S V4 artifacts on CPU."""
import hashlib
import json
import math
import zipfile
from pathlib import Path

import torch

from src.models.mobilevit_s_variants import MobileViTSVariant

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable verification.")
    torch.set_num_threads(2)
    for name, expected in read("ARTIFACTS_SHA256.json").items():
        with (ROOT / name).open("rb") as handle:
            actual = hashlib.sha256(handle.read()).hexdigest()
        assert actual == expected, name
    rows = read("histories/all_epochs.json")
    assert len(rows) == 240
    x = torch.linspace(-1, 1, 2 * 3 * 224 * 224).reshape(2, 3, 224, 224)
    with zipfile.ZipFile(ROOT / "histories/epochs_json.zip") as details:
        assert details.testzip() is None
        for seed in (42, 123, 2026):
            stem = f"mobilevit_s_ms_se_seed{seed}"
            h = read(f"histories/{stem}_history.json")
            data = read(f"evaluation/{stem}_evaluation.json")
            ck = torch.load(ROOT / "checkpoints" / f"{stem}.pth",
                            map_location="cpu", weights_only=True)
            assert ck["model_name"] == "mobilevit_s_ms_se"
            assert seed == h["seed"] == data["seed"] == ck["seed"]
            assert ck["best_epoch"] == h["best_epoch"] == data["best_epoch"]
            assert ck["val_macro_f1"] == h["val_f1"][ck["best_epoch"] - 1]
            assert len(data["splits"]) == 7
            records = [r for r in rows if r["seed"] == seed]
            assert [r["epoch"] for r in records] == list(range(1, 81))
            for i, row in enumerate(records):
                path = f"seed{seed}/epochs/epoch_{i+1:03}.json"
                assert json.loads(details.read(path)) == row
                for key in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lrs"):
                    assert len(h[key]) == 80 and math.isfinite(h[key][i])
                    assert row["lr" if key == "lrs" else key] == h[key][i]
            model = MobileViTSVariant(ck["model_name"], **ck["model_kwargs"]).eval()
            model.load_state_dict(ck["model_state_dict"], strict=True)
            logits, features = model(x), model.extract_features(x)
            assert logits.shape == (2, 6) and features.shape == (2, 640)
            assert torch.isfinite(logits).all() and torch.isfinite(features).all()
            print(f"PASS seed {seed} | 80 epochs | best {ck['best_epoch']} | strict=True")
    print("PASS | SHA-256 | 240 epoch records | logits (2, 6) | features (2, 640)")


if __name__ == "__main__":
    main()

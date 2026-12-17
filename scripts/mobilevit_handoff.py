"""Verify the benchmark contract and package only the three final validation winners."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.engine.epoch_checkpoint import atomic_file, load_last, save_json, save_torch
from src.models.factory import build_model
from src.models.mobilevit_s_variants import VARIANTS
from src.engine.v8 import RECIPE
from macro_f1 import team_scores, team_csv

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "test_neu_clean": "NEU sạch", "test_enriched": "Enriched",
    "test_blur_7px": "Nhòe 7 px", "test_blur_11px": "Nhòe 11 px",
    "test_blur": "Nhòe gộp", "test_glare": "Chói",
}


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


@torch.inference_mode()
def verify_model(path: Path, seed: int, model_name: str = "mobilevit_s") -> None:
    best = torch.load(path, weights_only=True, map_location="cpu")
    if best["seed"] != seed or best["model_name"] != model_name or model_name not in VARIANTS.values():
        raise ValueError(f"Checkpoint seed/model mismatch: {path}")
    if best["recipe"] != RECIPE or len(best["norm_mean"]) != 3 or len(best["norm_std"]) != 3:
        raise ValueError("Invalid clean recipe or missing normalization")
    model = build_model(model_name, **best["model_kwargs"]).eval()
    model.load_state_dict(best["model_state_dict"], strict=True)
    inputs = torch.linspace(-1, 1, 2 * 3 * 224 * 224).reshape(2, 3, 224, 224)
    for output, shape in ((model(inputs), (2, 6)), (model.extract_features(inputs), (2, 640))):
        if output.shape != shape or not torch.isfinite(output).all():
            raise ValueError(f"Invalid model output, expected {shape} in {path}")


def check_history(history: dict, best: dict) -> None:
    for key in ("train_loss", "val_loss", "val_f1", "lrs"):
        if len(history[key]) != 80 or not all(map(math.isfinite, history[key])):
            raise ValueError(f"Expected 80 finite values in {key}")
    winner = 0
    for i, lr in enumerate(history["lrs"]):
        expected = (0.001 * (i + 1) / 5 if i < 5 else
                    1e-5 + 0.00099 * (1 + math.cos(math.pi * (i - 5) / 75)) / 2)
        if not math.isclose(lr, expected, abs_tol=1e-12):
            raise ValueError(f"Unexpected LR at epoch {i + 1}")
        diff = history["val_f1"][i] - history["val_f1"][winner]
        if diff > 1e-5 or (abs(diff) <= 1e-5 and history["val_loss"][i] < history["val_loss"][winner]):
            winner = i
    if winner + 1 != best["best_epoch"] or history["val_f1"][winner] != best["val_macro_f1"]:
        raise ValueError("Validation winner does not match history")


def stage_seed(root: Path, cfg: dict) -> None:
    seed = cfg["seed"]
    folder = root / f"seed{seed}"
    state = load_last(folder, cfg)
    best = state["best_checkpoint"]
    if (cfg["run_type"] != "full" or cfg["batch_size"] != 32 or state["epoch"] != 80
            or best["seed"] != seed or not state["scaler_state_dict"]):
        raise ValueError("Expected a complete 80-epoch AMP run for this seed at batch 32")
    check_history(state["history"], best)
    out = root / "handoff"
    out.mkdir(exist_ok=True)
    model_name = cfg["model_name"]
    name = f"{model_name}_seed{seed}"
    for sub in ("checkpoints", "histories", "evaluation"):
        (out / sub).mkdir(exist_ok=True)
    path = out / "checkpoints" / f"{name}_best.pth"
    save_torch(path, best)
    verify_model(path, seed, model_name)
    save_json(out / "histories" / f"{name}_history.json", {
        "model_name": model_name, "seed": seed, "epoch": 80, "best_epoch": best["best_epoch"],
        "best_val_macro_f1": best["val_macro_f1"], **state["history"],
    })
    print(f"{name} verified | 80 epochs | strict=True | logits (2,6) | features (2,640)", flush=True)


def package_results(root: Path, cfg: dict, sizes: dict) -> None:
    out = root / "handoff"
    model_name = cfg["model_name"]
    reports, runs, rows, files = [], [], [], []
    for seed in cfg["seeds"]:
        folder = root / f"seed{seed}"
        report, run = read(folder / "evaluation.json"), read(folder / "run.json")
        base = f"{model_name}_seed{seed}"
        history = read(out / "histories" / f"{base}_history.json")
        if (report.get("model_name", "mobilevit_s") != model_name
                or history.get("model_name", "mobilevit_s") != model_name
                or report["seed"] != seed or run["seed"] != seed or run["epoch"] != 80
                or report["best_epoch"] != history["best_epoch"] or run["best_epoch"] != history["best_epoch"]
                or report["val_macro_f1_ckpt"] != history["best_val_macro_f1"]
                or {k: v["num_samples"] for k, v in report["splits"].items()} != sizes):
            raise ValueError(f"Inconsistent benchmark results for seed {seed}")
        reports.append(report)
        runs.append(run)
        if (report["recipe"] != RECIPE or "T4" not in report["evaluation_device"]
                or report["latency_batch_size"] != 1 or run["physical_batch_size"] != 32):
            raise ValueError("Expected clean T4 benchmark at batch 1 after training at batch 32")
        hardware = {k: report[k] for k in ("params_m", "macs_g", "gpu_latency_ms")}
        if not all(math.isfinite(v) and v > 0 for v in hardware.values()):
            raise ValueError("Missing hardware measurements")
        report["checkpoint_path"] = f"checkpoints/{base}_best.pth"
        files.extend([report["checkpoint_path"], f"histories/{base}_history.json",
                      f"evaluation/{base}_evaluation.json"])
        save_json(out / files[-1], report)
        for split, scores in report["splits"].items():
            rows.append({"seed": seed, "split": split, **hardware, **{k: scores[k] for k in
                         ("num_samples", "accuracy", "macro_f1", "macro_precision", "macro_recall")}})
    save_json(out / "environment.json", {**cfg, "runs": runs})
    source = Path("src/models/mobilevit_s.py")
    (out / source).parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    summary = frame.groupby("split", sort=False)[["params_m", "macs_g", "gpu_latency_ms", "accuracy", "macro_f1", "macro_precision", "macro_recall"]]
    stats = summary.agg(["mean", "std"])  # pandas sample std, ddof=1
    stats.columns = ["_".join(col) for col in stats.columns]
    exports = {
        source.as_posix(): (ROOT / source).read_bytes(),
        "macro_f1.csv": team_csv(team_scores(reports)).encode(),
        "configs/mobilevit_s.yaml": (ROOT / "configs/mobilevit_s.yaml").read_bytes(),
        "metrics.csv": frame.to_csv(index=False).encode(),
        "summary.csv": stats.to_csv().encode(),
    }
    if model_name != VARIANTS["v1"]:
        variant_source = Path("src/models/mobilevit_s_variants.py")
        exports[variant_source.as_posix()] = (ROOT / variant_source).read_bytes()
        rep_path = Path("src/models/rep_ms_dw.py")
        exports[rep_path.as_posix()] = (ROOT / rep_path).read_bytes()
        ca_path = Path("src/models/coordinate_attention.py")
        exports[ca_path.as_posix()] = (ROOT / ca_path).read_bytes()
    for name, data in exports.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        with atomic_file(out / name) as handle:
            handle.write(data)
        files.append(name)
    files.append("environment.json")
    with atomic_file(out / "SHA256SUMS") as handle:
        for name in files:
            digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
            handle.write(f"{digest}  {name}\n".encode())
    destination = root / f"{model_name}_bs32.zip"
    with atomic_file(destination) as handle:
        with zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED) as archive:
            for name in files + ["SHA256SUMS"]:
                archive.write(out / name, name)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise IOError("Invalid handoff ZIP")
    print(stats.round(3).to_string())

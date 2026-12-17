"""Inspect one cropped steel ROI with a validation-selected V8 model (CPU)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.transforms import CLASS_NAMES, apply_input_mode, load_grayscale_image
from src.engine.stress_generator import apply_horizontal_motion_blur, apply_gaussian_glare
from src.evaluation.gradcam import GradCAM, overlay_cam_on_gray
from src.models.mobilevit_s_variants import MobileViTSVariant


def load(seed=42):
    rel = f"checkpoints/mobilevit_s_v8_seed{seed}_best.pth"
    path = ROOT / rel
    hashes = json.loads((ROOT / "experiments/v8_clean/ARTIFACTS_SHA256.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes["results/" + rel]:
        raise ValueError(f"Unexpected checkpoint SHA-256 for {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["seed"] != seed or ck["model_name"] != "mobilevit_s_v8":
        raise ValueError("Wrong seed or model")
    model = MobileViTSVariant("mobilevit_s_v8", **ck["model_kwargs"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval(), ck


def inspect(path, seed=42, device="cpu"):
    torch.set_num_threads(2)
    model, ck = load(seed)
    model.to(device)
    gray = load_grayscale_image(Path(path))
    samples = [("ROI", gray), ("Glare", apply_gaussian_glare(gray, np.random.default_rng(42))),
               ("Blur 7 px", apply_horizontal_motion_blur(gray, 7)),
               ("Blur 11 px", apply_horizontal_motion_blur(gray, 11))]
    mean, std = [torch.as_tensor(ck[k], dtype=torch.float32).reshape(3, 1, 1)
                 for k in ("norm_mean", "norm_std")]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), layout="constrained")
    with GradCAM(model, target_layer=model.conv_head) as cam:
        for i, (name, image) in enumerate(samples):
            x = torch.from_numpy(apply_input_mode(image, "fusion_3ch")).permute(2, 0, 1).float() / 255.
            heatmap, pred, probs = cam.generate(((x-mean)/std).unsqueeze(0).to(device))
            if not np.isfinite(probs).all() or len(probs) != 6:
                raise ValueError("Invalid probabilities")
            axes[0, i].imshow(image, cmap="gray", vmin=0, vmax=255)
            axes[0, i].set_title(name, weight="bold")
            axes[1, i].imshow(overlay_cam_on_gray(image, heatmap))
            axes[1, i].set_title(f"{CLASS_NAMES[pred]}   {probs[pred]:.1%}", color="#075b64")
            for ax in axes[:, i]:
                ax.axis("off")
    fig.suptitle(f"MobileViT-S V8 Clean   /   Grad-CAM   /   seed {seed}", fontsize=14, weight="bold")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roi", type=Path)
    parser.add_argument("--seed", type=int, choices=[42, 123, 2026], default=42)
    parser.add_argument("--output", type=Path, default=Path("v8_demo.png"))
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()
    inspect(args.roi, args.seed).savefig(args.output, dpi=args.dpi)
    print(args.output)

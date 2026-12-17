"""Locked clean protocol. The ordinary dataset returns the offline ROI views.

No synthetic blur, online transforms, per-source loss or moving average.
Do not attach TrainViews, even with a zero probability: it consumes RNG.
"""
RECIPE = {
    "name": "v9_clean",
    "drop_path": 0.05,
    "drop_path_location": "ms_residual_after_project",
    "repmsdw_stages": [2, 3, 4],
    "repmsdw_activation": False,
    "blurpool": "binomial5_stem_binomial3_stages",
    "blur_probability": 0.0,
    "source_weights": {
        "neu_det": 1.0,
        "severstal": 1.0,
        "xsdd": 1.0
    },
    "flip_horizontal": 0.0,
    "flip_vertical": 0.0,
    "transpose": 0.0,
    "crop_probability": 0.0,
    "contrast": 0.0,
    "ema_decay": 0.0,
    "selection": "model validation macro-F1, then lower validation loss"
}


def augment(x):
    """Identity for callers that previously used the V9 transform."""
    return x

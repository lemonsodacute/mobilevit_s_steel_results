"""Locked clean protocol. The ordinary dataset returns the offline ROI views.

No synthetic blur, online transforms, per-source loss or moving average.
Do not attach TrainViews, even with a zero probability: it consumes RNG.
"""
RECIPE = {
    "name": "v7_lite_clean",
    "context_stages": [2, 3],
    "gate_hidden": 64,
    "gate_dropout": 0.2,
    "coordinate_attention": "residual_mean",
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
    """Identity for callers that previously used the V7 transform."""
    return x

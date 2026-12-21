"""Summaries of successful optimizer windows, before parameter clipping."""

import numpy as np


def _norm_summary(values, limit):
    norms = np.asarray(values, dtype=np.float64)
    clipped = int((norms > limit).sum())
    levels = (25, 50, 75, 90, 95, 99)
    quantiles = np.percentile(norms, levels).tolist() if norms.size else [None] * len(levels)
    return {
        "updates": len(values),
        "clipped": clipped,
        "clip_fraction": clipped / len(values) if values else None,
        "max": float(norms.max()) if values else None,
        **{f"p{q}": value for q, value in zip(levels, quantiles, strict=False)},
    }


def summarize_gradients(windows, limit):
    """Each row holds global norm, class counts and summed absolute logit gradients.

    Logit gradients are for individual loss terms before batch averaging.
    Mixed-window parameter norms cannot be attributed to either class alone.
    """
    groups = {"negative_only": [], "mixed": [], "positive_only": []}
    by_positives = {}
    counts = [0, 0]
    magnitudes = [0.0, 0.0]
    for norm, negatives, positives, neg_grad, pos_grad in windows:
        group = "negative_only" if not positives else "positive_only" if not negatives else "mixed"
        groups[group].append(norm)
        by_positives.setdefault(str(positives), []).append(norm)
        counts[0] += negatives
        counts[1] += positives
        magnitudes[0] += neg_grad
        magnitudes[1] += pos_grad
    return {
        "clip_limit": limit,
        "pre_clip_norm": _norm_summary([row[0] for row in windows], limit),
        "by_window": {key: _norm_summary(values, limit) for key, values in groups.items()},
        "by_positive_count": {key: _norm_summary(values, limit) for key, values in by_positives.items()},
        "by_class": {
            label: {
                "examples": counts[i],
                "mean_abs_logit_gradient": magnitudes[i] / counts[i] if counts[i] else None,
            }
            for i, label in enumerate(("negative", "positive"))
        },
    }

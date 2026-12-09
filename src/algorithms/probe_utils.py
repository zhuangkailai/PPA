import math
import os
import time

import torch


def append_probe_log(log_dir, filename, message):
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, filename)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as fout:
        fout.write(f"[{timestamp}] {message}\n")


def format_metrics(metrics):
    parts = []
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, float):
            if math.isnan(value):
                text = "nan"
            else:
                text = f"{value:.6f}"
        else:
            text = str(value)
        parts.append(f"{key}={text}")
    return ", ".join(parts)


def log_probe(log_dir, filename, round_n, stage, metrics):
    prefix = f"round={round_n + 1}, stage={stage}"
    append_probe_log(log_dir, filename, f"{prefix}, {format_metrics(metrics)}")


def collapse_features(features):
    if features is None:
        return None
    if features.dim() == 3:
        features = features.mean(dim=1)
    if features.dim() != 2:
        raise ValueError(f"Expected 2-D or 3-D features, got {tuple(features.shape)}")
    return features


def _as_float_tensor(values):
    if values is None:
        return torch.empty(0)
    values = values.detach().float().cpu().flatten()
    return values[torch.isfinite(values)]


def stats_dict(prefix, values):
    values = _as_float_tensor(values)
    if values.numel() == 0:
        return {
            f"{prefix}_n": 0,
            f"{prefix}_mean": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_min": float("nan"),
            f"{prefix}_p10": float("nan"),
            f"{prefix}_p50": float("nan"),
            f"{prefix}_p90": float("nan"),
            f"{prefix}_max": float("nan"),
        }
    quantiles = torch.quantile(
        values,
        torch.tensor([0.1, 0.5, 0.9], dtype=values.dtype),
    )
    return {
        f"{prefix}_n": int(values.numel()),
        f"{prefix}_mean": values.mean().item(),
        f"{prefix}_std": values.std(unbiased=False).item(),
        f"{prefix}_min": values.min().item(),
        f"{prefix}_p10": quantiles[0].item(),
        f"{prefix}_p50": quantiles[1].item(),
        f"{prefix}_p90": quantiles[2].item(),
        f"{prefix}_max": values.max().item(),
    }

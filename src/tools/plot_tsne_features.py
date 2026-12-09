from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw t-SNE figures from extract_viz_features.py output."
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--group", choices=["public", "cifar"], default="public")
    parser.add_argument(
        "--color-by",
        choices=["source", "label", "sample_id"],
        default="source",
    )
    parser.add_argument("--sources", nargs="*", default=None)
    parser.add_argument("--max-points", type=int, default=3000)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def load_filtered(args: argparse.Namespace):
    data = np.load(args.features, allow_pickle=False)
    features = data["features"]
    source = data["source"].astype(str)
    group = data["group"].astype(str)
    label = data["label"]
    sample_id = data["sample_id"].astype(str)

    mask = group == args.group
    if args.sources:
        source_mask = np.zeros_like(mask, dtype=bool)
        for source_name in args.sources:
            source_mask |= source == source_name
        mask &= source_mask

    indices = np.where(mask)[0]
    if len(indices) == 0:
        raise ValueError("No feature rows matched the requested filters")

    if args.max_points > 0 and len(indices) > args.max_points:
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(indices, size=args.max_points, replace=False))

    meta = {
        "source": source[indices],
        "label": label[indices].astype(str),
        "sample_id": sample_id[indices],
    }
    return features[indices].astype(np.float32), meta


def compute_tsne(features: np.ndarray, seed: int, perplexity: float) -> np.ndarray:
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is required for t-SNE plotting. Install sklearn in "
            "the experiment environment."
        ) from exc

    if len(features) < 3:
        raise ValueError("t-SNE requires at least 3 feature rows")
    features = features - features.mean(axis=0, keepdims=True)
    features = features / np.maximum(features.std(axis=0, keepdims=True), 1e-6)
    if features.shape[1] > 50:
        features = PCA(n_components=50, random_state=seed).fit_transform(features)
    effective_perplexity = min(perplexity, max(1.0, (len(features) - 1) / 3.0))
    return TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=effective_perplexity,
        random_state=seed,
    ).fit_transform(features)


def draw(points: np.ndarray, categories: np.ndarray, title: str, output_base: Path, dpi: int) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    unique = np.unique(categories)
    cmap = plt.get_cmap("tab20", max(len(unique), 1))
    color_map = {name: cmap(index % 20) for index, name in enumerate(unique)}

    fig, axis = plt.subplots(figsize=(10, 8))
    for name in unique:
        mask = categories == name
        axis.scatter(
            points[mask, 0],
            points[mask, 1],
            s=14,
            alpha=0.78,
            label=str(name),
            color=color_map[name],
            edgecolors="none",
        )
    axis.set_title(title)
    axis.set_xlabel("t-SNE 1")
    axis.set_ylabel("t-SNE 2")
    axis.grid(True, linestyle=":", alpha=0.35)
    if len(unique) <= 24:
        axis.legend(markerscale=1.8, fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    features, meta = load_filtered(args)
    points = compute_tsne(features, args.seed, args.perplexity)
    categories = meta[args.color_by].astype(str)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = args.features.parent / "tsne_plots"
    output_base = output_dir / f"tsne_{args.group}_by_{args.color_by}"
    draw(
        points,
        categories,
        f"{args.group} features colored by {args.color_by}",
        output_base,
        args.dpi,
    )
    print(f"Saved {output_base.with_suffix('.png')} and .pdf")


if __name__ == "__main__":
    main()

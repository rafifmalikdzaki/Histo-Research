"""Build docs/embedding.js, the data behind the project page's embedding explorer.

Each run directory must hold embeddings/test_embeddings.npy and
embeddings/test_metadata.csv, as written by ``histodae extract``. The output
keeps 2D coordinates and coded group labels only. Specimen IDs, filenames and
images are left out, and rows are shuffled so file order says nothing.

    python scripts/build_site_data.py \\
        --run baseline=auto_analysis/<run> --run dae_kan_attention=auto_analysis/<run> \\
        --output docs/embedding.js
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from histodae.clustering.factory import get_clustering_factory
from histodae.clustering.metrics import external_metrics, internal_metrics, normalize_embeddings

LABELS = ("treatment_group", "diet", "magnification")
# Published columns in results/scout_raw_metrics.csv that the run must reproduce.
CHECKS = {"treat_ami": 0.005, "silhouette": 0.002, "chi": 2.0}


def published_rows(path: Path) -> dict[str, dict[str, float]]:
    with path.open() as handle:
        return {
            row["model"]: {key: float(value) for key, value in row.items() if key != "model"}
            for row in csv.DictReader(handle)
        }


def load_run(run_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    emb = np.load(run_dir / "embeddings" / "test_embeddings.npy")
    meta = pd.read_csv(run_dir / "embeddings" / "test_metadata.csv")
    if len(emb) != len(meta):
        raise SystemExit(f"{run_dir.name}: {len(emb)} embeddings but {len(meta)} metadata rows")
    return emb.reshape(len(emb), -1), meta


def project(emb: np.ndarray) -> np.ndarray:
    """t-SNE for display only. Clustering uses the full normalized embeddings."""
    reduced = PCA(n_components=50, random_state=42).fit_transform(emb)
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(reduced)
    low, high = xy.min(axis=0), xy.max(axis=0)
    return np.rint((xy - low) / (high - low) * 1000).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build docs/embedding.js for the project page.")
    parser.add_argument("--run", action="append", required=True, metavar="MODEL=DIR")
    parser.add_argument("--published", type=Path, default=Path("results/scout_raw_metrics.csv"))
    parser.add_argument("--output", type=Path, default=Path("docs/embedding.js"))
    args = parser.parse_args()

    published = published_rows(args.published)
    order: np.ndarray | None = None
    images: list[str] | None = None
    categories: dict[str, list] = {}
    models: dict[str, dict] = {}

    for spec in args.run:
        model, _, directory = spec.partition("=")
        raw, meta = load_run(Path(directory))
        emb = normalize_embeddings(raw, "standardize_l2")
        clusters = get_clustering_factory().cluster(emb, "kmeans", k=6)

        got = {"silhouette": 0.0, "chi": 0.0}
        internal = internal_metrics(emb, clusters)
        got["silhouette"] = internal["silhouette"]
        got["chi"] = internal["calinski_harabasz"]
        got["treat_ami"] = external_metrics(meta["treatment_group"], clusters)["ami"]
        print(model, {key: round(value, 4) for key, value in got.items()})
        for key, tolerance in CHECKS.items():
            if abs(got[key] - published[model][key]) > tolerance:
                raise SystemExit(
                    f"{model}: {key}={got[key]:.4f}, published {published[model][key]}"
                )

        if order is None:
            images = list(meta["Image"])
            order = np.random.default_rng(42).permutation(len(meta))
            categories = {name: sorted(meta[name].unique().tolist()) for name in LABELS}
        elif list(meta["Image"]) != images:
            raise SystemExit(f"{model}: tile order differs from the first run")

        # Number clusters by size so the legend reads largest first.
        sizes = np.bincount(clusters, minlength=6)
        rank = np.empty_like(sizes)
        rank[np.argsort(-sizes, kind="stable")] = np.arange(len(sizes))

        xy = project(emb)[order]
        models[model] = {
            "x": xy[:, 0].tolist(),
            "y": xy[:, 1].tolist(),
            "cluster": rank[clusters][order].tolist(),
        }

    assert order is not None
    _, first_meta = load_run(Path(args.run[0].partition("=")[2]))
    labels = {
        name: [categories[name].index(value) for value in first_meta[name].to_numpy()[order]]
        for name in LABELS
    }
    data = {"categories": categories, "labels": labels, "models": models}
    args.output.write_text("window.EMBEDDING = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {args.output} ({len(order)} tiles)")


if __name__ == "__main__":
    main()

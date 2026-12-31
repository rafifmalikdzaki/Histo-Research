# histodae

[![CI](https://github.com/rafifmalikdzaki/Histo-Research/actions/workflows/ci.yml/badge.svg)](https://github.com/rafifmalikdzaki/Histo-Research/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Unsupervised dual-autoencoder training and clustering for liver histopathology tiles.

Project site: [https://rafifmalikdzaki.github.io/Histo-Research/](https://rafifmalikdzaki.github.io/Histo-Research/)

---

## About

`histodae` trains a two-stage convolutional autoencoder on 128 x 128 RGB tiles, writes latent embeddings, and clusters those embeddings. Default training reconstructs the input tile. Filename-derived treatment, diet, and magnification fields are evaluation metadata. They are not training targets.

The designated full variant is `dae_kan_attention`. It uses Kolmogorov-Arnold Network (KAN) convolution blocks and Bottleneck Attention Module (BAM) blocks. Six sibling variants change the convolution family, the bottleneck attention mode, or a trailing BAM. All seven share one implementation in `src/histodae/models/dae.py`.

The public library also loads:

- Hepar liver tiles and PanNuke tiles
- a local Open TG-GATEs tile cache
- a flat external tile folder
- comparison models: SimCLR, BYOL, VAE, a single autoencoder, and a frozen ImageNet ResNet-50 encoder
- frozen encoders loaded from weights you already have on disk: DINOv2-small, Phikon, and Prov-GigaPath

The encoder loaders never download gated weights.

There is no separately evaluated Efficient Channel Attention (ECA) module in the current model family. The historical name `no_eka` is a compound-convolution control with BAM.

## Install

Python 3.11 or later, PyTorch 2.8 or later, and PyTorch Lightning. Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`.

```bash
git clone https://github.com/rafifmalikdzaki/Histo-Research.git
cd Histo-Research
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
python -m pytest tests/
```

```bash
make check
```

`make check` runs Ruff, mypy, and pytest.

## Quickstart

Images and split CSVs live under `data/processed/` and are not part of the git tree.

```
data/processed/
  HeparUnifiedPNG/tiles/     # Hepar source of truth
  PANnuke/                   # PanNuke PNGs
  train_hepar.csv
  test_hepar.csv
  train_pannuke.csv
  test_pannuke.csv
```

Build the split CSVs, then train one model:

```bash
histodae data hepar --data-path data/processed
histodae data pannuke --data-path data/processed
histodae train \
  --model-name dae_kan_attention \
  --dataset hepar \
  --max-epochs 30 \
  --batch-size 8 \
  --seed 42
```

`--dataset` takes `hepar` or `pannuke` in `histodae train` and `histodae pipeline`. Extract and evaluate take `HeparUnifiedPNG` or `PANnuke`. Training uses the test split as the held-out monitor. There is no separate validation CSV.

The Hepar image store is the flat `tiles/` directory. Older physical `train/` and `test/` folders duplicate those tiles and leak the split. Do not train from them.

## CLI

Supported entry points are `histodae <stage>` and `python -m histodae`.

```bash
histodae --help
histodae train --help
histodae zoo list
histodae data list
histodae baselines list
histodae transfer
histodae external list
histodae run --help
```

End-to-end sweep:

```bash
histodae pipeline \
  --models dae_kan_attention baseline bam_only kan_only no_bam no_kan no_eka \
  --seeds 42 123 456 789 1011 \
  --epochs 30 \
  --dataset hepar \
  --k 6
```

A recorded run can also be dispatched from YAML:

```bash
histodae run --config src/histodae/config/run.example.yaml
histodae run --from-run outputs/runs/hepar-seed42
```

The runner writes `config.resolved.yaml`, `manifest.json`, `provenance.json`, and `outputs.json` under `outputs/runs/<name>/` so the seed, config, and stage outputs can be reloaded.

`--config-path experiment` seeds argparse defaults from the packaged experiment YAML. Explicit flags still win.

Optional clustering objective (default `--cluster-weight 0` keeps reconstruction-only training):

```bash
histodae pipeline \
  --models dae_kan_attention \
  --seeds 42 123 456 \
  --epochs 30 \
  --cluster-weight 0.5 \
  --latent-dim 128 \
  --n-clusters 5 \
  --cluster-warmup-epochs 5
```

The projection head maps the convolutional bottleneck to a `latent_dim` vector. For 128-pixel input that bottleneck is 16 x 16 x 16 = 4096 values.

Offline analysis of existing runs:

```bash
histodae extract \
  --model-name dae_kan_attention \
  --dataset HeparUnifiedPNG \
  --phase test \
  --checkpoint <run>/checkpoints/last.ckpt \
  --output-dir <run>
histodae cluster --base-dir auto_analysis --k 6 --normalize standardize_l2 \
  --output results/raw_clustering_metrics.csv
histodae stats --input results/raw_clustering_metrics.csv --baseline baseline
histodae plots --input results/clustering_summary.csv \
  --tests results/statistical_tests.csv --output-dir figures
histodae tables --summary results/clustering_summary.csv \
  --tests results/statistical_tests.csv --output-dir tables
bash run_analysis_pipeline.sh --base-dir auto_analysis --k 6
```

Normalize embeddings before clustering. The default is `standardize_l2` in `histodae.clustering.metrics.normalize_embeddings`. External agreement scores need a `<phase>_metadata.csv` sidecar next to `<phase>_embeddings.npy`.

Set `WANDB_MODE=offline` for unattended runs. Use `--fast-mode` for a one-batch smoke test.

## Datasets

```bash
histodae data list
histodae data hepar --data-path data/processed
histodae data pannuke --data-path data/processed
```

| Alias | Directory | Role |
|---|---|---|
| `hepar` | `HeparUnifiedPNG` | Liver training tiles |
| `pannuke` | `PANnuke` | External histopathology tiles |
| `tggates` | local cache | Open TG-GATEs tiles already extracted to disk |

Hepar CSVs carry `specimen_id`, `treatment_group`, `diet`, `agent`, `magnification`, `tile_id`, and an integer `label`. `histodae.data.metadata.parse_hepar_filename` recovers those fields from tile names. The seven canonical treatment groups are `ND_normal`, `ND_control`, `ND_atorvastatin`, `HFD_vehicle`, `HFD_positive_control`, `HFD_simvastatin`, and `HFD_atorvastatin`.

The split groups tiles by the filename-derived specimen key so that tiles with the same key stay in one partition. That key is not a verified animal or slide identifier.

Load a registered dataset or a flat external tile folder from Python:

```python
from histodae.data.datasets import create_dataset, load_folder_dataset

paths, labels = create_dataset("test", "data/processed", "PANnuke")
tiles = load_folder_dataset("data/processed/PANnuke")
```

`load_folder_dataset` reads PNG, JPEG, and TIFF tiles from one directory. Pass a CSV with an `Image` column when you have filenames and labels.

Load a local Open TG-GATEs cache. The cache directory must contain `panel.json` and one `tiles.npy` file per slide. This command does not download slides.

```bash
histodae external tiles --cache /path/to/tggates-cache
```

```python
from histodae.data.tggates import load_tggates_cache

cache = load_tggates_cache("/path/to/tggates-cache")
tiles = cache.tensor()
```

Cross-dataset directions:

```bash
histodae transfer
histodae transfer --source pannuke --target hepar
```

## Model zoo

```bash
histodae zoo list
histodae zoo show dae_kan_attention
histodae zoo load --model-name baseline --checkpoint path/to.ckpt
```

| Name | Convolution block | Bottleneck attention | Trailing BAM | Parameters |
|---|---|---|---|---:|
| `dae_kan_attention` | KAN | BAM | no | 5,230,015 |
| `baseline` | standard conv | plain | no | 4,897,403 |
| `bam_only` | conv + BAM | BAM | yes | 4,978,846 |
| `kan_only` | KAN | none | no | 5,190,502 |
| `no_bam` | KAN | gate | no | 5,227,980 |
| `no_kan` | standard conv | BAM | no | 4,788,004 |
| `no_eka` | efficient compound conv | BAM | no | 4,796,598 |

Parameter counts are the audited values in `src/histodae/models/zoo.py`.

## Comparison models

These loaders cover self-supervised and autoencoder baselines and a frozen ImageNet encoder. They are comparison models. They are not DualAutoencoder zoo variants.

```bash
histodae baselines list
histodae baselines show simclr
histodae baselines smoke --model simclr
histodae baselines smoke --model frozen_resnet50
```

| Name | Role |
|---|---|
| `simclr` | Contrastive encoder |
| `byol` | Bootstrap encoder |
| `vae` | Variational autoencoder |
| `single_ae` | Single-stage autoencoder ablation |
| `frozen_resnet50` | Frozen ImageNet ResNet-50 encoder |

```python
from histodae.models.baselines import get_baseline

model = get_baseline("simclr")
encoder = get_baseline("frozen_resnet50", pretrained=False)
```

`histodae baselines smoke --model frozen_resnet50` uses random weights so the command can start without a download. Pass `--pretrained` to load `ResNet50_Weights.IMAGENET1K_V2`.

## External encoders

These loaders read weights that are already on disk. They set `local_files_only` and never download checkpoints.

```bash
histodae external list
histodae external load --model dinov2 --weights /path/to/dinov2-snapshot --deps /path/to/transformers
histodae external load --model phikon --weights /path/to/phikon-snapshot --deps /path/to/transformers
histodae external load --model gigapath --weights /path/to/gigapath-snapshot --deps /path/to/timm
```

| Name | `--weights` | `--deps` |
|---|---|---|
| `dinov2` | DINOv2-small snapshot | `transformers` |
| `phikon` | Phikon snapshot | `transformers` |
| `gigapath` | Prov-GigaPath snapshot | `timm` |

`histodae external list` also names `uni`, `conch`, `virchow`, and `virchow2`. Loading them is not supported yet. Get gated weights from their publishers under their own terms.

`--deps` is optional when `transformers` or `timm` is already installed. You can also set `HISTODAE_EXTERNAL_DEPS` to one or more dependency directories.

```python
from histodae.models.external import load_external_model

encoder = load_external_model("dinov2", "/path/to/dinov2-snapshot", deps="/path/to/transformers")
```

## Project layout

```
src/histodae/          installed package
  data/                tile loading, split CSVs, filename metadata, folder and TG-GATEs loaders, dataset factory
  models/              DualAutoencoder family, KAN, BAM, zoo, comparison and external encoders, model factory
  training/            Lightning module, losses, optimizer, hooks, training factory
  clustering/          metrics, algorithms, optional DEC/IDEC head, clustering factory
  evaluation/          clustering scores
  analysis/            in-training analyzer
  stats/               paired tests and result tables
  io/                  run discovery and documented layout
  runner/              YAML dispatch with recorded seed, config, and outputs
  cli/                 one module per pipeline stage
  config/              packaged experiment, W&B, and example runner YAML
tests/                 pytest suite
results/               tracked metric tables and INDEX.md
docs/                  GitHub Pages site
```

Import only `histodae.<layer>.<module>`. `src.*` is not an import path.

Documented run layout (`histodae.io.layout`):

- `outputs/exp_<timestamp>_*/` training config snapshot
- `outputs/runs/<name>/` runner record: resolved config, seed, provenance, outputs
- `auto_analysis/<run>/` live run with checkpoints, embeddings, metrics, visualizations
- `results/`, `figures/`, `tables/` aggregated artifacts

`histodae cluster` defaults to `auto_analysis`. `histodae evaluate` discovers `outputs/exp_*` runs.

## Citation

Cite the software repository. Metadata is in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{histodae,
  title  = {histodae: dual-autoencoder clustering for liver histopathology tiles},
  author = {Muflikhah, Lailil and Malik, Dzaki Rafif and Yudistira, Novanto and Widyarti, Sri and Arisyanti, Sherry},
  url    = {https://github.com/rafifmalikdzaki/Histo-Research}
}
```

## Scope

Public result tables in `results/` support exploratory statements about reconstruction training, clustering geometry, and agreement with filename-derived metadata. Read the tables with the limits on the [project site](https://rafifmalikdzaki.github.io/Histo-Research/limitations.html).

They do not establish specimen-level or animal-level independence, pathological meaning of clusters, treatment-specific tissue change, a consistent independent benefit of BAM, synergy between KAN and BAM, or superiority of the full model over every ablation.

## Documentation

| File | Role |
|---|---|
| [Project site](https://rafifmalikdzaki.github.io/Histo-Research/) | Public methods, findings, limits, and commands |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Setup, checks, and package layout |
| `src/histodae/analysis/README.md` | In-training analyzer and offline CLI |
| `results/INDEX.md` | Tracked evidence tables |

Open an issue on [Histo-Research](https://github.com/rafifmalikdzaki/Histo-Research).

## License

[MIT](LICENSE).

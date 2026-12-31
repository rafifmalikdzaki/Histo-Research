# Tracked evidence index

These files are the public, versioned result tables. Regenerable clustering
summaries stay gitignored. Local training dumps under `auto_analysis/` and
`outputs/` are not part of this index.

| Path | Role |
|---|---|
| `results/raw_clustering_metrics_corrected.csv` | Corrected multi-seed clustering metrics |
| `results/objective_ablation.csv` | Reconstruction vs clustering-objective comparison |
| `results/per_magnification_baseline.csv` | Baseline metrics with magnification held fixed |
| `results/per_magnification_dae_kan.csv` | Proposed-model metrics with magnification held fixed |
| `results/scout_raw_metrics.csv` | Scout clustering metrics |
| `results/scout_per_magnification.csv` | Scout per-magnification metrics |
| `results/SCOUTING_SUMMARY.md` | Notes for the scout tables |

Run layout used to produce later tables:

```
data/processed/                 split CSVs and tile directories
outputs/exp_<timestamp>_*/      training config snapshot
outputs/runs/<name>/            runner record: resolved config, seed, provenance, outputs
auto_analysis/<run>/            live run: configs, checkpoints, embeddings, metrics
outputs/packs/                  local packing of formerly loose files under outputs/
results/                        aggregated metric tables
figures/                        regenerable plots
tables/                         regenerable LaTeX tables
```

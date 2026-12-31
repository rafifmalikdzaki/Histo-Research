# Scouting Summary (1 seed, 10 epochs, recon-only, leak-free test set)

_Generated 2026-06-20. Basis: `scout_raw_metrics.csv`, `scout_per_magnification.csv`,
`objective_ablation.csv`. All 7 variants trained on the corrected pipeline; held-out test
= 4,536 tiles / 42 specimens; K-Means, k=6, standardize_l2._

## Headline findings

1. **Architecture → biology.** Every KAN/attention variant agrees with treatment group
   far better than the plain baseline: treatment-AMI **0.41–0.43 vs 0.34**, diet-AMI
   0.45–0.48 vs 0.35. This is the consistent architectural benefit.
2. **Internal compactness is NOT an architectural win** under pure reconstruction —
   baseline/no_eka are as good or better on Silhouette. We do not claim otherwise.
3. **The clustering objective drives separability.** Turning on the DEC loss (dae_kan)
   lifts Silhouette 0.033→0.046 (+39%), CHI 141.9→199.7 (+41%), Xie–Beni 17.2→5.9.
4. **Confound-robust.** Treatment-AMI within each magnification stratum (20×/40×) is
   0.39–0.50 for all 7 variants → the biological signal is not a magnification artifact.

## Ranking by treatment-AMI (biological agreement)

| Rank | Model | treat-AMI | treat-ARI | diet-AMI | Silhouette |
|---|---|--:|--:|--:|--:|
| 1 | kan_only | 0.428 | **0.306** | 0.482 | 0.015 |
| 2 | no_eka | 0.424 | 0.248 | 0.467 | 0.038 |
| 3 | dae_kan_attention | 0.423 | 0.246 | 0.462 | 0.033 |
| 4 | no_kan | 0.415 | 0.245 | 0.455 | 0.029 |
| 5 | no_bam | 0.412 | 0.247 | 0.455 | 0.022 |
| 6 | bam_only | 0.408 | 0.249 | 0.453 | 0.017 |
| 7 | baseline | 0.342 | 0.189 | 0.353 | 0.035 |

(The variants are tightly bunched on treatment-AMI; multi-seed runs are needed to tell
them apart with significance.)

## Limits and next steps

- One seed and 10 epochs. These numbers are scouting results, not a confirmed ranking.
- A multi-seed sweep (at least 42, 123, 456) is needed before testing differences, with
  Holm correction within each clustering method.
- Architecture is associated with **biological** agreement and the clustering objective
  with **separability**. No internal-compactness gain is claimed for the architecture alone.

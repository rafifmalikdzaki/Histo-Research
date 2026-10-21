# Capability Map: Scientific AI Research Roadmap

**Status:** the user authorized proceeding without a fresh cohort. The read-only split-audit slice below is implemented; model/data behavior and split assignments remain unchanged. Later capabilities remain gated on their stated data, licensing, and scientific criteria.

| Module id | Responsibility | Depends on | Independently testable output |
|---|---|---|---|
| `split-evaluation-integrity` | Resolve biological-sample identity; create a versioned research train/validation/test split grouped across tiles, slides, and magnifications; keep checkpointing and transforms away from the test set; define transductive versus inductive evaluation. Reserve an unexposed confirmation set because the historical test data influenced checkpoint selection. | Verified data provenance from the data owner; no model module. | Split manifest and disjointness tests; validation/test role test; an explicit untouched confirmation cohort/partition; frozen-artifact checksums unchanged. |
| `pretrained-feature-cache` | Add a separate frozen-encoder path that emits generic 2-D embeddings and an aligned metadata sidecar, plus a manifest recording encoder/checkpoint, official preprocessing, feature pooling, precision, split, and license/access metadata. | `split-evaluation-integrity`; encoder access/license approval. | Fake-encoder tests for shape, row alignment, metadata identity, model identity, cache read/write; existing cluster intake accepts its output. |
| `clustering-stability-benchmark` | Extend post-hoc algorithm/normalization comparisons; distinguish fixed-K comparison from variable-K discovery; quantify cluster sizes, stability, nuisance associations, specimen-level uncertainty, and confound-aware biological association. | `split-evaluation-integrity`; existing or cached embeddings. `pretrained-feature-cache` is an optional embedding producer, not a hard architectural dependency. | Deterministic synthetic tests; stable tile/specimen keyed assignments; tests for initialization variance, noise/missing assignments, specimen bootstrap/permutation, and unchanged frozen outputs. |
| `multiscale-data-training` | Add scale-conditioned, paired-view, fusion, or consistency experiments only with correct physical scale and sample grouping; keep nominal magnification distinct from calibrated MPP and field of view. | `split-evaluation-integrity`; data-owner confirmation of biological IDs; WSI/MPP/coordinates/registration for any same-field claim. Nominal-scale ablation is a separate, lower-evidence variant. | Metadata/pair validation tests; no cross-split paired fields; one-scale/fusion controls with identical sample sets; outputs label claims as nominal scale, physical scale, or verified paired field. |
| `physics-surrogate-benchmark` | Build a separate 2-D Darcy coefficient-to-solution benchmark with solver reference, POD, U-Net, and FNO; evaluate in-distribution, coefficient-regime shift, data efficiency, residual/flux, and resources. | None of the histopathology modules. Optional shared experiment-manifest conventions only. | Reproducible solver/data splits and baseline metrics; solver-consistent checks; isolated dependencies/output directory and scientific claims. |

## Progress under the no-fresh-cohort constraint

- **Completed, exploratory only:** added `histodae data audit-hepar-split`, which reports exact parsed-ID collisions separately from possible cross-magnification candidate-parent keys. It does not alter CSVs or split assignments.
- **Observed in the current CSVs:** 0 exact parsed `specimen_id` collisions and 30 possible candidate-parent keys across magnifications. This is a filename-derived signal, not proof of the same animal/specimen.
- **Not completed:** biological identity adjudication, new split creation, model training, pretrained-feature runs, and confirmatory evaluation. No fresh cohort is available, and the historical test set influenced checkpoint selection.

## Dependency direction and proposed build order

```text
split-evaluation-integrity
   ├── pretrained-feature-cache ──┐
   ├── clustering-stability-benchmark (also accepts existing DAE embeddings)
   └── multiscale-data-training (blocked on provenance and calibrated pairs)

physics-surrogate-benchmark (separate; no histopathology dependency)
```

1. `split-evaluation-integrity` comes first because the current implementation uses test data for validation/checkpoint monitoring, and filename-derived specimen IDs have not been confirmed as biological units. This capability must produce a new research split and must not rewrite the historical JOIV split or its result files.
2. `pretrained-feature-cache` and the first `clustering-stability-benchmark` slice follow the split gate. Run the clustering benchmark first on existing frozen features where possible, then on cache outputs. Keep input/output contracts generic so a DAE, ImageNet ResNet, or pathology encoder can be substituted without changing the clustering algorithms.
3. `multiscale-data-training` follows only after the relevant provenance gate. Existing 128×128 PNGs and nominal magnification metadata support, at most, a clearly labeled nominal-scale ablation; genuine physical multiscale claims require WSI/MPP and verified field pairing.
4. `physics-surrogate-benchmark` may proceed as a separate project after this roadmap is reviewed. It is scientifically adjacent through evaluation/reproducibility practices, not a downstream component of the histopathology system.

## Boundary contracts

- Embedding producers emit a 2-D `N × D` array and one metadata row per embedding, keyed by a stable tile identifier; a manifest binds the order to specimen/split identity, model/checkpoint, preprocessing, and feature definition.
- Cluster evaluation consumes embeddings plus the aligned metadata sidecar. It never infers biological IDs from model outputs, and it reports fixed-K and variable-K analyses separately.
- Scale-aware training declares the scale meaning: nominal magnification, calibrated physical scale/MPP, or verified same-field pairing. Those terms are not interchangeable.
- Every new research run writes to a new, explicit output location. The existing JOIV evidence remains read-only.
- Physics benchmark inputs, outputs, and metrics remain in its own experiment scope; no PDE residual or conservation objective is introduced into histopathology without a separate, justified task and approval.

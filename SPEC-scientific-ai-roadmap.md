# Spec: Scientific AI Research Roadmap

**Status:** user authorized proceeding as far as possible without a fresh cohort. The read-only split-audit command and its tests are implemented on `research/scientific-ai-roadmap`. **Hard gate:** do not relabel/regenerate the frozen split or change model, preprocessing, training, checkpoint selection, or clustering behavior under this authorization. New results using the available cohort are exploratory, not independent confirmation. No frozen JOIV artifact may be changed.

## Objective

Improve the credibility and breadth of HistoDAE research by (1) repairing future evaluation protocol integrity, (2) comparing frozen pathology-pretrained tile features through an additive cache path, (3) measuring clustering quality with method diversity and specimen-level stability/biology controls, (4) gating multiscale learning on physical-scale and specimen-pair provenance, and (5) providing an independent physics-AI surrogate benchmark. The objective is better evidence, not a promised increase in treatment AMI or a replacement of the published JOIV result.

The user of the work is the research team preparing reproducible histopathology and scientific-ML experiments. The historical JOIV split, metrics, summaries, checkpoints, manuscript claims, and associated evidence are immutable reference outputs; all new work is versioned separately.

## Scope and scientific hypotheses

1. **Evaluation integrity (required):** group identity must map to the true independent biological sample across all slides, magnifications, and fields. Because historical test data influenced checkpoint selection and no fresh cohort is available, the existing cohort can support only exploratory reanalysis, not independent confirmation. The authorized first slice reports possible filename-derived cross-magnification overlap; it does not assert biological identity, relabel or regenerate splits, or alter the historical parser-based split.
2. **Frozen feature baseline (first modeling experiment):** one pathology-pretrained frozen encoder may provide useful morphology features compared with existing DAE/ImageNet features, but supervised transfer results do not guarantee better unsupervised liver clusters.
3. **Clustering/stability (required evaluation layer):** internal scores alone do not establish biological meaning; clusterer initialization, model seed, specimen resampling, biological labels, acquisition confounds, and blinded morphology review are separate evidence dimensions.
4. **Scale (conditional):** nominal-magnification conditioning can be studied with current PNGs, but physically matched or same-field cross-scale claims require calibrated source imagery and verified pairing.
5. **Physics surrogate (independent):** a Darcy coefficient-to-solution benchmark can test POD/U-Net/FNO and later one physics-informed or multifidelity variant; it does not modify or explain histopathology representations.

These are hypotheses and proposed design choices, not experimental findings.

## Commands

### Existing repository gates (verified)

```bash
make check   # Ruff, mypy, and pytest; repository quality gate
make test    # pytest tests/
```

Use `make check` after any approved source change. The current Makefile has no build/package target; do not claim one or add a packaging workflow as part of this research work without separate approval. The existing Makefile deliberately does not require mass formatting. No model/data run is authorized by these commands or this spec.

### Proposed research-run controls (interfaces require approval)

- Every run must record a unique run ID/output directory, split-manifest hash, input-data provenance, model/checkpoint identity, preprocessing/pooling, software versions, seeds, cluster parameters, and resource measurements.
- The feature-cache adapter must write an `N × D` embedding array and aligned sidecar with stable tile IDs; it must fail on row-count/order mismatch rather than silently joining by incidental dataframe index.
- A proposed future CLI may expose feature extraction and evaluation as separate commands, but command names/flags are not frozen until the user approves the interface. Do not add an unreviewed dependency or model-specific CLI now.
- Physics runs must identify solver version, boundary conditions, coefficient generator/range, convergence tolerance, grid, split IDs, and seed. Preserve ID and OOD tests as separate named sets.

## Proposed project structure

The following is a proposal, not a claim that these modules currently exist.

```text
src/histodae/
  data/                         # verified grouping and new split contracts
  features/                     # optional new frozen-encoder/cache boundary
  clustering/                   # existing clusterers plus stability diagnostics
  cli/                          # additive commands only after interface review
tests/
  test_split_integrity.py
  test_feature_cache.py
  test_clustering_stability.py
  test_multiscale_pairing.py
experiments/
  physics_surrogates/            # isolated Darcy data, solver, models, evaluation
reports/
  Scientific AI research roadmap.md
CAPABILITIES-scientific-ai-roadmap.md
SPEC-scientific-ai-roadmap.md
```

Keep frozen JOIV outputs under their existing `joiv_revision/` locations read-only. New caches, outputs, and splits must live in explicit versioned research directories and never share names that could overwrite historical artifacts. Consider keeping heavyweight physics/model-specific dependencies optional or in a separate environment; dependency choices require review.

## Interfaces and code style

Keep the existing training/extraction defaults and public CLI behavior unchanged. Add the feature path beside, not inside, the DAE extractor. Proposed conceptual boundary (not implemented):

```python
def write_feature_cache(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    *,
    model_id: str,
    transform_id: str,
    output_dir: Path,
) -> None:
    """Persist features and a row-aligned, provenance-bearing metadata sidecar."""
```

The final contract must also capture a pinned checkpoint/hash, feature layer/pooling, dtype, source tile IDs, split hash, and license/access status. Use Python 3.11 typing, the existing `histodae` package layout, Ruff conventions (100-character line length; configured rules in `pyproject.toml`), and the repository’s existing typed-boundary style. New behavior must be opt-in and explicit; do not redefine legacy `specimen_id` or silently reinterpret the current normalization setting.

## Testing strategy

1. **Split/evaluation integrity:** fixture tests assert train/validation/test disjointness by verified biological sample; all magnifications, slides, tiles, and derived views of a sample stay together; validation is distinct from test; a new confirmation cohort/partition has no prior model-selection exposure; the frozen split and artifacts are untouched. Tests must include parser-ID corner cases where nominal magnification changes but biological sample identity does not.
2. **Feature cache:** fake encoder tests cover output shape, finite values, row alignment, stable tile-ID ordering, metadata preservation, model/checkpoint identity, transform identity, cache round-trip, and cluster-CLI intake. A test must fail for a missing, reordered, or duplicated metadata row. Do not require gated external weights in unit tests.
3. **Clustering/stability:** deterministic synthetic tests cover empty/single-cluster/noise cases, cluster-size reporting, multiple initializations, label-switch-invariant stability, specimen-group resampling/permutation plumbing, and train-fitted transforms applied unchanged to held-out groups. Keep existing metrics and frozen outputs unchanged.
4. **Multiscale:** tests reject unverified pairs, cross-split pairs, missing physical calibration for physical-scale claims, and use of equal tile IDs as proof of registration. Nominal magnification is tested as a distinct metadata field.
5. **Physics:** solver tests check boundary conditions and convergence on a small known case; split tests keep whole realizations within one split; model tests compare finite outputs and solver-consistent residual/flux calculations. Report ID/OOD separately. No HistoDAE-specific behavior changes are required.
6. **Quality gate:** run `make check` for approved source changes and `make build` if packaging or optional dependency metadata changes. Research conclusions are not gated by code tests alone; apply the predeclared statistical and biological acceptance rules below.

## Boundaries

### Always

- Preserve JOIV split, checkpoints, metrics, statistics, manuscript results, and evidence byte-for-byte; create new named outputs for new work.
- Use the verified independent biological sample as the grouping and inferential unit; keep labels out of training, checkpoint selection, feature selection, and test-time method selection.
- Keep DAE defaults, current normalization, and current embedding contracts unchanged unless a separately reviewed experiment explicitly opts into new behavior.
- Record every run, all seeds, failures, resource use, transforms, model identity, split hashes, and all evaluation outputs.
- Separate clusterer-initialization variability from training-seed variability and fixed-K comparison from variable-K discovery.

### Ask first

- Any source-image access beyond existing local files, new or relabeled split, biological ID mapping, preprocessing/normalization change, training objective, checkpoint selection, cluster-selection rule, or additional model/data output. The user has authorized only a read-only candidate-overlap audit without changing split assignments.
- Any new dependency, model download, gated model access, storage/sharing of weights or derived vectors, GPU allocation, external cohort, or pathologist time.
- Any change to default DAE/model behavior, CI configuration, or frozen evidence. A read-only audit subcommand and its tests are within the user's current authorization.
- Any numerical advancement threshold, minimum independent specimens per cluster, non-inferiority margin, or treatment/diet primary endpoint; set these with the biology/statistics stakeholders before test labels are used.
- Running Harness² tasks outside the read-only audit scope, or accepting any candidate that changes model/data/split behavior. For the authorized audit task, inspect the isolated diff and verify it does not rewrite source CSVs or frozen outputs.

### Never

- Never use the held-out test loader as validation/checkpoint monitor or select the best model/seed/hyperparameter from the test cohort.
- Never overwrite or regenerate frozen JOIV artifacts in place, infer biological independence from filename tokens alone, or call upsampled 128-pixel crops newly resolved multi-scale data.
- Never treat tiles as independent biological replicates, use treatment/diet labels in unsupervised training, or call internal clustering scores proof of biological phenotype.
- Never claim same-field multiscale pairing without verified field coordinates/registration, or physical MPP/FOV without calibrated provenance.
- Never apply PDE residuals/conservation penalties to histopathology without an independently justified physical task; never describe a small Hepar adaptation as training a new foundation model.
- Never bundle gated weights or derived feature datasets unless the applicable license/access terms explicitly permit it.

## Measurable success criteria

### Software/data-contract success

- A newly approved research split has documented provenance and tests proving biological-sample disjointness across train, validation, and test. The existing historical split is not changed.
- Pipeline validation/checkpoint monitoring uses the new validation groups; only an unexposed test partition/cohort is treated as confirmation, and it is not used for transforms, centroids, stopping, or model selection. The historically monitored test data remain descriptive/historical evidence.
- A fake encoder can write/read `N × D` features and aligned metadata; deliberate mismatch, duplicate IDs, missing IDs, and reordered rows are detected. The existing cluster path accepts the cache without requiring changes to DAE defaults.
- Every candidate output carries enough provenance to reproduce model identity, preprocessing, split, and cluster settings; frozen artifact checksums remain unchanged.
- Clustering reports cluster count/size/support, missing/noise assignments, internal and external metrics, training-seed and cluster-init variability, and specimen-level uncertainty separately.
- No same-field/physical-scale experiment starts until source scale and pair/group metadata prerequisites pass explicit validation.
- The Darcy benchmark reproduces its own solver/data split and reports field error, boundary/residual/flux checks, ID versus OOD performance, and resource use; it remains isolated from histopathology.

### Scientific advancement gate

No universal published AMI, silhouette, stability, or minimum cluster-size cutoff is established for this cohort. Before test evaluation, stakeholders must set the minimum independent-specimen support, acceptable biology non-inferiority margin, primary metadata endpoint, and a validation advancement rule. A candidate advances only if it is reproducible across matched seeds/specimen resamples, exceeds its prespecified specimen-level permutation null for the primary biology target, does not show an unexplained increase in acquisition-confound predictability, and is coherent under blinded pathology review. Internal metric improvements alone are a no-go. If no external cohort or blinded review is available, claims remain within-cohort associations rather than validated biological phenotypes.

## Phased implementation plan and decision gates

| Phase | Capability | Deliverable | Gate to continue |
|---|---|---|---|
| 0 | Review | User confirms no fresh cohort is available and authorizes proceeding as far as possible. | **Approved scope:** read-only candidate-overlap audit only; no split relabeling or behavior changes. |
| 1a | `split-evaluation-integrity` audit | **Done.** `histodae data audit-hepar-split` reports exact parsed-ID overlap separately from possible cross-magnification parent-key overlap; it does not rewrite input CSVs or assign a split. Synthetic tests cover both overlap classes, missing columns, and input checksums. | `make check` passes. Current CSVs: 0 exact parsed-ID collisions; 30 possible candidate-parent keys. This is not confirmed biological identity. |
| 1b | New split / confirmation | Not available under the current constraint. No fresh cohort is available, and historical test data influenced checkpoint selection. | Treat all same-cohort reruns as exploratory; do not claim confirmation or an untouched test result. |
| 2 | `pretrained-feature-cache` | Fake-encoder contract and existing ImageNet baseline plumbing; one licensed pathology encoder smoke test; feature/cache manifest. | Access/terms confirmed; input scale and preprocessing declared; row alignment and cluster intake pass. |
| 3 | `clustering-stability-benchmark` | Fixed-K post-hoc grid plus separate variable-K results; specimen-level stability/permutation/confound diagnostics. | No advancement based on internal score alone; biology/statistics gate and review criteria set in advance. |
| 4 | `multiscale-data-training` | Nominal-scale conditioning only if useful; paired physical multiscale fusion/consistency only if raw WSI/MPP/registration are verified. | Correct data prerequisites and same-specimen split; matched sample counts/controls; held-out evaluation plan. |
| P | `physics-surrogate-benchmark` | Independent Darcy solver/data and POD/U-Net/FNO benchmark; later one PINO or multifidelity arm if justified. | Solver and data version pinned; ID/OOD sets and physical acceptance metrics are preregistered. |

For any further implementation, Harness² should be used in narrow increments: inspect existing project memory/library; run one `harness2_recursion` (`k=1`, sandbox enabled, MCP access disabled unless approved) per independently testable capability; use `make check` and contract tests as verifiers, not fixed-test biology labels; inspect the isolated worktree/diff and outputs. Example MCP invocation shape (illustrative):

```json
{
  "goal": "Implement only the approved feature-cache contract for the pretrained-feature-cache capability; preserve DAE defaults and frozen JOIV evidence; add fake-encoder alignment tests.",
  "workspace": "/home/dzakirm/Research/histodae",
  "k": 1,
  "mode": "sequential",
  "domain": "histopathology",
  "verify_cmd": "make check",
  "sandbox": true,
  "allow_mcp": false
}
```

This is an invocation payload for the Harness² MCP tool, not a shell command. After it returns an isolated candidate, inspect the candidate and only call `harness2_finish` with `action="accept"` after review; otherwise discard it. The Propose–Probe–Compose selector can rank candidates but is not a scientific oracle. A Harness² run was used to implement the audit-only slice; its winning worktree and test results were reviewed before application.

## Open questions

1. Which filename-derived groups correspond to the actual independent animal/biological specimen, and do multiple slides, sections, or magnifications belong to the same animal? Can a fresh, unexposed holdout or independent cohort be reserved after the historical test cohort's checkpoint-selection exposure?
2. Is there an existing source-record mapping for the possible cross-magnification parent-key overlap, and are original WSIs, tile coordinates, MPP-x/y, scanner identity, and stain/batch metadata available?
3. Which validation policy should replace the current test-loader checkpoint monitor for new runs, and what untouched specimen cohort is available for confirmation after prior exploratory use of the historical test set?
4. Which pathology encoder’s license, institutional access, input field of view, cohort provenance, and actual 12-GB GPU memory use are acceptable? Can derived vectors be stored and shared under its terms?
5. What biological endpoint and conditional treatment/diet analysis are identifiable in this cohort? Is pathologist review and/or an independent liver cohort feasible?
6. Which Darcy data generator/solver/version and coefficient-regime shift should be used, and should physics dependencies be isolated in an optional environment?
7. What predeclared cluster-support floor, stability/biology non-inferiority margin, and validation advancement threshold will stakeholders accept?

## Current boundary and next gate

The user has authorized the audit-only slice and stated that no fresh validation cohort is available. The audit is complete. **Do not infer specimen identity from the 30 parent-key candidates, regenerate/relabel the historical split, or describe any same-cohort result as confirmation.**

Further work is limited to analyses that can be clearly labeled exploratory on the existing cohort and do not alter the frozen JOIV evidence. New feature/model training, a different split assignment, or changes to checkpoint/evaluation behavior require an explicitly reviewed next-step plan. A confirmatory biological claim remains blocked until an independent holdout/cohort and the sample-identity mapping are established.

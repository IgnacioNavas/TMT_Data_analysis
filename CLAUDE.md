# Project: The MAPK/ERK signaling pathway crosstalk and regulation at phosphoproteome level

> Detailed module descriptions, measured results, session logs, future ideas and the full known-issues
> write-up live in **`additional_info.md`**. This file keeps only what is needed to work on the project.

## Project overview

This project studies how cells use phosphorylation of Ser/Thr/Tyr residues to transduce signals, with the
focus on regulation of the **MAPK/ERK pathway** and, secondarily, on **EGF–insulin crosstalk** at systems
level. Cell lines: hTERT-HME1 and HEK293T.

Protocol: cells grow in full media (**full**), are starved 2 h (**starve**), then stimulated with EGF,
insulin (INS) or both (EGFnINS) and collected at multiple time points. `full` and `starve` are the controls.

Lysates are measured by:
- **TMT-LC-MS/MS** — data-dependent acquisition (DDA)
- **LFQ-LC-MS/MS** — a DDA test set, then a diaPASEF method whose windows were optimised on that DDA data

All raw data analysed with **FragPipe v24.0**.

Mutant lines carry Ser/Thr/Tyr → Ala substitutions at regulatory MAPK/ERK sites to disrupt negative
feedback; they are stimulated with EGF only (plus full and starve controls).

## Datasets available

| key | path | cell lines | stimuli | time points (min) | protocol | reps |
|---|---|---|---|---|---|---|
| hme1_1 | `Experiment/hme1_1/` | hTERT-HME1 WT | 4.7 nM EGF, 10 nM INS, EGFnINS | 1, 2, 5, 10, 90 | TMT, DDA | 4 |
| **hme1_2** (main) | `Experiment/hme1_2/` | hTERT-HME1 WT | 1.57 nM EGF, 100 nM INS, EGFnINS | 2, 5, 10, 15, 90 | TMT, DDA | 4 |
| hek_1 | `Experiment/hek_1/` | HEK293T WT | 1.57 nM EGF, 100 nM INS, EGFnINS | 2, 5, 10, 15, 90 | TMT, DDA | 4 |
| hme1_mutants_test | `Experiment/hme1_mutants_test/` | WT, BRAF-S151A, GAB1-Y259A | 0.157 nM EGF | 2, 10, 25 (starve only) | LFQ, DDA | 2 |
| **hme1_diaPASEF** (hme1_lfq) | `Experiment/hme1_diaPASEF/` | 8 lines, see below | 0.157 nM EGF | 2, 5, 10, 15, 20, 30, 90 | LFQ, diaPASEF | 3 |

| proteomics_diaPASEF | `Experiment/proteomics_diaPASEF/` | same 8 lines as hme1_diaPASEF | 0.157 nM EGF | 15, 90 | LFQ proteome (no enrichment), diaPASEF | 3 |

All have full + starve controls unless noted. The proteome set is dominated by run depth: 29/95 runs
(first-day injections 26–57) are degraded and are to be re-injected — run list, measurements and origin in
`additional_info.md` §9 and `notebooks/02_qc/Proteomics_QC.ipynb`; `SOS1S1178A starve` has only 2 replicates.

- **hme1_2** is the main TMT working dataset. Clustered + kinase-annotated table (8723 sites):
  `notebooks/03_clustering/Data_clustered/20260715_hTERT_HEM1_2_processed_phPlus_clustered_kinasepred.tsv`.
- **hme1_diaPASEF** cell lines: 1 WT, 2 EGFR-T693A, 3 BRAF-S151A (biol. rep 1 = `BRAFS151A1`),
  4 SOS1-S1178A, 5 SHOC2-T71A, 6 BRAF-S151A (biol. rep 2 = `BRAFS151A2`), 7 GAB1-Y259A, 8 RPS6KA3-S375A.
  Files:
  - `Data/dia-quant-output/abundance_multi-site_MS2quant_None.tsv` — FragPipe DIA output (no normalisation)
  - `Data/Processed/20260818_peptide_MS2quant_None_transformed_nolimma.tsv` / `..._limma_pvalues.tsv` /
    `..._transformed_limma_phPlus.tsv` — uncorrected pipeline outputs
  - **`notebooks/01_preprocessing/Data_corrected/`** — artefact-corrected tables; the
    `..._transformed.tsv` is the drop-in replacement downstream, and
    `20260920_diaPASEF_corrected_transformed_limma.tsv` carries the limma statistics fitted on it
- External: MCF10A EGF time course (TMT; 2, 4, 8, 12 min; Feng Song et al.) in `External_Data/`.

**Where the data lives.** Full outputs stay under `Experiment/{dataset}/`. Everything in `data/` is a
**truncated development sample** (100–1000 rows) — never draw biological conclusions from it.

## Repository structure

```
src/                          Python (and R) modules — detailed per-module notes in additional_info.md §1
  column_spec.py              ColumnSpec — the standard way to select data columns
  transformations.py          run_all_transformations (TMT, one cell line per call),
                              run_diapasef_transformations (all diaPASEF lines in one pass),
                              merge_limma_results / merge_phosphoplus_info / merge_functional_score /
                              merge_signor_kinases, correct_channel_offsets (TMT), add_peak_timepoints
  filters.py                  Row filters incl. filter_by_ffdr (limma omnibus FFDR)
  QC.py                       QC library (missingness, CV, PCA, UMAP, limma summaries, replicate coverage,
                              cross-dataset profile correlation, peak-timing heterogeneity; section 8:
                              protein-level QC — run depth, abundance-dependent bias, PC vs run depth)
  plotting_functions.py       Time series, cluster, heatmap, fit-panel plots
  clustering.py               tslearn KMeans/KShape/KernelKMeans, quality metrics, fuzzy c-means
  adaptive_clustering.py      Divisive + agglomerative KMeans
  hierarchical_clustering.py  scipy linkage, tree QC, constrained sibling merging
  noise_aware_clustering.py   Replicate-noise model + replicate-split reproducibility vs null (diaPASEF)
  centroid_transfer.py        WT-centroid transfer to other cell lines, switching rates + nulls
  lfq_pretreatment.py         LFQ (DDA mutant) preprocessing
  lfq_diaPASED_pretreatment.py  diaPASEF preprocessing (typo in filename is the real name)
  diapasef_artefact_correction.py  Per-run charge / loading artefact detection + correction
  tmt_batch_correction.py     TMT plex effect + consensus channel correction (starve not assumed perfect,
                              median target), sample PCA + replicate-grouping metrics
  kinase_prediction.py        kinase_library top-5 kinases + percentiles from UniProt ±7 windows
  phosphosite_deconvolution.py  Multi-site peptides -> one `_dec` row per site; site x kinase matrix
  cluster_composition.py      Cluster labels vs annotations
  cluster_enrichment.py       Fisher per-cluster enrichment (BH-FDR)
  kinase_activity.py          (Weighted) KSEA; SIGNOR weights; cross-line and cross-condition comparison
  response_shapes.py          Shape classification, descriptors, per_site_sem
  curve_fitting.py            Anchored / soft-anchored log-time sigmoid, T50
  curvecurator_io.py          CurveCurator adapters (package not installed)
  dynamic_rpcst.py            Dynamic kinase–phosphosite network ILP (cvxpy + MILP solver)
  condition_prediction.py     Predict EGFnINS from EGF + INS (hme1_2 WT)
  timepoint_value.py          Envelope test + value of temporal resolution
  xgboost_model.py            ON HOLD
  utils.py                    Older helpers, partly superseded — prefer the newer modules
  r_utils.R, limma_common.R   Shared R infrastructure for the .rmd notebooks
  limma_tmt.R / limma_diapasef.R   TMT vs diaPASEF limma — ⚠️ never source both in one session
  batch_correction_diapasef.R, trendy_patterns.R   R helpers

notebooks/
  01_preprocessing/   TMT_dataset_preprocessing, TMT_plex_channel_correction ⭐, LFQ_dataset_preprocessing,
                      LFQ_diaPASEF, LFQ_diaPASEF_batch_effect_correction (writes the sample sheet batch_info.tsv),
                      limma_for_pvalues(.rmd, TMT), limma_for_pvalues_diapasef.rmd,
                      diaPASEF_full_correction ⭐ (all diaPASEF corrections + PCA, 2026-11-25),
                      diaPASEF_artefact_correction, limma_diapasef_corrected.R,
                      diaPASEF_correction_impact, batch_correction_diapasef, trendy_temporal_patterns,
                      Data_corrected/, tps_file_creator (LEGACY)
  02_qc/              MSMS_data_QC (TMT), diaPASEF_QC, Proteomics_QC (proteome diaPASEF), TMT_channel_offsets,
                      diaPASEF_profile_correlation,
                      WT_datasets_profile_correlation, Protein_peak_heterogeneity ⭐,
                      TMT_vs_diaPASEF_ratio_compression (TMT FC under-estimated ~15–50%), Results/
  03_clustering/      Clustering, Adaptive_clustering(_sweep), Hierarchical_clustering,
                      Fuzzy_cmeans_clustering, Clustering_mutant_cell_lines,
                      diaPASEF_WT_centroid_transfer ⭐, Autoencoder_clustering (exploratory),
                      clustering_method_decision.md ⭐ (READ BEFORE changing clustering), Data_clustered/
  04_visualization/   Plotting_time_series, Heatmaps, profiles_difference
  05_downstream/      kinase_prediction, kinase_matrix_deconvoluted_sites (weighted KSEA),
                      kinase_activity_across_cell_lines, kinase_activity_conditions_hme1_2 ⭐,
                      cluster_enrichment_and_kinase_activity, phosx_implementation (exploratory),
                      XGBoost_model (ON HOLD)
  06_sigmoids/        Sigmoid_fitting, Sigmoid_fitting_CurveCurator, Data_fitted/
  07_dynamics_RPCST/  dynamic_network_optimization_tutorial (+ _diapasef), dynamic_network_core_pathway
                      (+ _literature), dynamic_network_feedback_loops, network_comparison_cell_lines,
                      dynamic_network_compbinator; run output dirs
  08_ml/              01_condition_prediction ⭐, 02_candidate_classes, 03_value_of_temporal_resolution,
                      envelope_contrasts_limma.R, Results/
  scratch/            Throwaway

Experiment/{dataset}/  Data/ (FragPipe output, Processed/) and Results/
External_Data/         Metadata/ (UniProt sequences, PhosphoSitePlus, KSEA, SIGNOR, ...), Time_series/
data/                  Development samples only
Server/                Off-laptop clustering jobs
PhosX/, Claude_promts/ PhosX working dir; saved prompts
Old/                   Legacy — do not run
```

## Environment

Conda env **`TMT_Data_analysis`** (`~/miniconda3/envs/TMT_Data_analysis`), Python 3.10.20. Notebooks import
`from src.xxx import yyy`, so run them with the repo root on `sys.path` (relative data paths are written from
`notebooks/<folder>/`).

Installed: pandas 2.2.3, numpy 1.26.4, scipy 1.14.1, scikit-learn 1.6.1, tslearn 0.8.1, matplotlib 3.8.4,
plotly 6.9.0, xgboost 2.0.3, shap 0.49.1, kinase_library 1.5.1, umap-learn, matplotlib-venn.
**Not installed:** `hdbscan`, `tensorflow` / `torch` (autoencoder notebook), `scikit-fuzzy`, CurveCurator.

## Naming conventions and data structure

### Column naming scheme

```
{CellLine}_{DataType}_{Treatment}_{TimePoint}_{Replicate}
```

- **CellLine** — `WT`, `BRAFS151A`, `GAB1Y259A`, `MCF10A`, ...
- **DataType** — `transformation:quantity`
  - transformation: `raw` (detector intensity) or `log2`
  - quantity:
    - `abs` — per-replicate intensity (only type with a replicate suffix)
    - `mean`, `median`, `sd`, `cv` (%), `var`
    - `FC` — log2 fold change vs the starve control
    - `FFC` — vs the line's own **full** control, `log2:mean(t) − log2:mean(full)`
    - `wtFC` — (diaPASEF) vs the **WT** starve; equals `FC` for WT
    - `scaled` — FC scaled to [−1, 1], starve = 0
    - `zscore` — per-site z-score of the FC profile, per condition per cell line
    - `step` — `log2:FC(t_i) − log2:FC(t_i−1)`, named after the timepoint it arrives at; no `full`/`starve`
    - `pvalue`, `FDR`, `adjustedFDR` (−log10 FDR)
- **Treatment** — `EGF`, `INS`, `EGFnINS`
- **TimePoint** — `full`, `starve`, then minutes (`1`, `2`, `5`, ...)
- **Replicate** — `r1`…`r4`, `abs` columns only

```
WT_raw:abs_EGF_full_r1   WT_log2:FC_EGF_2   BRAFS151A_log2:mean_EGF_5   MCF10A_log2:abs_EGF_starve_r1
```

### Metadata columns

| Column | Description |
|---|---|
| `site` | `{site_index}~{modified_sequence}` (LFQ) or `ProteinName-Residue` (TMT) |
| `protein_name` | Protein name |
| `protein_Id` | UniProt accession — **lowercase `d`**, as on disk |
| `n:reps` | Replicates detected (LFQ: the minimum across samples). The diaPASEF table has **no** `n:reps` |
| `AScore` | Localization ambiguity score |

- **LFQ-specific** (`add_modification_metadata()`): `site_index`, `n_localized`, `STY_localized`,
  `other_localized`, `assigned_modifications_clean`, `sty_positions`.
- **PhosphoSitePlus**: `functional_score`, `ERK_motif`, `ON_FUNCTION`, `ON_PROCESS`, `ON_PROT_INTERACT`.
- **SIGNOR** (`merge_signor_kinases`, `*_complete_signor.tsv`): aligned `;`-lists `signor_kinase`,
  `signor_effect`, `signor_site`.
- **Kinase prediction** (`src/kinase_prediction.py`): `kinase_window`, `kinase_residue`, `uniprot_seq_match`,
  `predicted_kinase_1..5` and `_prob` (percentile 0–100). Single-localized sites only, NaN elsewhere.
- **FragPipe-derived** — keep them, filters and models use them: `description`, `protein_length`,
  `nrPeptides`, `nr_tryptic_peptides`, `peptide_index`, `peptide_seq`, `SequenceWindow`, `Start`, `End`,
  `startModSite`, `endModSite`, `PhosSites`, `NumPhos`, `LocalizedNumPhos`, `MaxPepProb`,
  `ReferenceIntensity`, `CON`, `REV`, `isotopeLabel`.
- **Cluster labels**: `{Algorithm}_cluster_{CellLine}_{Condition}_{transform}`. ⚠️ `KMeans_adaptive_*_EGF_*`
  labels were computed from **all three conditions jointly**; `KMeans_11_*` from EGF only.
- **Peak timing** (`add_peak_timepoints`): `{cell_line}_peak:FC_{condition}` / `peak:step_{condition}` —
  timepoint label (string) of the largest |log2:FC| / |log2:step|, `full`/`starve` excluded, ties to earliest.
  Computed for every site, so on non-responders it is noise.
- **Peak rise** (`add_peak_rise`, last section of both preprocessing notebooks, written as `*_peakrise.tsv`):
  `{cell_line}_peak:rise_{condition}` — largest step **arriving at or before** `peak:FC` with the **same
  sign** as the peak (the step that builds the maximum; `peak:step` can be the fall after it). NaN when a
  timepoint is missing in the series (`nan_on_gap=True`, used for diaPASEF; the TMT cell uses False).
  Usable as network activation time: `prepare_network_site_table(activation_metric="rise")` in
  `src/dynamic_rpcst.py` (prize metric stays `"FC"` / `"step"`).

All these annotation columns do not follow the data-column scheme, so `ColumnSpec.select()` ignores them.

### diaPASEF transformations — `run_diapasef_transformations()`

Parallel to the TMT chain: numeric timepoint sorting (20/30 min), all 8 lines in one pass with exact
cell-line matching (`BRAFS151A1` ≠ `BRAFS151A2`, `MIX_*` never selected). No starve → FC stays NaN (per site,
per line). **Deliberate difference from TMT:** `scaled` / `zscore` exclude `full` (and `starve` for zscore)
from the normalisation basis (`exclude_from_scale`, `exclude_from_zscore_basis`, `min_zscore_timepoints=3`);
columns are still written for every timepoint. `log2:wtFC` is added in its own notebook section.

### Limma statistics columns

`limma_for_pvalues.rmd` (TMT) fits `log2:abs ~ 0 + group + plex`; merged by `merge_limma_results`.

| Column | Test |
|---|---|
| `WT_log2:limmaFC_EGF_5` / `pvalue` / `FDR` / `adjustedFDR` | moderated *t*, timepoint vs starve; BH within each contrast |
| `WT_log2:Fpvalue_EGF_omnibus` / `FFDR` / `adjustedFFDR` | omnibus *F*: all timepoints of a condition vs starve (excludes `full`) |
| `WT_log2:FFDR_ALL_omnibus` | the same *F* over all conditions |

- OR-ing per-timepoint FDR columns has **no joint error control** — use the omnibus.
- NaN in a statistics column means **not tested**, never not significant.

**diaPASEF limma** (`limma_for_pvalues_diapasef.rmd`): same column names; one fit per cell line, EGF only
(`_ALL_omnibus` = `_EGF_omnibus`), design `~ 0 + group` unblocked by default, site filter by observation
counts (`MIN_OBS`). The omnibus F is NA if any timepoint was never observed. Unblocked `limmaFC` equals the
pipeline's `log2:FC`.

**On the corrected diaPASEF data** (`limma_diapasef_corrected.R`) there are three omnibus families:

| family | prefix | question | coverage |
|---|---|---|---|
| per line | `{cell_line}_log2:FFDR_EGF_omnibus` | responds in this line? | 24–32% |
| joint | `ANYLINE_...` | responds in any line? one model, all 216 runs | 12.9% |
| combined | `ANYLINEC_...` | same, Sidak over per-line p | 50.3% |

Use **`ANYLINEC`** to pick sites to compare between lines; `ANYLINE` only when a single model matters.
A re-fit without the bad BRAF1 run exists (`Data_corrected/20261020_..._dropBRAFS151A1_2r3_limma_pvalues.tsv`)
but is **not yet merged** into a transformed table.

### BRAF S151A duplicate (decided 2026-10-20)

`BRAFS151A1` and `BRAFS151A2` are **not** a null for "similar vs different": they differ in measurement
quality (BRAF1 is noisier; run `BRAFS151A1_raw:abs_EGF_2_r3` is bad and excluded). Use them as:
1. Two independent mutant lines, reported separately (BRAFS151A2 primary, BRAFS151A1 confirmation).
2. "Different from WT" decided by statistics: joint limma with cell line × time interaction vs WT, batch as
   block, plus an effect-size cutoff (e.g. |Δ log2 FC| ≥ 0.5, FDR < 0.05).
3. The BRAF1-vs-BRAF2 interaction test only as a **false-positive check** of that test.
4. Earlier verdicts calibrated against the BRAF null (WT-centroid transfer, RPCST/core-network comparisons,
   profile-correlation calibration) are **withdrawn**; their descriptive numbers stand.

### diaPASEF artefact correction (2026-09-19)

`diaPASEF_artefact_correction.ipynb` corrects (1) a charge-dependent enrichment loss (all three **WT 5-min**
runs hit — it faked mutant effects), (2) per-run loading offsets, measured within each cell line × timepoint
replicate group (`loading_scope="replicate_group"`; `"cell_line"` absorbs biology), and (3) excludes the failed
run `SHOC2T71A_raw:abs_EGF_starve_r3`. Not fixed: a length/hydrophobicity family (incl. **WT 15 min** — treat
WT 15-min features with suspicion). Use the `Data_corrected/` tables downstream; originals are untouched.

**One-notebook chain (2026-11-25): `diaPASEF_full_correction.ipynb`** runs failed-run exclusion (SHOC2 starve r3 +
BRAFS151A1 2 r3) → batch correction (`remove_batch_effect`, Python port of `limma::removeBatchEffect`, matches
the R output to 1e-14) → charge → replicate-group loading, from `20261008_..._None_renamed.tsv`, plus a
before/after run PCA. Three file sets in `Data_corrected/`, differing only in the charge correction. **Preferred:**
`20261125_diaPASEF_batch_chargeAB_loading_corrected_*` — two-tier (`correct_charge_two_tier`): A = every run vs its
own replicate group (technical only); B = only approved groups (`APPROVED_CHARGE_GROUPS`, default WT 5 min) vs the
other lines on stable sites. Other group-level charge patterns are kept as possible biology (detector still flags
SOS1 10 min and RPS6KA3 full, not approved). Older: `20261125_diaPASEF_batch_chargeTPref_loading_corrected_*` (its `_transformed` and `_transformed_limma` tables were
moved to `Experiment/hme1_diaPASEF/Data/Processed/`; reference = all lines at the same timepoint,
keeps charge patterns shared by every line, e.g. acidic sites low in `full` / high at 90 min) and
`20261125_diaPASEF_batch_charge_loading_corrected_*` (reference = the cell line, removes those shared patterns too).
TPref vs cell-line ref differ by a per-timepoint amount identical in every line (same mutant-vs-WT); both over-correct
WT 5 min on stable sites (+0.15) and remove line-specific patterns, so A+B changes mutant − WT by up to ~0.6 log2.
`_transformed` has step, wtFC, FFC, peak labels, peak:rise. **limma (2026-11-25)** for chargeAB and chargeTPref:
`..._limma_pvalues.tsv` (from `limma_diapasef_corrected.R` with LIMMA_INPUT=the `_transformed.tsv`) merged into
`..._transformed_limma.tsv` (section 7 of the notebook). Fitted on batch-corrected values (anti-conservative). No PSP / SIGNOR yet.
Batch is balanced (each cell line × timepoint has one run per batch).

### Filtering chain — clustering notebooks

`Clustering`, `Adaptive_clustering`, `Adaptive_clustering_sweep` share the same order, so partitions stay
ARI-comparable: `filter_by_nreps` → `filter_dynamics(mode="extremes")` → `filter_by_ffdr(combine="any")`
(`MAX_FFDR = None` skips it; `conditions=["_ALL_"]` uses the single all-condition omnibus; untested sites are
dropped).

## Analysis direction

Cluster WT temporal profiles, then transfer to mutants. **Decided: soft nearest-centroid transfer** (distance
+ assignment margin, calibrated against a WT split-half null, shared timepoints, amplitude-free
representation, within one platform — never TMT centroids onto LFQ data). Clustering method: KMeans
(`n_init` ≥ 25) per condition; the response space is a continuum, so clusters are a quantisation, not
discovered classes. The XGBoost classifier route is **on hold**. Details: `clustering_method_decision.md` and
`additional_info.md` §3.

## Current status

Built and running: TMT and diaPASEF preprocessing + limma, QC library, clustering (KMeans, adaptive,
hierarchical, fuzzy, noise-aware, WT-centroid transfer), kinase prediction + (weighted) KSEA, cluster
enrichment, sigmoid/T50 fitting, dynamic RPCST networks, EGFnINS condition-prediction (08_ml).

**Pending:**
- **TMT preprocessing fixes (highest priority):** no sample-loading normalisation, inert dynamics filter,
  z-score basis includes `full`, on-disk `fillna(0)` in `log2:abs` (see Known issues).
- Mutant-vs-WT statistics on diaPASEF (limma interaction test, BRAF pair as false-positive check);
  re-evaluate the withdrawn BRAF-null verdicts.
- Merge the drop-BRAF1-2r3 limma fit into a transformed table.
- Sigmoid fitting: exponential-difference model for transient sites; impulse model only on diaPASEF.
- PhosX integration (pre-processing stage); kinase prediction on full LFQ mutant data; INS/EGFnINS in
  LFQ preprocessing; LFQ-style filters in TMT preprocessing.

## Known issues

Full write-up: `additional_info.md` §6 and `clustering_method_decision.md` §1.

- **TMT (hme1_2) — no sample-loading normalisation.** Channel medians span ~1.1 log2 and shift the whole FC
  distribution. `correct_channel_offsets()` removes the random plex-to-plex part; the systematic part
  (EGF 5 min ≈ +0.29) cannot be separated from biology without a loading control. `normalization_boxplots()`
  cannot detect this.
  **Newer correction (2026-11-16):** `TMT_plex_channel_correction.ipynb` + `src/tmt_batch_correction.py`
  compare every channel (starve included) with the same channel in the other plexes and move the
  replicates to their median; its last cell writes `20261116_hTERT_HEM1_2_plexcorr_chcorr_{random,total}_*`.
  It supersedes `correct_channel_offsets()`, which assumed a perfect starve channel: starve of plex r3 is
  off by +0.15 and the old method turned that into a plex effect. The hme1_2 table has **no per-site plex
  effect** (already removed upstream); the plex-median gap is a different detected site set.
  Limma has not been re-run on the 20261116 tables yet.
- **`filter_dynamics(0.5, "extremes")` passes ~100% of TMT sites** — use `filter_by_ffdr`.
- **TMT `compute_zscore_fc()` standardises over `full` too** (`exclude_full=False`): `starve`/`full` carry ~26%
  of clustering variance. Fixed only on the diaPASEF side. All existing TMT clustering results carry it.
- **`.fillna(0)` on disk** in `Data_clustered/20260715_*.tsv`: `log2:abs` = 0.0 where `raw:abs` = 0. Derived
  stats are correct, but never recompute from `log2:abs` there.
- After median normalisation **BRAF S151 loses its EGF response** in hme1_2 — verify before interpreting it.
- diaPASEF: WT 15-min chromatography artefact not corrected; WT-vs-mutant "bigger WT network" must be
  checked against residual WT artefacts.
- `tps_file_creator.ipynb` and `Autoencoder_clustering.ipynb` are legacy (old column names / imports).
- `hdbscan_clustering()` fails (package not installed) and is not recommended.
- `src/__pycache__/*.pyc` is tracked in git.
- Biological marker QC not yet in `MSMS_data_QC.ipynb`.
- Sample-level UMAP separating duplicated full/starve samples is expected — use PCA for replicate QC.

## Important rules

- The BRAFS151A1 / BRAFS151A2 pair is **not** a null for "similar vs different" from WT. Treat them as two independent mutant lines; decide differences with statistics (limma interaction vs WT + effect size) and use the BRAF pair only as a false-positive check of that test. `BRAFS151A1_raw:abs_EGF_2_r3` is excluded. See "BRAF S151A duplicate"
- Always add docstrings to new functions explaining arguments and return values
- Add documentation to old code when editing it
- Never overwrite `.csv` or `.xlsx` files — always append a descriptive suffix or version tag to the output filename (e.g. `_reformatted`, `_filtered`)
- Use `ColumnSpec.select()` from `src/column_spec.py` for all data column selection — do not build column lists by hand with string matching
- Processed data files should be saved as `.tsv`
- If I ask you to move functions from one file to the other don't delete them from the original file, comment them with "#" so I can still compare the old functions with the new ones in the new file
- Never load data with `.fillna(0)` before running QC — missing values must remain as NaN so that QC functions can detect and report them correctly
- Never `.fillna(0)` a whole DataFrame that carries limma statistics columns (`pvalue`, `FDR`, `FFDR`, `limmaFC`, ...) — a site limma could not test carries NaN, and 0.0 reads as *perfectly significant*, so every untested site passes any FDR filter. Clustering may fill the **data** columns; the statistics columns must stay NaN
- `tps_file_creator.ipynb` is legacy code — do not edit or extend it without explicit instruction; if TPS analysis is needed, it must be rewritten using the current column naming convention and `ColumnSpec.select()`
- The XGBoost direction (`src/xgboost_model.py`, `notebooks/05_downstream/XGBoost_model.ipynb`) is **on hold** — do not extend it or wire it into other notebooks without asking first
- `Old/` and `notebooks/scratch/` are legacy / throwaway — never import from them and never treat their code as the current API
- Never use `data/` files for biological conclusions — they are truncated development samples; use the full tables under `Experiment/{dataset}/` or `notebooks/03_clustering/Data_clustered/`


## Code format

- Whenever a function is defined or called the format used to write it must be:
  function_name(var_1,
                var_2,
                var_n,)
- All functions when defined need to have the following description 
  """
  Description of what the function does

  Args:
    Arg1: description
    Arg2: description

  Returns:
    What it returns

  """

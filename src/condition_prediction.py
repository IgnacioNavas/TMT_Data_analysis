"""
Predicting the EGFnINS (co-stimulation) profile of a phosphosite from its EGF and INS profiles.

Used by `notebooks/08_ml/01_condition_prediction.ipynb` (hme1_2, WT only). Self-contained: it
imports the existing filters / ColumnSpec / per_site_sem / kinase-prediction / enrichment
functions but changes none of them.

Sections
  1. Loading and verification (required columns, log2:abs zero defect, plex structure)
  2. Kinase predictions (recomputed with src/kinase_prediction.py, cached)
  3. Site selection (existing filters, counts after every step)
  4. Matrices (X_A: EGF + INS log2:FC, Y: EGFnINS log2:FC, groups = protein)
  5. Noise ceiling (split-half reliability of the 4-plex target) and per-site SEM
  6. Cross-validation folds and metrics
  7. The model ladder: B0, B1, B1c, B2 (no fit), B3 Ridge, B4 XGBoost, M1 MLP (PyTorch)
  8. Stage B features (site biology on top of the profiles)
  9. Out-of-fold residuals, candidate lists, enrichment
 10. Figures

Everything that learns from data (scalers, medians, kinase vocabulary, hyperparameters, early
stopping) is fitted on the outer training fold only, so every prediction is out-of-fold (OOF).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.column_spec import ColumnSpec
from src.filters import (filter_by_ffdr,
                         filter_by_localization,
                         filter_by_nreps,
                         filter_contaminants,
                         filter_incomplete_timeseries,)
from src.response_shapes import per_site_sem

CELL_LINE = "WT"
CONDITIONS = ("EGF", "INS", "EGFnINS")
INPUT_CONDITIONS = ("EGF", "INS")
TARGET_CONDITION = "EGFnINS"
TIMEPOINTS = ("2", "5", "10", "15", "90")
REPLICATES = ("r1", "r2", "r3", "r4")
FFDR_COLUMN = "WT_log2:FFDR_ALL_omnibus"
KINASE_COLUMNS = ([f"predicted_kinase_{i}" for i in range(1, 6)]
                  + [f"predicted_kinase_{i}_prob" for i in range(1, 6)])
METADATA_COLUMNS = ("site", "protein_Id", "protein_name", "n:reps", "NumPhos", "LocalizedNumPhos",
                    "PhosSites", "peptide_seq", "Start", "CON", "REV",
                    "functional_score", "ERK_motif", "ON_FUNCTION", FFDR_COLUMN)
MODEL_ORDER = ("B0", "B1", "B1c", "B2", "B3", "B4", "M1")
FITTED_MODELS = ("B3", "B4", "M1")


# ═════════════════════════════════════════════════════════════════════════════════════════
# 1. Loading and verification
# ═════════════════════════════════════════════════════════════════════════════════════════

def _tp_of(column: str) -> str:
    """
    Timepoint field of a column that follows the project naming scheme.

    Args:
      column: Column name, e.g. 'WT_log2:FC_EGF_5'.

    Returns:
      The fourth underscore-delimited field ('5', 'starve', 'full').
    """
    return column.split("_")[3]


def condition_columns(df: pd.DataFrame,
                      data_type: str,
                      condition: str,
                      timepoints: Sequence[str] = TIMEPOINTS,
                      replicate: Optional[str] = None,) -> List[str]:
    """
    Columns of one condition in time order, selected with ColumnSpec.select().

    ColumnSpec matches the condition as a delimited substring ('_EGF_' does not match
    '_EGFnINS_'), then the timepoint field is matched exactly and the result is ordered by
    `timepoints` rather than by the on-disk column order.

    Args:
      df: Table following the naming convention.
      data_type: e.g. 'log2:FC', 'log2:abs', 'raw:abs'.
      condition: 'EGF', 'INS' or 'EGFnINS' (without underscores).
      timepoints: Timepoint labels to return, in this order.
      replicate: For per-replicate columns, the replicate suffix ('r1'); None = mean-level
        columns (replicate columns excluded).

    Returns:
      List of column names, one per timepoint present, in the order of `timepoints`.
    """
    selected = ColumnSpec.select(df,
                                 cell_lines=[CELL_LINE],
                                 data_type=data_type,
                                 conditions=[f"_{condition}_"],
                                 exclude_full=False,
                                 exclude_replicate_cols=replicate is None,)
    if replicate is not None:
        selected = [c for c in selected if c.endswith(f"_{replicate}")]
    by_tp = {_tp_of(c): c for c in selected}
    return [by_tp[t] for t in timepoints if t in by_tp]


def required_columns(header: Sequence[str],) -> List[str]:
    """
    Every column the analysis needs, resolved against a table header.

    Args:
      header: Column names of the candidate table.

    Returns:
      List of required column names (data columns built from the naming scheme plus the
      metadata, limma and PhosphoSitePlus columns). The kinase-prediction columns are not
      included: they are recomputed (section 2).
    """
    needed = list(METADATA_COLUMNS)
    for condition in CONDITIONS:
        needed += [f"{CELL_LINE}_log2:FC_{condition}_{t}" for t in ("starve",) + TIMEPOINTS]
        needed += [f"{CELL_LINE}_log2:sd_{condition}_{t}" for t in ("starve",) + TIMEPOINTS]
        for data_type in ("raw:abs", "log2:abs"):
            needed += [f"{CELL_LINE}_{data_type}_{condition}_{t}_{r}"
                       for t in ("starve",) + TIMEPOINTS for r in REPLICATES]
    return needed


def load_condition_table(path: Path,) -> tuple[pd.DataFrame, List[str]]:
    """
    Read only the columns the analysis needs from a processed hme1_2 table.

    Args:
      path: Processed hme1_2 .tsv (non-chcorr).

    Returns:
      Tuple (df, missing): the table with the available required columns, and the list of
      required columns absent from the file (empty when everything is there).
    """
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    needed = required_columns(header)
    missing = [c for c in needed if c not in header]
    df = pd.read_csv(path,
                     sep="\t",
                     usecols=[c for c in needed if c in header],
                     low_memory=False,)
    return df, missing


def fix_log2_abs_zeros(df: pd.DataFrame,) -> tuple[pd.DataFrame, int]:
    """
    Rebuild WT log2:abs from raw:abs with zeros -> NaN (the on-disk fillna(0) defect).

    In the 20260715 tables log2:abs is exactly 0.0 wherever raw:abs is 0; any replicate-level
    computation on such a table would treat "not measured" as log2 intensity 0. Rebuilding
    from raw:abs makes the step safe on any table. Asserts afterwards that no log2:abs cell is 0.

    Args:
      df: Table carrying WT raw:abs and log2:abs replicate columns.

    Returns:
      Tuple (df, n_changed): a copy with rebuilt log2:abs columns, and the number of cells
      whose value changed (0.0 -> NaN or otherwise).
    """
    out = df.copy()
    n_changed = 0
    for condition in CONDITIONS:
        for replicate in REPLICATES:
            raw_cols = condition_columns(out,
                                         "raw:abs",
                                         condition,
                                         timepoints=("starve",) + TIMEPOINTS,
                                         replicate=replicate,)
            for raw_col in raw_cols:
                log_col = raw_col.replace("_raw:abs_", "_log2:abs_")
                rebuilt = np.log2(out[raw_col].where(out[raw_col] > 0))
                if log_col in out:
                    old = out[log_col]
                    n_changed += int((~np.isclose(old, rebuilt, equal_nan=True)).sum())
                out[log_col] = rebuilt
    log_cols = [c for c in out.columns if c.startswith(f"{CELL_LINE}_log2:abs_")]
    assert not (out[log_cols] == 0.0).any().any(), "a log2:abs cell is still exactly 0.0"
    return out, n_changed


def plex_structure_report(df: pd.DataFrame,) -> pd.DataFrame:
    """
    Check that each replicate is one plex whose full / starve channel is shared by the arms.

    In hme1_2 the full and starve controls are one physical channel per plex, written out once
    per condition arm (`deduplicate_controls` in src/limma_tmt.R relies on this). If the three
    copies are identical, every condition's FC in plex r uses the SAME starve measurement.

    Args:
      df: Table with WT raw:abs replicate columns.

    Returns:
      DataFrame, one row per (control timepoint, replicate): whether the INS and EGFnINS
      copies equal the EGF copy, and the number of non-missing cells, plus the number of
      stimulation columns found per condition and replicate.
    """
    rows = []
    for timepoint in ("full", "starve"):
        for replicate in REPLICATES:
            base = f"{CELL_LINE}_raw:abs_EGF_{timepoint}_{replicate}"
            record = {"control": timepoint, "replicate": replicate, "present": base in df}
            if base in df:
                for condition in ("INS", "EGFnINS"):
                    other = f"{CELL_LINE}_raw:abs_{condition}_{timepoint}_{replicate}"
                    record[f"{condition}_identical"] = (other in df
                                                        and bool(np.allclose(df[base],
                                                                             df[other],
                                                                             equal_nan=True,)))
                record["n_measured"] = int(df[base].notna().sum())
            for condition in CONDITIONS:
                record[f"n_stim_cols_{condition}"] = len(condition_columns(df,
                                                                           "raw:abs",
                                                                           condition,
                                                                           replicate=replicate,))
            rows.append(record)
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 2. Kinase predictions (recomputed; the stored ones cover only 28.5% of the modelled sites)
# ═════════════════════════════════════════════════════════════════════════════════════════

def add_kinase_predictions(df: pd.DataFrame,
                           uniprot_path: Path,
                           cache_path: Optional[Path] = None,
                           top_n: int = 5,) -> tuple[pd.DataFrame, dict]:
    """
    Add kinase_residue, uniprot_seq_match and the top-N predicted kinases to single sites.

    Runs the existing src/kinase_prediction.py functions with the settings of
    `notebooks/05_downstream/kinase_prediction.ipynb` (TMT columns, ±7 window, top 5). Rows
    whose residue disagrees with UniProt get uniprot_seq_match = False and no prediction;
    rows without a window for another reason (protein not in UniProt, ...) get NaN.

    Args:
      df: Single-localized sites (LocalizedNumPhos == 1), indexed uniquely, with protein_Id,
        PhosSites, peptide_seq and Start.
      uniprot_path: UniProt TSV with Entry / Sequence.
      cache_path: Optional .tsv; when it exists and covers every site of df, it is read
        instead of re-running the prediction; otherwise it is (re)written after predicting.
      top_n: Number of ranked kinases per site.

    Returns:
      Tuple (df, report): df with the annotation columns added (aligned on 'site'), and the
      window-building report plus 'from_cache'.
    """
    annotation = ["kinase_residue", "uniprot_seq_match"] + KINASE_COLUMNS
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_csv(cache_path, sep="\t", low_memory=False)
        if df["site"].isin(cached["site"]).all():
            out = df.drop(columns=[c for c in annotation if c in df], errors="ignore")
            out = out.merge(cached[["site"] + annotation], on="site", how="left")
            out.index = df.index
            return out, {"from_cache": True, "cache": str(cache_path)}
    from src.kinase_prediction import (add_kinase_windows,
                                       default_columns,
                                       load_uniprot_sequences,
                                       predict_top_kinases,)
    seq_lookup = load_uniprot_sequences(uniprot_path)
    columns = default_columns(df, "TMT")
    windows, report = add_kinase_windows(df,
                                         seq_lookup,
                                         columns,)
    predicted = predict_top_kinases(windows,
                                    top_n=top_n,)
    out = df.copy()
    for column in annotation:
        numeric = column.endswith("_prob")
        out[column] = pd.Series(np.nan, index=out.index, dtype=float if numeric else object)
        out.loc[predicted.index, column] = predicted[column].astype(float if numeric else object)
    # residue mismatches get no window but are a UniProt disagreement: flag them False
    from src.kinase_prediction import parse_single_phosphosite
    lookup = {k: v for k, v in seq_lookup.items()}
    for idx in out.index.difference(predicted.index):
        parsed = parse_single_phosphosite(out.at[idx, columns["position"]])
        sequence = lookup.get(out.at[idx, columns["protein_id"]])
        if parsed and isinstance(sequence, str) and parsed[1] <= len(sequence) \
                and sequence[parsed[1] - 1] != parsed[0]:
            out.at[idx, "uniprot_seq_match"] = False
    report["from_cache"] = False
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        out[["site"] + annotation].to_csv(cache_path, sep="\t", index=False)
    return out, report


# ═════════════════════════════════════════════════════════════════════════════════════════
# 3. Site selection
# ═════════════════════════════════════════════════════════════════════════════════════════

def select_sites(df: pd.DataFrame,
                 max_ffdr: float = 0.05,
                 min_reps: int = 3,) -> tuple[pd.DataFrame, Dict[str, int]]:
    """
    Steps 1-5 of the site selection, with the existing filters; counts after every step.

    1. contaminants / decoys (filter_contaminants);
    2. single-localized: filter_by_localization(LocalizedNumPhos >= 1) plus NumPhos == 1
       (together: exactly one phosphate, localized);
    3. n:reps >= min_reps (filter_by_nreps);
    4. responsive: filter_by_ffdr on WT_log2:FFDR_ALL_omnibus < max_ffdr (NaN dropped);
    5. complete profiles: no NaN in the 15 log2:FC columns (filter_incomplete_timeseries;
       full excluded, starve is identically 0).
    Step 6 (uniprot_seq_match) needs the kinase predictions and is done by drop_seq_mismatch.

    Args:
      df: Loaded table.
      max_ffdr: Omnibus FFDR threshold.
      min_reps: Minimum n:reps.

    Returns:
      Tuple (selected, counts) with counts keyed by step name.
    """
    counts = {"loaded": len(df)}
    out = filter_contaminants(df)
    counts["1_no_contaminants"] = len(out)
    out = filter_by_localization(out,
                                 min_localized=1,
                                 loc_col="LocalizedNumPhos",)
    out = out[out["NumPhos"] == 1].copy()
    counts["2_single_localized"] = len(out)
    out = filter_by_nreps(out,
                          min_reps=min_reps,)
    counts[f"3_nreps_ge_{min_reps}"] = len(out)
    out = filter_by_ffdr(out,
                         cell_lines=[CELL_LINE],
                         conditions=["_ALL_"],
                         max_ffdr=max_ffdr,)
    counts[f"4_FFDR_ALL_lt_{max_ffdr}"] = len(out)
    out = filter_incomplete_timeseries(out,
                                       cell_lines=[CELL_LINE],
                                       conditions=[f"_{c}_" for c in CONDITIONS],
                                       data_type="log2:FC",
                                       exclude_full=True,
                                       max_missing=0,)
    counts["5_complete_profiles"] = len(out)
    return out, counts


def drop_seq_mismatch(df: pd.DataFrame,
                      counts: Dict[str, int],) -> tuple[pd.DataFrame, Dict[str, int]]:
    """
    Step 6: drop sites whose peptide disagrees with UniProt (uniprot_seq_match == False).

    Args:
      df: Selected sites with the kinase-prediction columns.
      counts: Running counts dict from select_sites (updated in place and returned).

    Returns:
      Tuple (df, counts).
    """
    mismatch = df["uniprot_seq_match"].astype(object).eq(False)
    counts["6_uniprot_seq_match_not_False"] = int((~mismatch).sum())
    counts["6_dropped_seq_mismatch"] = int(mismatch.sum())
    return df.loc[~mismatch].copy(), counts


# ═════════════════════════════════════════════════════════════════════════════════════════
# 4. Matrices
# ═════════════════════════════════════════════════════════════════════════════════════════

def build_matrices(df: pd.DataFrame,) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, int]:
    """
    X_A (EGF + INS log2:FC, 10 columns), Y (EGFnINS log2:FC, 5 columns) and the CV groups.

    Args:
      df: Selected sites, uniquely indexed by 'site'.

    Returns:
      Tuple (X_A, Y, groups, n_multi): X_A and Y as DataFrames indexed by site; groups = the
      first accession of protein_Id; n_multi = rows whose protein_Id held several accessions.
    """
    x_cols = []
    for condition in INPUT_CONDITIONS:
        x_cols += condition_columns(df,
                                    "log2:FC",
                                    condition,)
    y_cols = condition_columns(df,
                               "log2:FC",
                               TARGET_CONDITION,)
    assert len(x_cols) == 10 and len(y_cols) == 5, (x_cols, y_cols)
    X = df.set_index("site")[x_cols].astype(float)
    Y = df.set_index("site")[y_cols].astype(float)
    accession = df["protein_Id"].astype(str)
    multi = accession.str.contains(r"[;,|]")
    groups = accession.str.split(r"[;,|]").str[0].to_numpy()
    return X, Y, groups, int(multi.sum())


# ═════════════════════════════════════════════════════════════════════════════════════════
# 5. Noise ceiling and per-site SEM
# ═════════════════════════════════════════════════════════════════════════════════════════

def replicate_fold_changes(df: pd.DataFrame,
                           condition: str = TARGET_CONDITION,) -> Dict[str, pd.DataFrame]:
    """
    Plex-level fold changes, FC_r(t) = log2:abs(t, r) - log2:abs(starve, r).

    Each plex's own starve is used (one physical channel per plex, see plex_structure_report).

    Args:
      df: Selected sites with rebuilt log2:abs columns.
      condition: Condition whose profile is decomposed.

    Returns:
      Dict replicate -> DataFrame (sites x timepoints) indexed by site.
    """
    out = {}
    for replicate in REPLICATES:
        cols = condition_columns(df,
                                 "log2:abs",
                                 condition,
                                 timepoints=("starve",) + TIMEPOINTS,
                                 replicate=replicate,)
        block = df.set_index("site")[cols]
        block.columns = [_tp_of(c) for c in cols]
        out[replicate] = block[list(TIMEPOINTS)].sub(block["starve"], axis=0)
    return out


SPLITS = ((("r1", "r2"), ("r3", "r4")),
          (("r1", "r3"), ("r2", "r4")),
          (("r1", "r4"), ("r2", "r3")),)


def noise_ceiling(df: pd.DataFrame,
                  observed: pd.DataFrame,
                  condition: str = TARGET_CONDITION,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split-half reliability of the 4-plex target: the R² a perfect model could reach.

    For each split of the four plexes into two pairs, the half-means h1, h2 of the plex-level
    FC are compared across sites at each timepoint:
      r_half       Pearson correlation of h1 and h2;
      reliability  Spearman-Brown 2 r_half / (1 + r_half), the reliability of the 4-plex mean
                   = the ceiling R²;
      rmse_floor   SD(h1 - h2) / 2, the noise SD of the 4-plex mean = the RMSE floor.
    A site with one plex missing keeps a single replicate in that half; a site with an empty
    half is skipped for that split. Pooled over timepoints: reliability weighted by the
    across-site variance of the observed target (matching how the pooled R² is defined in
    fold_metrics), RMSE floor as the root mean square over timepoints.

    Args:
      df: Selected sites with rebuilt log2:abs columns.
      observed: The modelled target (sites x timepoints), used for the pooling weights.
      condition: Target condition.

    Returns:
      Tuple (per_split, summary): per_split has one row per (split, timepoint) incl. 'pooled'
      with r_half, reliability, rmse_floor, n_sites, n_skipped; summary averages the three
      splits (mean and SD across splits) per timepoint.
    """
    fc = replicate_fold_changes(df,
                                condition,)
    weights = observed.var(axis=0, ddof=1).to_numpy()
    rows = []
    for half_a, half_b in SPLITS:
        name = f"{''.join(r[1] for r in half_a)}|{''.join(r[1] for r in half_b)}"
        rel_t, floor_t = [], []
        for j, timepoint in enumerate(TIMEPOINTS):
            h1 = pd.concat([fc[r][timepoint] for r in half_a], axis=1).mean(axis=1)
            h2 = pd.concat([fc[r][timepoint] for r in half_b], axis=1).mean(axis=1)
            ok = h1.notna() & h2.notna()
            r_half = float(np.corrcoef(h1[ok], h2[ok])[0, 1])
            reliability = 2 * r_half / (1 + r_half)
            floor = float((h1[ok] - h2[ok]).std(ddof=1) / 2)
            rel_t.append(reliability)
            floor_t.append(floor)
            rows.append({"split": name, "timepoint": timepoint, "r_half": r_half,
                         "reliability": reliability, "rmse_floor": floor,
                         "n_sites": int(ok.sum()), "n_skipped": int((~ok).sum())})
        rows.append({"split": name, "timepoint": "pooled", "r_half": np.nan,
                     "reliability": float(np.sum(np.array(rel_t) * weights) / weights.sum()),
                     "rmse_floor": float(np.sqrt(np.mean(np.square(floor_t)))),
                     "n_sites": np.nan, "n_skipped": np.nan})
    per_split = pd.DataFrame(rows)
    summary = (per_split.groupby("timepoint", sort=False)[["r_half", "reliability", "rmse_floor"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return per_split, summary.reset_index()


def starve_free_floor(df: pd.DataFrame,
                      observed: pd.DataFrame,
                      condition: str = TARGET_CONDITION,) -> pd.DataFrame:
    """
    Noise of the target WITHOUT its starve channel: the floor a model could reach by learning
    to cancel the starve noise it shares with the inputs.

    Within a plex, EGF, INS and EGFnINS fold changes subtract the same starve channel, so the
    starve part of the target noise is also present in the inputs and can be predicted. The
    remaining, unpredictable noise is that of the timepoint channel alone: SD(h1 - h2) / 2 of
    the half-means of log2:abs at that timepoint (a constant plex loading offset shifts h1 - h2
    but does not change its SD across sites). Expressed as an R² ceiling: 1 - floor² / Var(y_t).
    Averaged over the three plex splits; pooled like noise_ceiling.

    Args:
      df: Selected sites with rebuilt log2:abs columns.
      observed: Modelled target (sites x timepoints).
      condition: Target condition.

    Returns:
      DataFrame with timepoint (incl. 'pooled'), rmse_floor_starve_free,
      ceiling_r2_starve_free and starve_channel_sd (the noise SD of the 4-plex starve mean).
    """
    s = df.set_index("site")
    def half_sd(timepoint: str) -> float:
        """
        Mean over splits of SD(h1 - h2) / 2 for one channel.

        Args:
          timepoint: Timepoint label ('starve' or a stimulation time).

        Returns:
          Noise SD of the 4-plex mean of that channel.
        """
        values = []
        for half_a, half_b in SPLITS:
            h1 = s[[f"{CELL_LINE}_log2:abs_{condition}_{timepoint}_{r}" for r in half_a]].mean(axis=1)
            h2 = s[[f"{CELL_LINE}_log2:abs_{condition}_{timepoint}_{r}" for r in half_b]].mean(axis=1)
            ok = h1.notna() & h2.notna()
            values.append(float((h1[ok] - h2[ok]).std(ddof=1) / 2))
        return float(np.mean(values))
    starve_sd = half_sd("starve")
    var = observed.var(axis=0, ddof=1)
    rows = []
    for timepoint in TIMEPOINTS:
        floor = half_sd(timepoint)
        rows.append({"timepoint": timepoint, "rmse_floor_starve_free": floor,
                     "ceiling_r2_starve_free": 1 - floor ** 2 / var[observed.columns[TIMEPOINTS.index(timepoint)]],
                     "starve_channel_sd": starve_sd})
    table = pd.DataFrame(rows)
    weights = var.to_numpy()
    rows.append({"timepoint": "pooled",
                 "rmse_floor_starve_free": float(np.sqrt(np.mean(table["rmse_floor_starve_free"] ** 2))),
                 "ceiling_r2_starve_free": float(np.sum(table["ceiling_r2_starve_free"] * weights) / weights.sum()),
                 "starve_channel_sd": starve_sd})
    return pd.DataFrame(rows)


def target_sem(df: pd.DataFrame,) -> pd.DataFrame:
    """
    Per-site measurement SEM of the EGFnINS log2:FC at each timepoint.

    Calls per_site_sem(target='FC') with its defaults (prior_df=2.0, min_n=3): the SEM of
    mean(t) - mean(starve), moderated toward the median variance.

    Args:
      df: Selected sites with WT log2:sd and log2:abs EGFnINS columns.

    Returns:
      DataFrame (sites x timepoints) indexed by site; NaN where a timepoint has < 3 replicates.
    """
    times = np.array([float(t) for t in TIMEPOINTS])
    sem = per_site_sem(df,
                       times,
                       cell_line=CELL_LINE,
                       condition=f"_{TARGET_CONDITION}_",
                       data_type="log2:FC",
                       target="FC",)
    return pd.DataFrame(sem,
                        index=df["site"].to_numpy(),
                        columns=list(TIMEPOINTS),)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 6. Folds and metrics
# ═════════════════════════════════════════════════════════════════════════════════════════

def make_outer_folds(groups: np.ndarray,
                     n_splits: int = 5,
                     seed: int = 42,) -> np.ndarray:
    """
    Grouped K-fold assignment: every site of a protein lands in the same fold.

    Uses GroupKFold(shuffle=True, random_state=seed) when the installed scikit-learn supports
    it, else shuffles the unique groups with the seed and deals them out round-robin.

    Args:
      groups: Group label per site (protein accession).
      n_splits: Number of outer folds.
      seed: Random seed.

    Returns:
      Integer array, the test fold (0..n_splits-1) of each site.
    """
    from sklearn.model_selection import GroupKFold
    import inspect
    fold = np.full(len(groups), -1)
    if "shuffle" in inspect.signature(GroupKFold).parameters:
        splitter = GroupKFold(n_splits=n_splits,
                              shuffle=True,
                              random_state=seed,)
        for k, (_, test) in enumerate(splitter.split(np.zeros(len(groups)), groups=groups)):
            fold[test] = k
    else:
        rng = np.random.default_rng(seed)
        unique = rng.permutation(pd.unique(groups))
        mapping = {g: i % n_splits for i, g in enumerate(unique)}
        fold = np.array([mapping[g] for g in groups])
    return fold


def fold_metrics(y_true: np.ndarray,
                 y_pred: np.ndarray,) -> Dict[str, float]:
    """
    RMSE and R² per timepoint and pooled.

    R² = 1 - SSE / SST with SST around each timepoint's own mean, so the pooled R² is the
    variance-weighted average of the per-timepoint R² (consistent with the pooled ceiling).

    Args:
      y_true: Observed (n, 5).
      y_pred: Predicted (n, 5).

    Returns:
      Dict with rmse_{tp}, r2_{tp}, rmse_pooled, r2_pooled.
    """
    out = {}
    resid = y_true - y_pred
    sse = np.sum(resid ** 2, axis=0)
    sst = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    for j, timepoint in enumerate(TIMEPOINTS):
        out[f"rmse_{timepoint}"] = float(np.sqrt(sse[j] / len(y_true)))
        out[f"r2_{timepoint}"] = float(1 - sse[j] / sst[j])
    out["rmse_pooled"] = float(np.sqrt(sse.sum() / resid.size))
    out["r2_pooled"] = float(1 - sse.sum() / sst.sum())
    return out


# ═════════════════════════════════════════════════════════════════════════════════════════
# 7. The model ladder
# ═════════════════════════════════════════════════════════════════════════════════════════

def predict_b0(X: pd.DataFrame,) -> np.ndarray:
    """
    B0: EGFnINS = EGF ("EGF dominates").

    Args:
      X: X_A (EGF then INS columns, 5 each).

    Returns:
      (n, 5) prediction.
    """
    return X.iloc[:, :5].to_numpy()


def predict_b1(X: pd.DataFrame,) -> np.ndarray:
    """
    B1: EGFnINS = EGF + INS (additivity on the log2 scale).

    Args:
      X: X_A.

    Returns:
      (n, 5) prediction.
    """
    return X.iloc[:, :5].to_numpy() + X.iloc[:, 5:].to_numpy()


def predict_b2(X: pd.DataFrame,) -> np.ndarray:
    """
    B2: at each timepoint the EGF or INS value with the larger |value|, sign kept.

    Args:
      X: X_A.

    Returns:
      (n, 5) prediction.
    """
    egf, ins = X.iloc[:, :5].to_numpy(), X.iloc[:, 5:].to_numpy()
    return np.where(np.abs(egf) >= np.abs(ins), egf, ins)


def fit_predict_b1c(X_train: pd.DataFrame,
                    Y_train: pd.DataFrame,
                    X_test: pd.DataFrame,) -> np.ndarray:
    """
    B1c: additivity on per-timepoint centred profiles.

    Subtract the training-fold median of every (condition, timepoint) column from EGF, INS
    and EGFnINS, predict centred EGFnINS = centred EGF + centred INS, add the EGFnINS
    training median back. Removes the global per-timepoint shift of the unnormalised data,
    which B1 would otherwise count twice.

    Args:
      X_train: Training X_A.
      Y_train: Training target.
      X_test: Test X_A.

    Returns:
      (n_test, 5) prediction.
    """
    x_med = X_train.median().to_numpy()
    y_med = Y_train.median().to_numpy()
    centred = X_test.to_numpy() - x_med
    return centred[:, :5] + centred[:, 5:] + y_med


def fit_predict_ridge(X_train: np.ndarray,
                      Y_train: np.ndarray,
                      g_train: np.ndarray,
                      X_test: np.ndarray,
                      alphas: Sequence[float] = tuple(np.logspace(-3, 3, 13)),) -> tuple[np.ndarray, dict]:
    """
    B3: StandardScaler + multi-output Ridge, alpha by inner grouped 3-fold CV.

    Args:
      X_train: Training features.
      Y_train: Training target (n, 5).
      g_train: Training groups (inner CV is grouped too).
      X_test: Test features.
      alphas: Grid of regularisation strengths.

    Returns:
      Tuple (prediction, info) with info = {'alpha', 'coef' (5 x p, in input units),
      'intercept'}.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
    search = GridSearchCV(pipe,
                          {"ridge__alpha": list(alphas)},
                          cv=GroupKFold(n_splits=3),
                          scoring="neg_mean_squared_error",)
    search.fit(X_train,
               Y_train,
               groups=g_train,)
    best = search.best_estimator_
    scale = best.named_steps["scale"].scale_
    coef = best.named_steps["ridge"].coef_ / scale
    intercept = best.named_steps["ridge"].intercept_ - coef @ best.named_steps["scale"].mean_
    return best.predict(X_test), {"alpha": float(search.best_params_["ridge__alpha"]),
                                  "coef": coef, "intercept": intercept}


def fit_predict_xgb(X_train: np.ndarray,
                    Y_train: np.ndarray,
                    g_train: np.ndarray,
                    X_test: np.ndarray,
                    seed: int = 42,
                    depths: Sequence[int] = (2, 3, 5),
                    n_jobs: int = 4,) -> tuple[np.ndarray, dict]:
    """
    B4: one XGBRegressor per timepoint; depth and number of trees chosen on an inner split.

    For each timepoint: a 20% grouped inner validation split (GroupShuffleSplit), one model per
    depth with early stopping (2000 trees max, patience 50); the depth with the lowest
    validation RMSE wins, and a final model with that depth and its best number of trees is
    refitted on the whole outer training fold. No scaling: trees split on thresholds, which do
    not depend on the units of a feature.

    Args:
      X_train: Training features (NaN allowed).
      Y_train: Training target (n, 5).
      g_train: Training groups.
      X_test: Test features.
      seed: Random seed.
      depths: Candidate max_depth values.
      n_jobs: Threads per model.

    Returns:
      Tuple (prediction, info) with info = {'models': list of 5 fitted regressors,
      'depth': list, 'n_trees': list}.
    """
    from sklearn.model_selection import GroupShuffleSplit
    from xgboost import XGBRegressor
    common = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  random_state=seed, n_jobs=n_jobs, tree_method="hist")
    inner_tr, inner_va = next(GroupShuffleSplit(n_splits=1,
                                                test_size=0.2,
                                                random_state=seed,).split(X_train, groups=g_train))
    preds, models, chosen_depth, chosen_trees = [], [], [], []
    for j in range(Y_train.shape[1]):
        best = None
        for depth in depths:
            model = XGBRegressor(n_estimators=2000,
                                 max_depth=depth,
                                 early_stopping_rounds=50,
                                 **common,)
            model.fit(X_train[inner_tr],
                      Y_train[inner_tr, j],
                      eval_set=[(X_train[inner_va], Y_train[inner_va, j])],
                      verbose=False,)
            score = model.best_score
            if best is None or score < best[0]:
                best = (score, depth, model.best_iteration + 1)
        final = XGBRegressor(n_estimators=best[2],
                             max_depth=best[1],
                             **common,)
        final.fit(X_train,
                  Y_train[:, j],
                  verbose=False,)
        preds.append(final.predict(X_test))
        models.append(final)
        chosen_depth.append(best[1])
        chosen_trees.append(best[2])
    return np.column_stack(preds), {"models": models, "depth": chosen_depth, "n_trees": chosen_trees}


def torch_available() -> bool:
    """
    Whether PyTorch can be imported.

    Args:
      None.

    Returns:
      True when `import torch` succeeds.
    """
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def fit_predict_mlp(X_train: np.ndarray,
                    Y_train: np.ndarray,
                    g_train: np.ndarray,
                    X_test: np.ndarray,
                    seeds: Sequence[int] = (0, 1, 2, 3, 4),
                    hidden: int = 64,
                    dropout: float = 0.1,
                    lr: float = 1e-3,
                    weight_decay: float = 1e-4,
                    batch_size: int = 128,
                    max_epochs: int = 1000,
                    patience: int = 30,
                    split_seed: int = 42,) -> tuple[np.ndarray, dict]:
    """
    M1: MLP p -> 64 -> 64 -> 5 (ReLU, dropout), ensemble over seeds.

    X and each target column are standardised on the training fold; predictions are mapped
    back to log2 units. Training: Adam, MSE, mini-batches, early stopping on a 20% grouped
    inner validation split with the best weights restored. The prediction is the mean of the
    seed models. CPU only.

    Args:
      X_train: Training features (no NaN).
      Y_train: Training target (n, 5).
      g_train: Training groups.
      X_test: Test features.
      seeds: One model per seed.
      hidden: Width of both hidden layers.
      dropout: Dropout probability after each hidden layer.
      lr: Adam learning rate.
      weight_decay: L2 penalty in Adam.
      batch_size: Mini-batch size.
      max_epochs: Upper bound on epochs.
      patience: Epochs without validation improvement before stopping.
      split_seed: Seed of the inner validation split.

    Returns:
      Tuple (prediction, info) with info = {'curves': {seed: (train_loss, val_loss)},
      'best_epoch': {seed: int}, 'seed_predictions': (n_seeds, n_test, 5)}.
    """
    import torch
    from torch import nn
    from sklearn.model_selection import GroupShuffleSplit
    torch.set_num_threads(4)
    inner_tr, inner_va = next(GroupShuffleSplit(n_splits=1,
                                                test_size=0.2,
                                                random_state=split_seed,).split(X_train, groups=g_train))
    x_mu, x_sd = X_train.mean(axis=0), X_train.std(axis=0)
    x_sd[x_sd == 0] = 1.0
    y_mu, y_sd = Y_train.mean(axis=0), Y_train.std(axis=0)
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    xs = to_t((X_train - x_mu) / x_sd)
    ys = to_t((Y_train - y_mu) / y_sd)
    xt = to_t((X_test - x_mu) / x_sd)
    curves, best_epochs, seed_preds = {}, {}, []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = nn.Sequential(nn.Linear(X_train.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout),
                            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                            nn.Linear(hidden, Y_train.shape[1]))
        optimiser = torch.optim.Adam(net.parameters(),
                                     lr=lr,
                                     weight_decay=weight_decay,)
        loss_fn = nn.MSELoss()
        x_tr, y_tr, x_va, y_va = xs[inner_tr], ys[inner_tr], xs[inner_va], ys[inner_va]
        generator = torch.Generator().manual_seed(seed)
        best_val, best_state, best_epoch, waited = np.inf, None, 0, 0
        train_curve, val_curve = [], []
        for epoch in range(max_epochs):
            net.train()
            order = torch.randperm(len(x_tr), generator=generator)
            total = 0.0
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                optimiser.zero_grad()
                loss = loss_fn(net(x_tr[idx]), y_tr[idx])
                loss.backward()
                optimiser.step()
                total += float(loss) * len(idx)
            net.eval()
            with torch.no_grad():
                val = float(loss_fn(net(x_va), y_va))
            train_curve.append(total / len(x_tr))
            val_curve.append(val)
            if val < best_val - 1e-6:
                best_val, best_epoch, waited = val, epoch, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
                if waited >= patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            seed_preds.append(net(xt).numpy() * y_sd + y_mu)
        curves[seed] = (train_curve, val_curve)
        best_epochs[seed] = best_epoch
    seed_preds = np.stack(seed_preds)
    return seed_preds.mean(axis=0), {"curves": curves, "best_epoch": best_epochs,
                                     "seed_predictions": seed_preds}


# ═════════════════════════════════════════════════════════════════════════════════════════
# 8. Stage B features
# ═════════════════════════════════════════════════════════════════════════════════════════

def _erk_motif_value(value) -> float:
    """
    Binary ERK motif from the PhosphoSitePlus merge ('True', 'False', 'False|True', NaN).

    Args:
      value: Raw ERK_motif cell.

    Returns:
      1.0 if any part is True, 0.0 if all parts are False, NaN when missing.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    parts = [p.strip().lower() for p in str(value).split("|")]
    return 1.0 if "true" in parts else 0.0


def stage_b_features(meta_train: pd.DataFrame,
                     meta_test: pd.DataFrame,
                     top_k: int = 30,) -> tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Site-biology features, with the kinase vocabulary learned on the training fold only.

    Features: kinase_residue one-hot (S/T/Y); for each of the top_k kinases most frequent
    among predicted_kinase_1..5 in the training fold, its percentile when it is in the site's
    top 5, else 0 (NaN when the site has no prediction at all); ERK_motif (binary, NaN when
    missing); functional_score and its missing-indicator; ON_FUNCTION not-null flag.

    Args:
      meta_train: Training rows with the metadata columns.
      meta_test: Test rows.
      top_k: Kinase vocabulary size.

    Returns:
      Tuple (F_train, F_test, vocabulary). NaN is kept (XGBoost handles it; Ridge / MLP go
      through impute_with_indicators).
    """
    names = meta_train[[f"predicted_kinase_{i}" for i in range(1, 6)]].stack().astype(str)
    vocabulary = names.value_counts().index[:top_k].tolist()

    def build(meta: pd.DataFrame) -> pd.DataFrame:
        """
        Feature frame for one set of rows.

        Args:
          meta: Rows with the metadata columns.

        Returns:
          DataFrame of stage-B features indexed like meta.
        """
        out = pd.DataFrame(index=meta.index)
        for residue in ("S", "T", "Y"):
            out[f"residue_{residue}"] = (meta["kinase_residue"] == residue).astype(float)
        has_pred = meta["predicted_kinase_1"].notna()
        for kinase in vocabulary:
            value = np.zeros(len(meta))
            for i in range(1, 6):
                hit = (meta[f"predicted_kinase_{i}"].astype(str) == kinase).to_numpy()
                value = np.where(hit, meta[f"predicted_kinase_{i}_prob"].astype(float), value)
            out[f"kin_{kinase}"] = np.where(has_pred, value, np.nan)
        out["ERK_motif"] = meta["ERK_motif"].map(_erk_motif_value).astype(float)
        out["functional_score"] = meta["functional_score"].astype(float)
        out["functional_score_missing"] = meta["functional_score"].isna().astype(float)
        out["ON_FUNCTION_known"] = meta["ON_FUNCTION"].notna().astype(float)
        return out

    return build(meta_train), build(meta_test), vocabulary


def impute_with_indicators(F_train: pd.DataFrame,
                           F_test: pd.DataFrame,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Training-median imputation plus a missing-indicator per column that has NaN in training.

    Args:
      F_train: Training features.
      F_test: Test features.

    Returns:
      Tuple (F_train, F_test) without NaN.
    """
    medians = F_train.median()
    with_nan = [c for c in F_train.columns if F_train[c].isna().any()]
    tr, te = F_train.copy(), F_test.copy()
    for column in with_nan:
        if not column.endswith("_missing"):
            tr[f"{column}_isna"] = tr[column].isna().astype(float)
            te[f"{column}_isna"] = te[column].isna().astype(float)
    tr = tr.fillna(medians).fillna(0.0)
    te = te.fillna(medians).fillna(0.0)
    return tr, te


# ═════════════════════════════════════════════════════════════════════════════════════════
# Runner
# ═════════════════════════════════════════════════════════════════════════════════════════

def run_ladder(X_A: pd.DataFrame,
               Y: pd.DataFrame,
               groups: np.ndarray,
               folds: np.ndarray,
               models: Sequence[str],
               stage: str = "A",
               meta: Optional[pd.DataFrame] = None,
               top_k: int = 30,
               seed: int = 42,
               mlp_seeds: Sequence[int] = (0, 1, 2, 3, 4),
               verbose: bool = True,) -> dict:
    """
    Out-of-fold predictions and per-fold metrics for a set of models on fixed outer folds.

    Stage 'A' uses X_A only. Stage 'B' appends the site-biology features of stage_b_features
    (kinase vocabulary rebuilt in every training fold); Ridge and MLP get median imputation +
    missing indicators, XGBoost gets the NaN as is. Baselines B0-B2 / B1c ignore stage B.

    Args:
      X_A: EGF + INS log2:FC (sites x 10), indexed by site.
      Y: EGFnINS log2:FC (sites x 5), same index.
      groups: Protein group per site.
      folds: Outer test-fold id per site (make_outer_folds).
      models: Model ids from MODEL_ORDER to run.
      stage: 'A' or 'B'.
      meta: For stage B, the metadata rows indexed by site (same order as X_A).
      top_k: Kinase vocabulary size (stage B).
      seed: Seed for XGBoost and inner splits.
      mlp_seeds: MLP ensemble seeds.
      verbose: Print one line per fold and model.

    Returns:
      Dict with 'oof' (model -> DataFrame sites x timepoints), 'metrics' (tidy per-fold
      table), 'ridge' (fold -> info), 'xgb' (fold -> info, with test rows for SHAP), 'mlp'
      (fold -> info), 'feature_names' (fold -> list).
    """
    y = Y.to_numpy()
    oof = {m: np.full(y.shape, np.nan) for m in models}
    records, ridge_info, xgb_info, mlp_info, feature_names = [], {}, {}, {}, {}
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        Xtr_df, Xte_df = X_A.iloc[tr], X_A.iloc[te]
        if stage == "B":
            F_tr, F_te, _ = stage_b_features(meta.iloc[tr],
                                             meta.iloc[te],
                                             top_k=top_k,)
            Xb_tr = pd.concat([Xtr_df, F_tr.set_index(Xtr_df.index)], axis=1)
            Xb_te = pd.concat([Xte_df, F_te.set_index(Xte_df.index)], axis=1)
            Ximp_tr, Ximp_te = impute_with_indicators(Xb_tr,
                                                      Xb_te,)
        else:
            Xb_tr, Xb_te, Ximp_tr, Ximp_te = Xtr_df, Xte_df, Xtr_df, Xte_df
        feature_names[k] = {"xgb": list(Xb_tr.columns), "dense": list(Ximp_tr.columns)}
        for model in models:
            if model == "B0":
                pred = predict_b0(Xte_df)
            elif model == "B1":
                pred = predict_b1(Xte_df)
            elif model == "B2":
                pred = predict_b2(Xte_df)
            elif model == "B1c":
                pred = fit_predict_b1c(Xtr_df,
                                       Y.iloc[tr],
                                       Xte_df,)
            elif model == "B3":
                pred, info = fit_predict_ridge(Ximp_tr.to_numpy(),
                                               y[tr],
                                               groups[tr],
                                               Ximp_te.to_numpy(),)
                ridge_info[k] = info
            elif model == "B4":
                pred, info = fit_predict_xgb(Xb_tr.to_numpy(dtype=float),
                                             y[tr],
                                             groups[tr],
                                             Xb_te.to_numpy(dtype=float),
                                             seed=seed,)
                info["X_test"] = Xb_te
                xgb_info[k] = info
            elif model == "M1":
                pred, info = fit_predict_mlp(Ximp_tr.to_numpy(dtype=float),
                                             y[tr],
                                             groups[tr],
                                             Ximp_te.to_numpy(dtype=float),
                                             seeds=mlp_seeds,
                                             split_seed=seed,)
                mlp_info[k] = info
            else:
                raise ValueError(f"unknown model {model!r}")
            oof[model][te] = pred
            metrics = fold_metrics(y[te],
                                   pred,)
            records.append({"model": model, "stage": stage, "fold": int(k), "n_test": int(te.sum()),
                            **metrics})
            if verbose:
                print(f"  stage {stage} fold {k} {model:4s} RMSE {metrics['rmse_pooled']:.3f} "
                      f"R2 {metrics['r2_pooled']:.3f}")
    oof_frames = {m: pd.DataFrame(v, index=Y.index, columns=list(TIMEPOINTS)) for m, v in oof.items()}
    return {"oof": oof_frames, "metrics": pd.DataFrame(records), "ridge": ridge_info,
            "xgb": xgb_info, "mlp": mlp_info, "feature_names": feature_names}


def tidy_metrics(metrics: pd.DataFrame,) -> pd.DataFrame:
    """
    Long format of the per-fold metrics: one row per model, stage, fold and timepoint.

    Args:
      metrics: The 'metrics' table of run_ladder (possibly several stages concatenated).

    Returns:
      DataFrame with model, stage, fold, timepoint (incl. 'pooled'), RMSE, R2.
    """
    rows = []
    for _, r in metrics.iterrows():
        for timepoint in list(TIMEPOINTS) + ["pooled"]:
            rows.append({"model": r["model"], "stage": r["stage"], "fold": r["fold"],
                         "timepoint": timepoint, "RMSE": r[f"rmse_{timepoint}"], "R2": r[f"r2_{timepoint}"]})
    return pd.DataFrame(rows)


def summarise_metrics(metrics: pd.DataFrame,) -> pd.DataFrame:
    """
    Mean and SD across outer folds of the pooled RMSE and R², per model and stage.

    Args:
      metrics: Concatenated run_ladder metrics.

    Returns:
      DataFrame indexed by (stage, model) with rmse_mean, rmse_sd, r2_mean, r2_sd.
    """
    g = metrics.groupby(["stage", "model"], sort=False)
    return pd.DataFrame({"rmse_mean": g["rmse_pooled"].mean(), "rmse_sd": g["rmse_pooled"].std(),
                         "r2_mean": g["r2_pooled"].mean(), "r2_sd": g["r2_pooled"].std()})


# ═════════════════════════════════════════════════════════════════════════════════════════
# 9. Residuals, candidate lists, enrichment
# ═════════════════════════════════════════════════════════════════════════════════════════

def residual_table(Y: pd.DataFrame,
                   prediction: pd.DataFrame,
                   sem: pd.DataFrame,
                   model: str,) -> pd.DataFrame:
    """
    OOF residuals scaled by measurement noise, and an approximate per-site chi-square test.

    z_t = (observed - predicted) / SEM_t; Q = sum of z_t² over the timepoints with a SEM;
    p from chi-square with that many degrees of freedom (5 when complete); BH-FDR across sites.
    Approximate: the SEM rests on 3-4 moderated replicates and model uncertainty is ignored,
    so use p / FDR as a ranking with a rough threshold.

    Args:
      Y: Observed EGFnINS log2:FC (sites x 5).
      prediction: OOF prediction, same shape and index.
      sem: Per-site SEM (target_sem), same index.
      model: Model id, used in the column names.

    Returns:
      DataFrame indexed by site: resid_{tp}, z_{tp}, Q, df, p, FDR (column names prefixed
      with the model id).
    """
    resid = Y - prediction.to_numpy()
    sem = sem.reindex(Y.index)
    z = resid / sem.to_numpy()
    q = (z ** 2).sum(axis=1, min_count=1)
    dof = z.notna().sum(axis=1)
    p = pd.Series(stats.chi2.sf(q, dof), index=Y.index).where(dof > 0)
    fdr = pd.Series(np.nan, index=Y.index)
    ok = p.notna()
    fdr[ok] = stats.false_discovery_control(p[ok].to_numpy())
    out = pd.DataFrame(index=Y.index)
    for j, timepoint in enumerate(TIMEPOINTS):
        out[f"{model}_resid_{timepoint}"] = resid.iloc[:, j]
        out[f"{model}_z_{timepoint}"] = z.iloc[:, j]
    out[f"{model}_Q"] = q
    out[f"{model}_df"] = dof
    out[f"{model}_p"] = p
    out[f"{model}_FDR"] = fdr
    return out


def additivity_label(Y: pd.DataFrame,
                     prediction: pd.DataFrame,) -> pd.Series:
    """
    Sub- / super-additive / opposite at the timepoint of the largest |prediction|.

    For B1 the prediction is EGF + INS, so this is the timepoint of the largest |EGF + INS|;
    for B1c it is the centred additive prediction. Sub-additive = same sign, |observed| <
    |predicted|; super-additive = same sign, larger; opposite = different sign.

    Args:
      Y: Observed target.
      prediction: Additive prediction (B1 or B1c OOF).

    Returns:
      Series of labels indexed by site, plus the timepoint used, as 'label@tp'.
    """
    pred = prediction.to_numpy()
    obs = Y.to_numpy()
    j = np.abs(pred).argmax(axis=1)
    p = pred[np.arange(len(pred)), j]
    o = obs[np.arange(len(obs)), j]
    label = np.where(np.sign(p) != np.sign(o), "opposite",
                     np.where(np.abs(o) < np.abs(p), "sub-additive", "super-additive"))
    tps = np.array(TIMEPOINTS)[j]
    return pd.Series([f"{a}@{b}" for a, b in zip(label, tps)], index=Y.index)


def candidate_list(sites: pd.DataFrame,
                   X_A: pd.DataFrame,
                   Y: pd.DataFrame,
                   prediction: pd.DataFrame,
                   residuals: pd.DataFrame,
                   model: str,
                   fdr_cut: float = 0.1,
                   label: Optional[pd.Series] = None,) -> pd.DataFrame:
    """
    Sites whose OOF residual exceeds their noise at FDR < fdr_cut, with their profiles.

    Args:
      sites: Selected-site metadata indexed by site (protein_name, protein_Id).
      X_A: Observed EGF and INS profiles.
      Y: Observed EGFnINS profile.
      prediction: OOF prediction of the model.
      residuals: residual_table output for the model.
      model: Model id.
      fdr_cut: FDR threshold.
      label: Optional additivity label (B1 / B1c).

    Returns:
      DataFrame sorted by Q (largest first) with site, protein_name, protein_Id, residuals,
      z, Q, p, FDR, label, the observed EGF / INS / EGFnINS and the predicted EGFnINS.
    """
    keep = residuals.index[residuals[f"{model}_FDR"] < fdr_cut]
    out = sites.loc[keep, ["protein_name", "protein_Id"]].copy()
    out = out.join(residuals.loc[keep])
    if label is not None:
        out[f"{model}_label"] = label.loc[keep]
    out = out.join(X_A.loc[keep]).join(Y.loc[keep])
    predicted = prediction.loc[keep].copy()
    predicted.columns = [f"{model}_pred_EGFnINS_{t}" for t in TIMEPOINTS]
    out = out.join(predicted)
    return out.sort_values(f"{model}_Q", ascending=False).rename_axis("site").reset_index()


def candidate_enrichment(meta: pd.DataFrame,
                         is_candidate: pd.Series,
                         min_count: int = 5,) -> pd.DataFrame:
    """
    Fisher enrichment of predicted kinases and the ERK motif among candidate sites.

    Uses src/cluster_enrichment.py with a two-level label column cp_candidate
    ('candidate' / 'non-candidate') over the modelled sites. Only the 'candidate' rows of
    the result are returned (the non-candidate rows are their mirror image).

    Args:
      meta: Modelled sites indexed by site, with predicted_kinase_* and ERK_motif.
      is_candidate: Boolean Series indexed by site.
      min_count: Minimum annotated sites per category.

    Returns:
      Enrichment table (category, counts, odds_ratio, log2_enrichment, p_value, q_value).
    """
    from src.cluster_enrichment import cluster_enrichment, kinase_membership
    labels = pd.Series(np.where(is_candidate.reindex(meta.index).fillna(False), "candidate",
                                "non-candidate"), index=meta.index, name="cp_candidate")
    kin = kinase_membership(meta)
    erk = meta["ERK_motif"].map(_erk_motif_value)
    motif = pd.DataFrame({"ERK_motif": erk == 1.0}, index=meta.index)[erk.notna()]
    tables = []
    for membership, family in ((kin, "kinase"), (motif, "motif")):
        result = cluster_enrichment(labels,
                                    membership,
                                    min_count=min_count,)
        result["family"] = family
        tables.append(result)
    out = pd.concat(tables, ignore_index=True)
    return out[out["cluster"] == "candidate"].sort_values("p_value").reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 10. Figures
# ═════════════════════════════════════════════════════════════════════════════════════════

MODEL_COLORS = {"B0": "#9ca3af", "B1": "#6b7280", "B1c": "#374151", "B2": "#a78bfa",
                "B3": "#2563eb", "B4": "#16a34a", "M1": "#dc2626"}


def _save(fig, path: Optional[Path]) -> None:
    """
    Save a figure as PNG when a path is given.

    Args:
      fig: Matplotlib figure.
      path: Output path or None.

    Returns:
      None.
    """
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_model_comparison(summary: pd.DataFrame,
                          ceiling: pd.DataFrame,
                          starve_free: Optional[pd.DataFrame] = None,
                          path: Optional[Path] = None,):
    """
    Figure 1: pooled OOF RMSE and R² per model, stage A and B side by side, with the ceiling.

    Args:
      summary: summarise_metrics output.
      ceiling: noise_ceiling summary (timepoint 'pooled' row used).
      starve_free: Optional starve_free_floor output, drawn as a dotted second reference.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    pooled = ceiling.set_index("timepoint").loc["pooled"]
    free = starve_free.set_index("timepoint").loc["pooled"] if starve_free is not None else None
    models = [m for m in MODEL_ORDER if m in summary.index.get_level_values("model")]
    stages = list(dict.fromkeys(summary.index.get_level_values("stage")))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.8 / len(stages)
    for ax, (metric, label) in zip(axes, (("rmse", "pooled RMSE (log2)"), ("r2", "pooled R²"))):
        for s, stage in enumerate(stages):
            vals = [summary.loc[(stage, m), f"{metric}_mean"] if (stage, m) in summary.index else np.nan for m in models]
            errs = [summary.loc[(stage, m), f"{metric}_sd"] if (stage, m) in summary.index else np.nan for m in models]
            x = np.arange(len(models)) + (s - (len(stages) - 1) / 2) * width
            ax.bar(x, vals, width, yerr=errs, capsize=3, label=f"stage {stage}",
                   color=[MODEL_COLORS[m] for m in models], alpha=1.0 if s == 0 else 0.5,
                   edgecolor="black", linewidth=0.5)
        line = pooled["rmse_floor_mean"] if metric == "rmse" else pooled["reliability_mean"]
        ax.axhline(line, color="black", ls="--", lw=1,
                   label="RMSE floor (noise)" if metric == "rmse" else "ceiling R² (reliability)")
        if free is not None:
            ax.axhline(free["rmse_floor_starve_free"] if metric == "rmse" else free["ceiling_r2_starve_free"],
                       color="black", ls=":", lw=1.2,
                       label="starve-free floor" if metric == "rmse" else "starve-free ceiling")
        ax.set_xticks(range(len(models)), models)
        ax.set_ylabel(label)
        if metric == "r2":
            ax.set_ylim(min(0, np.nanmin(summary["r2_mean"]) - 0.05), 1)
        ax.legend(fontsize=8)
    fig.suptitle("Model comparison (mean ± SD over outer folds; light bars = stage B)")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_r2_per_timepoint(metrics_long: pd.DataFrame,
                          ceiling: pd.DataFrame,
                          stage: str = "A",
                          starve_free: Optional[pd.DataFrame] = None,
                          path: Optional[Path] = None,):
    """
    Figure 2: R² per timepoint per model (mean over folds) with the per-timepoint ceiling.

    Args:
      metrics_long: tidy_metrics output.
      ceiling: noise_ceiling summary.
      stage: Stage to plot.
      starve_free: Optional starve_free_floor output, drawn as a dotted second ceiling.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    data = metrics_long[(metrics_long["stage"] == stage) & (metrics_long["timepoint"] != "pooled")]
    mean = data.groupby(["model", "timepoint"])["R2"].mean().unstack()[list(TIMEPOINTS)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(TIMEPOINTS))
    for model in [m for m in MODEL_ORDER if m in mean.index]:
        ax.plot(x, mean.loc[model], marker="o", color=MODEL_COLORS[model], label=model)
    ceil = ceiling.set_index("timepoint").loc[list(TIMEPOINTS), "reliability_mean"]
    ax.plot(x, ceil, color="black", ls="--", marker="_", ms=14, label="ceiling R²")
    if starve_free is not None:
        free = starve_free.set_index("timepoint").loc[list(TIMEPOINTS), "ceiling_r2_starve_free"]
        ax.plot(x, free, color="black", ls=":", marker="_", ms=14, label="starve-free ceiling")
    ax.set_xticks(x, [f"{t} min" for t in TIMEPOINTS])
    ax.set_ylabel("OOF R²")
    ax.set_ylim(min(-0.2, np.nanmin(mean.values) - 0.05), 1)
    ax.axhline(0, color="grey", lw=0.6)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"R² per timepoint, stage {stage}")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_observed_vs_predicted(Y: pd.DataFrame,
                               prediction: pd.DataFrame,
                               model: str,
                               path: Optional[Path] = None,):
    """
    Figure 3: observed vs OOF-predicted EGFnINS log2:FC, one panel per timepoint.

    Args:
      Y: Observed target.
      prediction: OOF prediction of the model.
      model: Model id (title).
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(TIMEPOINTS), figsize=(18, 3.8), sharex=True, sharey=True)
    lim = np.nanpercentile(np.abs(Y.to_numpy()), 99.8)
    for j, (ax, timepoint) in enumerate(zip(axes, TIMEPOINTS)):
        obs, pred = Y.iloc[:, j].to_numpy(), prediction.iloc[:, j].to_numpy()
        ax.scatter(pred, obs, s=3, alpha=0.3, color=MODEL_COLORS.get(model, "C0"))
        ax.plot([-lim, lim], [-lim, lim], color="black", lw=0.8)
        r2 = 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)
        ax.set_title(f"{timepoint} min, R² {r2:.2f}")
        ax.set_xlabel("predicted")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    axes[0].set_ylabel("observed EGFnINS log2 FC")
    fig.suptitle(f"Observed vs out-of-fold predicted, {model}")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_performance_by_amplitude(Y: pd.DataFrame,
                                  predictions: Dict[str, pd.DataFrame],
                                  path: Optional[Path] = None,) -> tuple:
    """
    Figure 4: RMSE per bin of observed max |EGFnINS log2:FC|, per model.

    Args:
      Y: Observed target.
      predictions: Model id -> OOF prediction.
      path: Optional PNG path.

    Returns:
      Tuple (figure, table of RMSE and n per bin and model).
    """
    import matplotlib.pyplot as plt
    amp = Y.abs().max(axis=1)
    bins = pd.cut(amp, [0, 0.5, 1, 2, np.inf], right=False, labels=["<0.5", "0.5-1", "1-2", ">2"])
    rows = []
    for model, pred in predictions.items():
        se = ((Y - pred.to_numpy()) ** 2).mean(axis=1)
        for b in bins.cat.categories:
            m = bins == b
            rows.append({"model": model, "bin": b, "n": int(m.sum()), "RMSE": float(np.sqrt(se[m].mean()))})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    cats = list(bins.cat.categories)
    width = 0.8 / len(predictions)
    for i, model in enumerate(predictions):
        sub = table[table["model"] == model].set_index("bin").loc[cats]
        ax.bar(np.arange(len(cats)) + (i - (len(predictions) - 1) / 2) * width, sub["RMSE"], width,
               color=MODEL_COLORS.get(model, f"C{i}"), label=model)
    n = table.drop_duplicates("bin").set_index("bin").loc[cats, "n"]
    ax.set_xticks(range(len(cats)), [f"{c}\n(n={n[c]})" for c in cats])
    ax.set_xlabel("observed max |EGFnINS log2 FC|")
    ax.set_ylabel("RMSE (log2)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Error by response amplitude")
    fig.tight_layout()
    _save(fig, path)
    return fig, table


def ridge_coefficient_table(ridge_info: dict,
                            feature_names: Sequence[str],) -> pd.DataFrame:
    """
    Mean (over outer folds) Ridge coefficients in log2 input units, inputs x outputs.

    Args:
      ridge_info: run_ladder()['ridge'] of stage A.
      feature_names: The 10 X_A column names.

    Returns:
      DataFrame (inputs x EGFnINS timepoints) plus 'intercept' as the last row; columns
      carry '_sd' companions with the SD across folds.
    """
    coefs = np.stack([info["coef"] for info in ridge_info.values()])          # folds x 5 x p
    intercepts = np.stack([info["intercept"] for info in ridge_info.values()])
    names = [c.replace(f"{CELL_LINE}_log2:FC_", "") for c in feature_names]
    mean = pd.DataFrame(coefs.mean(axis=0).T, index=names, columns=[f"EGFnINS_{t}" for t in TIMEPOINTS])
    sd = pd.DataFrame(coefs.std(axis=0).T, index=names, columns=[f"EGFnINS_{t}_sd" for t in TIMEPOINTS])
    mean.loc["intercept"] = intercepts.mean(axis=0)
    sd.loc["intercept"] = intercepts.std(axis=0)
    return mean.join(sd)


def plot_ridge_coefficients(table: pd.DataFrame,
                            path: Optional[Path] = None,):
    """
    Figure 5: heatmap of the Ridge coefficients (10 inputs x 5 outputs), annotated.

    Args:
      table: ridge_coefficient_table output.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    values = table.drop(index="intercept")[[f"EGFnINS_{t}" for t in TIMEPOINTS]]
    lim = np.abs(values.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(values.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_xticks(range(values.shape[1]), [f"{t} min" for t in TIMEPOINTS])
    ax.set_yticks(range(values.shape[0]), values.index)
    ax.set_xlabel("EGFnINS output")
    ax.axhline(4.5, color="black", lw=1)
    fig.colorbar(im, ax=ax, fraction=0.046, label="coefficient (log2 per log2)")
    intercept = table.loc["intercept", [f"EGFnINS_{t}" for t in TIMEPOINTS]].to_numpy()
    ax.set_title("Ridge integration rule (mean over folds)\nintercepts: "
                 + ", ".join(f"{v:+.2f}" for v in intercept), fontsize=10)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_learning_curves(mlp_info: dict,
                         fold: int = 0,
                         path: Optional[Path] = None,):
    """
    Figure 6: MLP train and validation loss per epoch, one outer fold, every seed.

    Args:
      mlp_info: run_ladder()['mlp'].
      fold: Outer fold to show.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    info = mlp_info[fold]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (seed, (train, val)) in enumerate(info["curves"].items()):
        ax.plot(train, color=f"C{i}", lw=1, alpha=0.6, label=f"seed {seed} train")
        ax.plot(val, color=f"C{i}", lw=1.6, ls="--", label=f"seed {seed} val")
        ax.axvline(info["best_epoch"][seed], color=f"C{i}", lw=0.6, ls=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (standardised targets)")
    ax.set_yscale("log")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"MLP learning curves, outer fold {fold} (dotted = restored best epoch)")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_q_distribution(residuals: Dict[str, pd.DataFrame],
                        path: Optional[Path] = None,) -> tuple:
    """
    Figure 7: distribution of the residual statistic Q against chi-square(5).

    Args:
      residuals: Model id -> residual_table output.
      path: Optional PNG path.

    Returns:
      Tuple (figure, table of the observed vs expected count of Q above the chi-square 95th
      and 99th percentiles per model).
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    qmax = 60
    grid = np.linspace(0.01, qmax, 400)
    rows = []
    for model, table in residuals.items():
        q = table[f"{model}_Q"][table[f"{model}_df"] == 5].dropna()
        ax.hist(np.clip(q, 0, qmax), bins=120, range=(0, qmax), density=True, histtype="step",
                lw=1.5, color=MODEL_COLORS.get(model), label=f"{model} (n={len(q)})")
        for level in (0.95, 0.99):
            cut = stats.chi2.ppf(level, 5)
            rows.append({"model": model, "chi2_quantile": level, "observed_above": int((q > cut).sum()),
                         "expected_above": round((1 - level) * len(q), 1),
                         "excess": round(int((q > cut).sum()) - (1 - level) * len(q), 1)})
    ax.plot(grid, stats.chi2.pdf(grid, 5), color="black", lw=1.2, ls="--", label="χ²(5)")
    ax.set_xlabel("Q = Σ z²  (clipped at 60)")
    ax.set_ylabel("density")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.3)
    ax.legend(fontsize=8)
    ax.set_title("Residuals in units of measurement noise vs the pure-noise expectation")
    fig.tight_layout()
    _save(fig, path)
    return fig, pd.DataFrame(rows)


def plot_example_profiles(candidates: pd.DataFrame,
                          model: str,
                          replicate_fc: Optional[Dict[str, Dict[str, pd.DataFrame]]] = None,
                          n: int = 12,
                          path: Optional[Path] = None,):
    """
    Figure 8: observed EGF, INS, EGFnINS and the predicted EGFnINS for the top candidates.

    Args:
      candidates: candidate_list output (sorted by Q).
      model: Model whose prediction is drawn.
      replicate_fc: Optional {condition: replicate_fold_changes(...)} for replicate points.
      n: Number of sites.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    top = candidates.head(n)
    ncols = 4
    nrows = int(np.ceil(len(top) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True, squeeze=False)
    x = np.arange(len(TIMEPOINTS) + 1)
    colors = {"EGF": "#2563eb", "INS": "#f59e0b", "EGFnINS": "#111827"}
    for ax, (_, row) in zip(axes.ravel(), top.iterrows()):
        for condition in CONDITIONS:
            y = [0.0] + [row[f"{CELL_LINE}_log2:FC_{condition}_{t}"] for t in TIMEPOINTS]
            ax.plot(x, y, marker="o", ms=3, color=colors[condition], label=condition,
                    lw=2 if condition == "EGFnINS" else 1.2)
            if replicate_fc is not None and condition in replicate_fc:
                for rep in replicate_fc[condition].values():
                    if row["site"] in rep.index:
                        ax.scatter(x[1:], rep.loc[row["site"]].to_numpy(), s=6, color=colors[condition], alpha=0.35)
        pred = [0.0] + [row[f"{model}_pred_EGFnINS_{t}"] for t in TIMEPOINTS]
        ax.plot(x, pred, ls="--", color="#dc2626", lw=1.6, label=f"predicted ({model})")
        ax.axhline(0, color="grey", lw=0.5)
        name = str(row["protein_name"])
        residue = str(row["site"]).split("~")[0].split("_")[-1] if "~" in str(row["site"]) else str(row["site"])
        ax.set_title(f"{name} {residue}  FDR {row[f'{model}_FDR']:.1e}", fontsize=9)
    for ax in axes.ravel()[len(top):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xticks(x, ["starve"] + list(TIMEPOINTS))
    axes[0, 0].legend(fontsize=7)
    fig.supylabel("log2 FC vs starve")
    fig.suptitle(f"Top {len(top)} rule-breaking sites ({model}); dots = plex-level FC")
    fig.tight_layout()
    _save(fig, path)
    return fig


def shap_summaries(xgb_info: dict,
                   max_display: int = 15,
                   path: Optional[Path] = None,):
    """
    Figure 9: SHAP summaries of the stage-B XGBoost models, one panel per timepoint.

    SHAP values are computed with TreeExplainer on each outer fold's OOF test rows and
    stacked across folds, so every site is explained by a model that did not see it.

    Args:
      xgb_info: run_ladder(stage='B')['xgb'].
      max_display: Features shown per panel.
      path: Optional PNG path.

    Returns:
      Tuple (figure, DataFrame of mean |SHAP| per feature and timepoint).
    """
    import matplotlib.pyplot as plt
    import shap
    names = list(next(iter(xgb_info.values()))["X_test"].columns)
    importance = {}
    fig, axes = plt.subplots(1, len(TIMEPOINTS), figsize=(5 * len(TIMEPOINTS), 6))
    for j, timepoint in enumerate(TIMEPOINTS):
        values, data = [], []
        for info in xgb_info.values():
            X_test = info["X_test"].reindex(columns=names)
            explainer = shap.TreeExplainer(info["models"][j])
            values.append(explainer.shap_values(X_test.to_numpy(dtype=float)))
            data.append(X_test)
        sv = np.vstack(values)
        Xd = pd.concat(data)
        importance[timepoint] = np.abs(sv).mean(axis=0)
        plt.sca(axes[j])
        shap.summary_plot(sv, Xd, feature_names=[n.replace(f"{CELL_LINE}_log2:FC_", "") for n in names],
                          max_display=max_display, show=False, plot_size=None, color_bar=j == len(TIMEPOINTS) - 1)
        axes[j].set_title(f"EGFnINS {timepoint} min", fontsize=10)
        axes[j].tick_params(labelsize=7)
    fig.tight_layout()
    _save(fig, path)
    table = pd.DataFrame(importance, index=[n.replace(f"{CELL_LINE}_log2:FC_", "") for n in names])
    return fig, table.sort_values(TIMEPOINTS[1], ascending=False)


def write_params(path: Path,
                 params: dict,) -> None:
    """
    Write the run parameters (and site counts) as JSON.

    Args:
      path: Output .json.
      params: JSON-serialisable dict (numpy scalars are converted).

    Returns:
      None.
    """
    def default(o):
        """
        JSON fallback for numpy / Path values.

        Args:
          o: Object json could not serialise.

        Returns:
          A serialisable equivalent.
        """
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)
    Path(path).write_text(json.dumps(params, indent=2, default=default))


# ═════════════════════════════════════════════════════════════════════════════════════════
# 11. Step 1.1 — reloading the step-1 run (no re-selection)
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Step 1.1 (notebooks/08_ml/02_candidate_classes.ipynb, 03_value_of_temporal_resolution.ipynb)
# works on exactly the step-1 site set and folds. The site list and its order come from step 1's
# oof_predictions.tsv; the folds are rebuilt with the same function, seed and group order, and
# check_fold_reproduction proves they are the same by re-deriving the stored B1c predictions.

KERATIN_CONTAMINANTS = ("KRT1", "KRT2", "KRT9", "KRT10")


def load_step1_context(step1_dir: Path,
                       base_dir: Path = Path("."),) -> dict:
    """
    Rebuild everything step 1.1 needs from a finished step-1 run, without re-selecting sites.

    Reads params.json (input table, kinase cache, seed, folds), the site list and order from
    oof_predictions.tsv, re-reads only those sites from the input table (log2:abs rebuilt as in
    step 1), attaches the cached kinase predictions, and rebuilds X_A, Y, groups, the outer folds
    and the per-site SEM.

    Args:
      step1_dir: Step-1 results folder ({date}_condition_prediction_files).
      base_dir: Folder the relative paths in params.json are relative to (the notebook folder).

    Returns:
      Dict with params, sites, sel (DataFrame of the modelled sites), meta (sel indexed by site),
      X_A, Y, groups, folds, sem, oof (model -> DataFrame sites x timepoints, stage A) and
      oof_b (stage B).
    """
    step1_dir = Path(step1_dir)
    params_file = next(step1_dir.glob("*_params.json"))
    params = json.loads(params_file.read_text())
    oof_long = pd.read_csv(next(step1_dir.glob("*_oof_predictions.tsv")), sep="\t")
    oof_long["timepoint"] = oof_long["timepoint"].astype(str)
    sites = list(pd.unique(oof_long["site"]))
    df, missing = load_condition_table(Path(base_dir) / params["input_table"])
    if missing:
        raise ValueError(f"step-1 input lacks {missing[:5]}")
    df, _ = fix_log2_abs_zeros(df)
    sel = df.set_index("site").loc[sites].reset_index()
    cache = Path(base_dir) / params["kinase_cache"]
    kin = pd.read_csv(cache, sep="\t", low_memory=False)
    sel = sel.merge(kin, on="site", how="left")
    X_A, Y, groups, _ = build_matrices(sel)
    folds = make_outer_folds(groups,
                             n_splits=params["N_OUTER"],
                             seed=params["SEED"],)
    sem = target_sem(sel)

    def frames(stage: str) -> Dict[str, pd.DataFrame]:
        """
        OOF predictions of one stage as model -> sites x timepoints, in Y order.

        Args:
          stage: 'A' or 'B'.

        Returns:
          Dict of DataFrames with the Y index and the timepoint labels as columns.
        """
        block = oof_long[oof_long["stage"] == stage]
        out = {}
        for model, sub in block.groupby("model"):
            wide = sub.pivot(index="site", columns="timepoint", values="predicted")
            out[model] = wide.loc[Y.index, list(TIMEPOINTS)]
        return out

    return {"params": params, "params_file": str(params_file), "sites": sites, "sel": sel,
            "meta": sel.set_index("site").loc[Y.index], "X_A": X_A, "Y": Y, "groups": groups,
            "folds": folds, "sem": sem, "oof": frames("A"), "oof_b": frames("B")}


def check_fold_reproduction(ctx: dict,) -> float:
    """
    Prove the rebuilt folds are step 1's: re-derive B1c out-of-fold and compare with the stored one.

    B1c depends on the training-fold medians, so any difference in fold membership changes it.

    Args:
      ctx: load_step1_context output.

    Returns:
      Maximum absolute difference between the re-derived and the stored B1c predictions.
    """
    pred = np.full(ctx["Y"].shape, np.nan)
    for k in np.unique(ctx["folds"]):
        tr, te = ctx["folds"] != k, ctx["folds"] == k
        pred[te] = fit_predict_b1c(ctx["X_A"].iloc[tr],
                                   ctx["Y"].iloc[tr],
                                   ctx["X_A"].iloc[te],)
    return float(np.nanmax(np.abs(pred - ctx["oof"]["B1c"].to_numpy())))


# ═════════════════════════════════════════════════════════════════════════════════════════
# 12. Step 1.1 — candidate classes
# ═════════════════════════════════════════════════════════════════════════════════════════

def drop_skin_keratins(table: pd.DataFrame,
                       protein_col: str = "protein_name",
                       keratins: Sequence[str] = KERATIN_CONTAMINANTS,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove the skin keratins that are classic handling contaminants from a candidate list.

    Only KRT1, KRT2, KRT9 and KRT10 are removed: the simple-epithelium and basal keratins
    (KRT5/6/7/8/14/17/18/19) are genuinely expressed in mammary epithelial cells.

    Args:
      table: Candidate table with a protein-name column.
      protein_col: Column holding the gene symbol.
      keratins: Symbols to drop.

    Returns:
      Tuple (kept, removed).
    """
    hit = table[protein_col].astype(str).isin(keratins)
    return table.loc[~hit].copy(), table.loc[hit].copy()


def empirical_recalibration(residuals: pd.DataFrame,
                            model: str,) -> tuple[pd.DataFrame, float]:
    """
    Rescale Q so its median matches chi-square(5): an empirical null.

    c = median(Q) / median of chi2(5) over all sites with five z-scores; Q_emp = Q / c, p from
    chi2(5), BH across sites. Assumes most sites are not rule-breakers, so the bulk of Q is noise;
    corrects a mis-scaled theoretical noise model (here the SEM includes starve variance the model
    partly predicts, which deflates Q).

    Args:
      residuals: residual_table output for the model.
      model: Model id used in its column names.

    Returns:
      Tuple (table with {model}_Q_emp, {model}_p_emp, {model}_FDR_emp, and the factor c).
    """
    q = residuals[f"{model}_Q"]
    complete = residuals[f"{model}_df"] == len(TIMEPOINTS)
    c = float(np.nanmedian(q[complete]) / stats.chi2.median(len(TIMEPOINTS)))
    out = pd.DataFrame(index=residuals.index)
    out[f"{model}_Q_emp"] = q / c
    p = pd.Series(stats.chi2.sf(out[f"{model}_Q_emp"], residuals[f"{model}_df"]), index=residuals.index)
    out[f"{model}_p_emp"] = p
    fdr = pd.Series(np.nan, index=residuals.index)
    fdr[p.notna()] = stats.false_discovery_control(p[p.notna()].to_numpy())
    out[f"{model}_FDR_emp"] = fdr
    return out, c


def fit_predict_b2c(X_train: pd.DataFrame,
                    Y_train: pd.DataFrame,
                    X_test: pd.DataFrame,) -> np.ndarray:
    """
    B2c: "the stronger signal wins" on per-timepoint centred profiles.

    As B2 (at each timepoint the input with the larger |value|, sign kept), after subtracting the
    training-fold median of every (condition, timepoint) column from EGF and INS; the EGFnINS
    training median is added back, as in B1c.

    Args:
      X_train: Training X_A.
      Y_train: Training target.
      X_test: Test X_A.

    Returns:
      (n_test, 5) prediction.
    """
    centred = X_test.to_numpy() - X_train.median().to_numpy()
    egf, ins = centred[:, :5], centred[:, 5:]
    return np.where(np.abs(egf) >= np.abs(ins), egf, ins) + Y_train.median().to_numpy()


def oof_b2c(X_A: pd.DataFrame,
            Y: pd.DataFrame,
            folds: np.ndarray,) -> pd.DataFrame:
    """
    Out-of-fold B2c predictions on the step-1 folds.

    Args:
      X_A: EGF + INS profiles.
      Y: Target.
      folds: Step-1 outer folds.

    Returns:
      DataFrame sites x timepoints.
    """
    pred = np.full(Y.shape, np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        pred[te] = fit_predict_b2c(X_A.iloc[tr],
                                   Y.iloc[tr],
                                   X_A.iloc[te],)
    return pd.DataFrame(pred, index=Y.index, columns=list(TIMEPOINTS))


def dominant_condition(X_A: pd.DataFrame,) -> pd.Series:
    """
    The single stimulus with the larger max |log2 FC| over the time course.

    Args:
      X_A: EGF (first 5 columns) and INS (last 5) profiles.

    Returns:
      Series 'EGF' / 'INS' indexed by site.
    """
    egf = X_A.iloc[:, :5].abs().max(axis=1)
    ins = X_A.iloc[:, 5:].abs().max(axis=1)
    return pd.Series(np.where(ins > egf, "INS", "EGF"), index=X_A.index)


def assign_candidate_classes(m1_fdr: pd.Series,
                             m1_fdr_emp: pd.Series,
                             envelope_fdr: pd.Series,
                             b2c_fdr: pd.Series,
                             fdr_cut: float = 0.1,) -> pd.DataFrame:
    """
    Class of every candidate: B emergent, A dominant, or atypical weighting.

    Candidates = union of M1 rule-breakers (theoretical OR empirical FDR < fdr_cut) and envelope-
    emergent sites (full grid, FDR < fdr_cut).
      B  emergent              envelope FDR < cut
      A  dominant              M1 rule-breaker, not emergent, B2c FDR >= cut ("stronger wins" fits)
      atypical weighting       M1 rule-breaker, not emergent, B2c FDR < cut

    Args:
      m1_fdr: M1 residual FDR (theoretical).
      m1_fdr_emp: M1 residual FDR (empirical null).
      envelope_fdr: Full-grid envelope FDR.
      b2c_fdr: B2c residual FDR.
      fdr_cut: Threshold.

    Returns:
      DataFrame indexed by candidate site with m1_rule_breaker_theory, m1_rule_breaker_emp,
      emergent, b2c_significant and class.
    """
    rb_t = m1_fdr < fdr_cut
    rb_e = m1_fdr_emp < fdr_cut
    em = envelope_fdr < fdr_cut
    b2 = b2c_fdr < fdr_cut
    union = (rb_t | rb_e | em)
    out = pd.DataFrame({"m1_rule_breaker_theory": rb_t, "m1_rule_breaker_emp": rb_e, "emergent": em,
                        "b2c_significant": b2})[union]
    out["class"] = np.where(out["emergent"], "B emergent",
                            np.where(out["b2c_significant"], "atypical weighting", "A dominant"))
    return out


def spike_fraction_q(residuals: pd.DataFrame,
                     model: str,) -> pd.Series:
    """
    Share of a site's Q carried by its single largest timepoint.

    Args:
      residuals: residual_table output.
      model: Model id.

    Returns:
      Series (0.2 = spread evenly, 1 = one timepoint carries everything).
    """
    z2 = residuals[[f"{model}_z_{t}" for t in TIMEPOINTS]] ** 2
    return z2.max(axis=1) / z2.sum(axis=1)


def spike_fraction_envelope(p_up: pd.DataFrame,
                            p_down: pd.DataFrame,) -> pd.Series:
    """
    Share of the envelope signal carried by the single most extreme timepoint.

    Signal per timepoint = -log10 of the smaller of p_up and p_down.

    Args:
      p_up: Upward IUT p-values (sites x timepoints).
      p_down: Downward IUT p-values.

    Returns:
      Series indexed by site.
    """
    s = -np.log10(np.minimum(p_up, p_down).clip(lower=1e-300))
    return s.max(axis=1) / s.sum(axis=1).replace(0, np.nan)


def plex_fragility_envelope(contrasts: pd.DataFrame,
                            offsets: pd.Series,
                            site: str,
                            timepoint: str,
                            direction: str,
                            plexes: Sequence[str] = REPLICATES,) -> tuple[float, float, bool]:
    """
    Leave-one-plex-out check of an emergent call at its driving timepoint.

    The quantity is the smaller of the two centred per-plex mean differences in the tested
    direction (EGFnINS - EGF and EGFnINS - INS, same plex). It is recomputed with each plex left
    out; the call is plex-fragile when any single omission shrinks it by more than 50% or flips
    its sign.

    Args:
      contrasts: Envelope contrasts table (load_envelope_contrasts), with the per-plex columns.
      offsets: Per-contrast centring offsets (envelope_differences()['offset']).
      site: Site key.
      timepoint: Driving timepoint.
      direction: 'up' or 'down'.
      plexes: Plex labels.

    Returns:
      Tuple (full value, worst leave-one-out value, fragile flag).
    """
    sign = 1.0 if direction == "up" else -1.0
    per = {}
    for other in ("EGF", "INS"):
        label = f"EGFnINS_vs_{other}_{timepoint}"
        values = pd.Series({p: contrasts.at[site, f"{label}_plex_{p}"] for p in plexes}) - offsets[(other, timepoint)]
        per[other] = sign * values

    def smaller(keep: Sequence[str]) -> float:
        """
        Smaller of the two mean differences over the kept plexes.

        Args:
          keep: Plexes to use.

        Returns:
          The value (NaN if a contrast has no observed plex).
        """
        return float(min(per["EGF"][list(keep)].mean(), per["INS"][list(keep)].mean()))

    full = smaller(plexes)
    observed = [p for p in plexes if pd.notna(per["EGF"][p]) and pd.notna(per["INS"][p])]
    loo = [smaller([q for q in observed if q != p]) for p in observed]
    worst = float(np.nanmin(loo)) if loo else np.nan
    fragile = bool(not np.isfinite(worst) or worst <= 0 or worst < 0.5 * full)
    return full, worst, fragile


def plex_sign_consistency_m1(rep_target: Dict[str, pd.DataFrame],
                             prediction: pd.DataFrame,
                             site: str,
                             timepoint: str,) -> tuple[int, int, bool]:
    """
    Do the plexes agree on the sign of the M1 residual at the driving timepoint?

    Per plex: EGFnINS plex-level FC minus the M1 prediction.

    Args:
      rep_target: replicate_fold_changes(..., 'EGFnINS').
      prediction: M1 OOF prediction.
      site: Site key.
      timepoint: Driving timepoint.

    Returns:
      Tuple (n plexes agreeing with the mean residual's sign, n plexes observed, flag = not all agree).
    """
    values = np.array([rep_target[r].at[site, timepoint] for r in rep_target]) - prediction.at[site, timepoint]
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0, 0, True
    sign = np.sign(values.mean())
    agree = int((np.sign(values) == sign).sum())
    return agree, len(values), agree < len(values)


def plot_q_before_after(q_theory: pd.Series,
                        q_emp: pd.Series,
                        c: float,
                        path: Optional[Path] = None,):
    """
    Q of the best model against chi-square(5), before and after the empirical rescaling.

    Args:
      q_theory: Theoretical Q.
      q_emp: Rescaled Q.
      c: Rescaling factor.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    grid = np.linspace(0.01, 40, 400)
    for ax, q, title in ((axes[0], q_theory, "theoretical Q"), (axes[1], q_emp, f"empirical Q = Q / {c:.2f}")):
        ax.hist(np.clip(q.dropna(), 0, 40), bins=120, range=(0, 40), density=True, color="#dc2626", alpha=0.6)
        ax.plot(grid, stats.chi2.pdf(grid, 5), color="black", ls="--", label="χ²(5)")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 0.4)
        ax.set_title(title)
        ax.set_xlabel("Q (clipped at 40)")
        ax.legend()
    axes[0].set_ylabel("density")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_dominance_scatter(X_A: pd.DataFrame,
                           residuals: pd.DataFrame,
                           model: str,
                           classes: pd.Series,
                           path: Optional[Path] = None,):
    """
    x = log2(max|INS FC| / max|EGF FC|), y = signed mean residual of the model, coloured by class.

    Args:
      X_A: EGF + INS profiles.
      residuals: residual_table output of the model.
      model: Model id.
      classes: Class per candidate site (others drawn grey).
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    ratio = np.log2(X_A.iloc[:, 5:].abs().max(axis=1) / X_A.iloc[:, :5].abs().max(axis=1))
    resid = residuals[[f"{model}_resid_{t}" for t in TIMEPOINTS]].mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    rest = ~ratio.index.isin(classes.index)
    ax.scatter(ratio[rest], resid[rest], s=3, color="#d1d5db", label="other modelled sites")
    palette = {"A dominant": "#2563eb", "B emergent": "#dc2626", "atypical weighting": "#f59e0b"}
    for name, color in palette.items():
        idx = classes.index[classes == name]
        ax.scatter(ratio[idx], resid[idx], s=14, color=color, label=f"{name} (n={len(idx)})", edgecolor="black",
                   linewidth=0.3)
    ax.axvline(0, color="grey", lw=0.6)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("log2(max|INS FC| / max|EGF FC|)   ← EGF-dominated | INS-dominated →")
    ax.set_ylabel(f"{model} mean signed residual (observed − predicted)")
    ax.legend(fontsize=8)
    ax.set_title("Which single stimulus dominates, vs how the typical rule misses")
    fig.tight_layout()
    _save(fig, path)
    return fig

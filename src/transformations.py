"""
Adapted code from claude code

This code will struggle with more than 1 cell line.
"""

from src.column_spec import *

import re
import warnings

import numpy as np
import pandas as pd
# Statistics (p-values / FDR) are no longer computed here — they are done downstream
# with the limma package in R. Imports kept commented for reference.
# from scipy.stats import ttest_ind
# from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
# Canonical timepoint sort order.
_TP_ORDER = ["full", "starve", "1", "2", "5", "10", "15", "90"]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sort_timepoints(timepoints: list) -> list:
    """
    Sort a list of timepoint strings in biological order.

    Named timepoints (full, starve) come first according to _TP_ORDER; any numeric timepoints not explicitly listed are
    sorted by integer value and appended.

    Args:
        timepoints: list of timepoint strings (e.g. ['10', 'full', '2', 'starve'])

    Returns:
        Sorted list of timepoint strings.
    """
    known = {tp: i for i, tp in enumerate(_TP_ORDER)} # time points known (defined in _TP_ORDER)
    named = [tp for tp in timepoints if tp in known] # from the time points selected, which ones appear in the known dic
    numeric_extra = [tp for tp in timepoints if tp not in known] # from the time points selected, which ones don't appear in the known dic
    named_sorted = sorted(named, key=lambda x: known[x])
    numeric_sorted = sorted(numeric_extra, key=lambda x: int(x))
    return named_sorted + numeric_sorted

def _new_columns_group(columns_list : list,
                       match : str,
                       replace : str,
                       replicates : bool = True) -> list:
    """
    Takes the column list from ColumnSpec.select and replace the data type by the new one to create the new data type columns

    Args:
        columns_list: list of columns to create new columns for.
        match: what is the data type to replace, e.g. 'raw', 'raw:abs'
        replace: new data type to replace with, e.g. 'log2', 'log2:abs'
        replicates: whether to replicate information or not, e.g. for log2:FC there is no need of replicates information
    Returns:
        list of new columns
    """
    new_columns = []
    for column in columns_list:
        replaced_name = column.replace(match, replace)
        if replicates == False:
            replaced_name = re.sub("_r(\d+)$", "", replaced_name)
        new_columns.append(replaced_name)
    return list(dict.fromkeys(new_columns))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_columns(df: pd.DataFrame,
                  cell_lines: list = ['WT'],
                  data_type: str = "raw:abs",
                  conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                  replicates: bool = False) -> dict:
    """
    Group columns by cell line and condition, with optional grouping by time point.

    Args:
        df: DataFrame with columns following the naming convention {CellLine}_{DataType}_{Treatment}_{TimePoint}_{Replicate}.
        cell_lines: list of cell line prefixes to match, e.g. ['WT', 'BRAFS151A'].
        data_type: the DataType field to match, e.g. 'raw:abs' or 'log2:abs'.
        conditions: list of condition substrings to match, e.g. ['_EGF_', '_INS_'].
        replicates: if True, adds an extra nesting level grouping columns by time point.

    Returns:
        If replicates=False:
            dict mapping cell -> condition -> list of column names.
            e.g. {'WT': {'_EGF_': ['WT_raw:abs_EGF_starve_r1', ...]}}
        If replicates=True:
            dict mapping cell -> condition -> timepoint -> list of column names.
            e.g. {'WT': {'_EGF_': {'starve': ['WT_raw:abs_EGF_starve_r1', ...], '1': [...]}}}
    """
    if type(df) == pd.DataFrame:
        column_names = df.columns.tolist()
    else:
        column_names = df.index.tolist()
    columns_dir = {cell: {condition: {} for condition in conditions} for cell in cell_lines}
    warned = False  # flag to avoid repeating the warning for every column

    for cell in cell_lines:
        for condition in conditions:
            matched_cols = [
                col for col in column_names
                if col.startswith(cell)
                and condition in col
                and data_type in col
                and "cluster" not in col
            ]

            if replicates:
                timepoint_dict = {}
                for col in matched_cols:
                    parts = col.split('_')
                    if parts[-1].startswith('r') and parts[-1][1:].isdigit():  # checks for pattern like r1, r2
                        timepoint = parts[-2]
                        timepoint_dict.setdefault(timepoint, []).append(col)
                    elif not warned:
                        warnings.warn(
                            f"The selected data_type '{data_type}' does not have individual replicate columns "
                        )
                        warned = True
                columns_dir[cell][condition] = timepoint_dict
            else:
                columns_dir[cell][condition] = matched_cols

    return columns_dir

def check_replicates(df: pd.DataFrame,
                     groups: dict,
                     cell_line: str = "WT",
                     time_point_to_check: str = "starve",
                     reference_condition: str = "_EGF_") -> pd.DataFrame:
    """
    Check amount of replicates in which the site is detected. If needed, the code checks number of replicates per cell line per condition per time point.

    Args:
        df: DataFrame with raw:abs replicate columns.
        replicates: nested dictionary with cell lines, conditions, and time points
        time_point_to_check: where to check the number of replicates. If "all" is given as an input it will check the amount of replicates for all timepoints and conditions.
    Returns:
        Copy of df with the new n_rep columns appended.
        If "all" is given, the data information has the format {CellLine}_{reps}_{Treatment}_{TimePoint}.
    """
    result = df.copy()
    rep_cols = {}

    if time_point_to_check == "all":
        for condition, timepoints in groups[cell_line].items():
            treatment = condition.strip('_')
            for timepoint, cols in timepoints.items():
                rep_col = f"{cell_line}_n:reps_{treatment}_{timepoint}"
                rep_cols[rep_col] = result[cols].notna().sum(axis=1)

    else:
        if reference_condition not in groups[cell_line]:
            warnings.warn(
                f"check_replicates: reference_condition '{reference_condition}' not found "
                f"for cell line '{cell_line}' — skipping."
            )
            return result

        timepoints = groups[cell_line][reference_condition]

        if time_point_to_check not in timepoints:
            warnings.warn(
                f"check_replicates: timepoint '{time_point_to_check}' not found "
                f"for condition '{reference_condition}' — skipping."
            )
            return result

        cols = timepoints[time_point_to_check]
        rep_cols["n:reps"] = result[cols].notna().sum(axis=1)

    for col_name, series in rep_cols.items():
        result[col_name] = series

    return result

def compute_raw_stats(df: pd.DataFrame,
                      groups: dict,
                      cell_line: str = "WT",) -> pd.DataFrame:
    """
    Compute mean, median, standard deviation, and coefficient of variation of raw:abs values, grouped by (treatment, timepoint).

    Missing values (NaN) and zeros are treated as missing.

    Output column order: all means, then all medians, then all sds, then all cvs.
    Within each statistic, columns are ordered by condition then timepoint.

    Output column names (no replicate suffix):
        {cell_line}_raw:mean_{treatment}_{timepoint}
        {cell_line}_raw:median_{treatment}_{timepoint}
        {cell_line}_raw:sd_{treatment}_{timepoint}
        {cell_line}_raw:cv_{treatment}_{timepoint}   (sd / mean × 100; NaN where mean ≤ 0)

    Args:
        df: DataFrame with raw:abs replicate columns.
        groups: nested dict returned by parse_columns(replicates=True),
        cell_line: cell line identifier prefix, e.g. 'WT'.

    Returns:
        Copy of df with the new statistic columns appended.
    """
    result = df.copy()

    # Store computed series in separate dicts before appending
    means   = {}
    medians = {}
    sds     = {}
    cvs     = {}

    for condition, timepoints in groups[cell_line].items():
        treatment = condition.strip('_')
        for timepoint, cols in timepoints.items():
            data = result[cols].replace(0, np.nan)
            pfx  = f"{cell_line}_raw"

            mean_col   = f"{pfx}:mean_{treatment}_{timepoint}"
            median_col = f"{pfx}:median_{treatment}_{timepoint}"
            sd_col     = f"{pfx}:sd_{treatment}_{timepoint}"
            cv_col     = f"{pfx}:cv_{treatment}_{timepoint}"

            means[mean_col]     = data.mean(axis=1, skipna=True)
            medians[median_col] = data.median(axis=1, skipna=True)
            sds[sd_col]         = data.std(axis=1, skipna=True)

            cv = sds[sd_col] / means[mean_col].abs() * 100
            cv[means[mean_col] == 0] = np.nan
            cvs[cv_col] = cv

    # Append in statistic blocks: all means, then medians, then sds, then cvs
    for stat_block in [means, medians, sds, cvs]:
        for col_name, series in stat_block.items():
            result[col_name] = series

    return result

def compute_log2_abs(df: pd.DataFrame,
                     groups: dict,
                     cell_line: str = "WT") -> tuple:
    """
    Compute log2 of each raw:abs replicate column.

    Zero values are treated as missing (log2(0) is undefined) and replaced with NaN before transformation.

    Output column names (replicate suffix retained): {cell_line}_log2:abs_{treatment}_{timepoint}_{replicate}

    Args:
        df: DataFrame with raw:abs replicate columns.
        groups: nested dict returned by parse_columns(replicates=True),
        cell_line: cell line identifier prefix, e.g. 'WT'.

    Returns:
        Tuple (updated_df, log2_groups) where log2_groups has the same
        {cell_line: {condition: {timepoint: [cols]}}} structure as groups
        but maps to the newly created log2:abs column names.
        Pass log2_groups to the log2 statistics functions.
    """
    result = df.copy()
    log2_groups: dict = {cell_line: {}}

    for condition, timepoints in groups[cell_line].items():
        treatment = condition.strip('_')
        log2_groups[cell_line][condition] = {}

        for timepoint, cols in timepoints.items():
            new_cols = []
            for col in cols:
                replicate = col.split('_')[-1]  # e.g. 'r1', 'r2'
                new_col = f"{cell_line}_log2:abs_{treatment}_{timepoint}_{replicate}"
                result[new_col] = np.log2(result[col].replace(0, np.nan))
                new_cols.append(new_col)

            if new_cols:
                log2_groups[cell_line][condition][timepoint] = new_cols

    return result, log2_groups


def compute_log2_stats(df: pd.DataFrame,
                       log2_groups: dict,
                       cell_line: str = "WT",
                       ) -> pd.DataFrame:
    """
    Compute mean, median, and standard deviation of log2:abs replicate columns, grouped by (treatment, timepoint).

    Output column order: all means, then all medians, then all sds.

    Output column names (no replicate suffix): {cell_line}_log2:mean_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:abs replicate columns.
        log2_groups: nested dict returned by compute_log2_abs(), structured as {cell_line: {condition: {timepoint: [cols]}}}.
        cell_line: cell line identifier prefix, e.g. 'WT'.

    Returns:
        Copy of df with the new log2 statistic columns appended.
    """
    result = df.copy()

    means   = {}
    medians = {}
    sds     = {}

    for condition, timepoints in log2_groups[cell_line].items():
        treatment = condition.strip('_')
        for timepoint, cols in timepoints.items():
            data = result[cols] # sub dataframe with the info of each replicate
            pfx  = f"{cell_line}_log2"

            means  [f"{pfx}:mean_{treatment}_{timepoint}"]   = data.mean(axis=1, skipna=True)
            medians[f"{pfx}:median_{treatment}_{timepoint}"] = data.median(axis=1, skipna=True)
            sds    [f"{pfx}:sd_{treatment}_{timepoint}"]     = data.std(axis=1, skipna=True)

    for stat_block in [means, medians, sds]:
        for col_name, series in stat_block.items():
            result[col_name] = series

    return result


def compute_fold_change(df: pd.DataFrame,
                        log2_groups: dict,
                        cell_line: str = "WT") -> pd.DataFrame:
    """
    Compute log2 fold change relative to the starve timepoint for each treatment.
    log2:FC(timepoint) = log2:mean(timepoint) − log2:mean(starve)

    Output column order: all timepoints per condition in order, then next condition.
    Output column names:  {cell_line}_log2:FC_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:mean columns (produced by compute_log2_stats).
        log2_groups: nested dict returned by compute_log2_abs(), {cell_line: {condition: {timepoint: [cols]}}}.
        cell_line: cell line identifier prefix, e.g. 'WT'.

    Returns:
        Copy of df with the new log2:FC columns appended.
    """
    result = df.copy()
    fold_changes = {}

    for condition, timepoints in log2_groups[cell_line].items():
        treatment = condition.strip('_')

        starve_col = f"{cell_line}_log2:mean_{treatment}_starve"
        if starve_col not in result.columns:
            warnings.warn(
                f"compute_fold_change: starve reference column '{starve_col}' "
                f"not found — skipping FC for treatment '{treatment}'."
            )
            continue

        for timepoint in _sort_timepoints(timepoints.keys()):
            mean_col = f"{cell_line}_log2:mean_{treatment}_{timepoint}"
            if mean_col not in result.columns:
                continue
            fc_col = f"{cell_line}_log2:FC_{treatment}_{timepoint}"
            fold_changes[fc_col] = result[mean_col] - result[starve_col]

    for col_name, series in fold_changes.items():
        result[col_name] = series

    return result


def compute_full_fold_change(df: pd.DataFrame,
                             log2_groups: dict,
                             cell_line: str = "WT",
                             reference: str = "full",) -> pd.DataFrame:
    """
    Compute log2 fold change relative to the full-media control for each treatment.
    log2:FFC(timepoint) = log2:mean(timepoint) − log2:mean(full)

    Counterpart of compute_fold_change(), which uses starve as the reference. Here every
    timepoint is compared against cells growing in full media, so log2:FFC_full is
    identically 0 and log2:FFC_starve = −log2:FC_full (the effect of starvation itself).
    Each treatment uses its own full column, exactly as log2:FC uses its own starve.

    Output column order: all timepoints per condition in the same temporal order as
    log2:FC (full, starve, 1, 2, 5, ...), then the next condition.
    Output column names:  {cell_line}_log2:FFC_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:mean columns (produced by compute_log2_stats).
        log2_groups: nested dict returned by compute_log2_abs(), {cell_line: {condition: {timepoint: [cols]}}}.
        cell_line: cell line identifier prefix, e.g. 'WT'.
        reference: timepoint used as the reference, default 'full'.

    Returns:
        Copy of df with the new log2:FFC columns appended. A site with no full-media
        abundance has no reference, so its log2:FFC stays NaN.
    """
    result = df.copy()
    fold_changes = {}

    for condition, timepoints in log2_groups[cell_line].items():
        treatment = condition.strip('_')

        full_col = f"{cell_line}_log2:mean_{treatment}_{reference}"
        if full_col not in result.columns:
            warnings.warn(
                f"compute_full_fold_change: reference column '{full_col}' "
                f"not found — skipping FFC for treatment '{treatment}'."
            )
            continue

        for timepoint in _sort_timepoints(timepoints.keys()):
            mean_col = f"{cell_line}_log2:mean_{treatment}_{timepoint}"
            if mean_col not in result.columns:
                continue
            ffc_col = f"{cell_line}_log2:FFC_{treatment}_{timepoint}"
            fold_changes[ffc_col] = result[mean_col] - result[full_col]

    result = pd.concat([result, pd.DataFrame(fold_changes, index=result.index)], axis=1)

    return result


def compute_scaled_fc(df: pd.DataFrame,
                      cell_line: str = "WT",
                      conditions: list = ['_EGF_', '_INS_', '_EGFnINS_']) -> pd.DataFrame:
    """
    Compute scaled fold change so the maximum absolute FC across all timepoints AND all conditions equals 1 per peptide (and the starve baseline is 0).

    For each peptide:
        log2:scaled(condition, timepoint) = log2:FC(condition, timepoint) / max(|log2:FC|)

    Output column names:
        {cell_line}_log2:scaled_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:FC columns (produced by compute_fold_change).
        cell_line: cell line identifier prefix, e.g. 'WT'.
        conditions: list of condition substrings to match, e.g. ['_EGF_', '_INS_'].

    Returns:
        Copy of df with the new log2:scaled columns appended.
    """
    result = df.copy()
    scaled_cols = {}

    # Collect ALL FC columns across all conditions at once
    all_fc_cols = ColumnSpec.select(result, cell_lines=[cell_line], data_type="log2:FC", conditions=conditions, exclude_full=False,)
    if not all_fc_cols:
        warnings.warn(f"compute_scaled_fc: no log2:FC columns found for '{cell_line}'.")
        return result

    # Max absolute FC across ALL conditions and timepoints per peptide
    max_abs_fc = result[all_fc_cols].abs().max(axis=1).replace(0, np.nan)

    # Generate scaled column names from FC column names
    all_scaled_names = _new_columns_group(all_fc_cols, match="FC", replace="scaled", replicates=False)

    for fc_col, scaled_col in zip(all_fc_cols, all_scaled_names):
        scaled_cols[scaled_col] = result[fc_col] / max_abs_fc

    for col_name, series in scaled_cols.items():
        result[col_name] = series

    return result


def compute_zscore_fc(df: pd.DataFrame,
                      cell_line: str = "WT",
                      conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                      exclude_full: bool = False) -> pd.DataFrame:
    """
    Compute a per-site z-score of the temporal profile, separately per condition and cell line.

    For each peptide (row) and each (cell_line, condition), the log2:FC values across
    the timepoints of that condition are standardised:

        log2:zscore(condition, timepoint) =
            (log2:FC(timepoint) − mean_t log2:FC) / std_t log2:FC

    where the mean and (population, ddof=0) standard deviation are taken across the
    timepoints of that condition ONLY — so every condition of every cell line is
    normalised independently. This removes amplitude differences between sites,
    leaving only the SHAPE of the temporal response, which is useful for clustering
    profiles by dynamics rather than magnitude.

    Note: z-scoring is invariant to an additive shift, so standardising log2:FC gives
    the same result as standardising log2:mean (log2:FC is log2:mean minus the
    constant starve baseline). log2:FC is used here because it is already produced
    by the pipeline.

    Sites whose profile is flat within a condition (std = 0) yield NaN for that
    condition. NaN timepoints are ignored when computing the mean/std (skipna).

    Output column names:
        {cell_line}_log2:zscore_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:FC columns (produced by compute_fold_change).
        cell_line: cell line identifier prefix, e.g. 'WT'.
        conditions: list of condition substrings to match, e.g. ['_EGF_', '_INS_'].
        exclude_full: if True, drop the 'full' timepoint from the series before
            computing the z-score (default False, matching compute_scaled_fc).

    Returns:
        Copy of df with the new log2:zscore columns appended.
    """
    result = df.copy()
    zscore_cols = {}

    # Standardise each condition independently (per condition per cell line).
    for condition in conditions:
        fc_cols = ColumnSpec.select(result, cell_lines=[cell_line], data_type="log2:FC",
                                    conditions=[condition], exclude_full=exclude_full,)
        if not fc_cols:
            warnings.warn(
                f"compute_zscore_fc: no log2:FC columns found for "
                f"cell_line='{cell_line}', condition='{condition}'."
            )
            continue

        sub = result[fc_cols]
        row_mean = sub.mean(axis=1)
        row_std = sub.std(axis=1, ddof=0).replace(0, np.nan)  # flat profiles -> NaN

        zscore_names = _new_columns_group(fc_cols, match="FC", replace="zscore", replicates=False)
        for fc_col, zscore_col in zip(fc_cols, zscore_names):
            zscore_cols[zscore_col] = (result[fc_col] - row_mean) / row_std

    for col_name, series in zscore_cols.items():
        result[col_name] = series

    return result


def log2_step_size(df: pd.DataFrame,
                   cell_line: str = "WT",
                   conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                   baseline: str = "starve",
                   exclude_full: bool = True,) -> pd.DataFrame:
    """
    Compute the step size between consecutive timepoints of the log2:FC profile.

    Where log2:FC measures each timepoint against the starve baseline, log2:step
    measures each timepoint against the timepoint immediately before it, i.e. the
    increment of phosphorylation gained (or lost) during that interval:

        log2:step(t_i) = log2:FC(t_i) − log2:FC(t_{i-1})

    with the baseline timepoint ('starve' by default) as t_0. Since
    log2:FC(starve) is identically 0, the first stimulation timepoint reproduces
    its own log2:FC value; the baseline column itself is subtracted explicitly
    rather than assumed to be 0, so the function stays correct if it is ever
    computed against a different reference.

    Step columns exist only for the timepoints AFTER the baseline — there is no
    log2:step for 'full' or for 'starve' itself, since neither has a preceding
    timepoint inside the stimulation series. 'full' is excluded from the chain by
    default (exclude_full=True); it is a separate media control, not the
    timepoint preceding starve, so including it would make the first step a
    full → starve difference rather than a stimulation step.

    Note that the steps are differences over UNEQUAL time intervals (the grid
    {2, 5, 10, 15, 90} min is roughly log-spaced), so a step is an increment per
    interval, not a rate per minute. Divide by the interval width if a rate is
    what is wanted.

    Missing values propagate: if either timepoint of a pair is NaN the step is NaN.

    Output column names:
        {cell_line}_log2:step_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:FC columns (produced by compute_fold_change).
        cell_line: cell line identifier prefix, e.g. 'WT'.
        conditions: list of condition substrings to match, e.g. ['_EGF_', '_INS_'].
        baseline: timepoint used as the first reference of the chain, default 'starve'.
        exclude_full: if True (default) the 'full' timepoint is left out of the
            chain entirely, so no step column is produced for it and it is never
            used as a previous timepoint.

    Returns:
        Copy of df with the new log2:step columns appended, one per condition per
        timepoint after the baseline, in experimental time order.
    """
    result = df.copy()
    step_cols = {}

    for condition in conditions:
        fc_cols = ColumnSpec.select(result, cell_lines=[cell_line], data_type="log2:FC",
                                    conditions=[condition], exclude_full=exclude_full,)
        if not fc_cols:
            warnings.warn(
                f"log2_step_size: no log2:FC columns found for "
                f"cell_line='{cell_line}', condition='{condition}'."
            )
            continue

        treatment = condition.strip('_')
        timepoints = _sort_timepoints_numeric(
            ColumnSpec.timepoints_from(result, cell_line=cell_line, data_type="log2:FC",
                                       condition=condition,)
        )
        if exclude_full:
            timepoints = [tp for tp in timepoints if tp != "full"]

        if baseline not in timepoints:
            warnings.warn(
                f"log2_step_size: baseline timepoint '{baseline}' not found for "
                f"treatment '{treatment}' — the first available timepoint "
                f"('{timepoints[0]}') is used as the chain reference instead and "
                f"gets no step column."
            )
        else:
            # Chain always starts at the baseline, whatever its position in the sort order.
            timepoints = [baseline] + [tp for tp in timepoints if tp != baseline]

        for previous_tp, timepoint in zip(timepoints[:-1], timepoints[1:]):
            previous_col = f"{cell_line}_log2:FC_{treatment}_{previous_tp}"
            current_col = f"{cell_line}_log2:FC_{treatment}_{timepoint}"
            if previous_col not in result.columns or current_col not in result.columns:
                continue
            step_col = f"{cell_line}_log2:step_{treatment}_{timepoint}"
            step_cols[step_col] = result[current_col] - result[previous_col]

    for col_name, series in step_cols.items():
        result[col_name] = series

    return result


# ---------------------------------------------------------------------------
# TMT channel-offset correction (random per-channel loading error)
# ---------------------------------------------------------------------------
# NOT wired into run_all_transformations — call it on the raw table first, then run the
# pipeline on its output. Checked on the full hme1_2 table in
# notebooks/02_qc/TMT_channel_offsets.ipynb before it is adopted.

def correct_channel_offsets(df: pd.DataFrame,
                            cell_line: str = "WT",
                            data_type: str = "raw:abs",
                            conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                            reference: str = "starve",
                            keep_systematic: bool = True,
                            min_common_sites: int = 200,) -> tuple:
    """
    Remove the per-channel loading error of a TMT experiment, relative to the reference channel of the same plex.

    Every TMT channel is one sample, and any error in the amount of material that ends up in it
    (protein assay, pipetting, labelling efficiency, handling) multiplies every peptide of that
    channel by the same factor. In log2 space that is one constant per channel. It is estimated
    as the median, over sites, of the within-plex difference to the reference channel:

        offset[c, t, r] = median_sites( log2 x[c, t, r] - log2 x[c, reference, r] )

    and split into two parts:

        systematic[c, t] = mean over replicates of offset[c, t, r]   (same in every plex)
        random[c, t, r]  = offset[c, t, r] - systematic[c, t]         (differs plex to plex)

    With keep_systematic=True (default) only the random part is removed. That step assumes
    nothing about biology — replicates of the same condition and timepoint should share their
    median whatever the biology is — so a genuine global change in phosphorylation survives.
    keep_systematic=False removes the whole offset, i.e. a median normalisation against the
    reference channel, which assumes most sites do not change. With a fixed channel layout the
    systematic part is confounded with the TMT channel, so that choice cannot be made from the
    phospho data alone.

    Estimation uses only the sites quantified in every selected column ("common" sites), so
    every plex's offset is computed on the same peptides. Missingness in TMT is plex-wise, and a
    median over each plex's own detected set would compare different peptide populations. The
    correction is then applied to EVERY site, including sites seen in fewer plexes: it is one
    constant per channel and does not depend on which sites were used to estimate it.

    Zeros are treated as missing for the estimation and stay zero in the output (0 / factor = 0);
    NaN stays NaN. The reference channel is never changed.

    Args:
        df: DataFrame with {cell_line}_{data_type}_{treatment}_{timepoint}_{replicate} columns on
            the raw (linear) intensity scale.
        cell_line: cell line prefix, e.g. 'WT'.
        data_type: raw intensity data type; must start with 'raw:'.
        conditions: condition tokens with underscores, e.g. ['_EGF_', '_INS_'].
        reference: timepoint the offsets are measured against, e.g. 'starve'.
        keep_systematic: True removes only the plex-to-plex (random) part of each offset;
            False removes the whole offset.
        min_common_sites: smallest number of common sites accepted for the estimate.

    Returns:
        Tuple (corrected_df, offsets):
            corrected_df  copy of df with the selected raw columns divided by 2**applied. Any
                          derived columns already present (log2:abs, log2:mean, log2:FC, ...)
                          are NOT recomputed and are stale — re-run run_all_transformations.
            offsets       one row per corrected column: condition, timepoint, replicate, column,
                          n_sites, offset, systematic, random, applied (all in log2 units).
    """
    if not data_type.startswith("raw:"):
        raise ValueError(f"correct_channel_offsets: expects a raw (linear) data_type, got '{data_type}'.")

    groups = parse_columns(df,
                           cell_lines=[cell_line],
                           data_type=data_type,
                           conditions=conditions,
                           replicates=True,)[cell_line]
    all_cols = list(dict.fromkeys(col
                                  for timepoints in groups.values()
                                  for cols in timepoints.values()
                                  for col in cols))
    if not all_cols:
        raise ValueError(f"correct_channel_offsets: no '{data_type}' replicate columns for '{cell_line}'.")

    values = df[all_cols].astype(float)
    log2_values = np.log2(values.where(values > 0))       # zeros / negatives -> NaN
    common = log2_values.notna().all(axis=1).to_numpy()
    n_common = int(common.sum())
    if n_common < min_common_sites:
        raise ValueError(f"correct_channel_offsets: only {n_common} sites are quantified in every column "
                         f"(min_common_sites={min_common_sites}); the offsets would not be reliable.")

    records = []
    for condition, timepoints in groups.items():
        if reference not in timepoints:
            warnings.warn(f"correct_channel_offsets: no '{reference}' columns for {condition} — skipped.")
            continue
        reference_by_rep = {col.split('_')[-1]: col for col in timepoints[reference]}
        for timepoint, cols in timepoints.items():
            if timepoint == reference:
                continue
            for col in cols:
                replicate = col.split('_')[-1]
                if replicate not in reference_by_rep:
                    warnings.warn(f"correct_channel_offsets: no {reference} column for {col} — skipped.")
                    continue
                diff = (log2_values[col].to_numpy()[common]
                        - log2_values[reference_by_rep[replicate]].to_numpy()[common])
                records.append({"condition": condition.strip('_'),
                                "timepoint": timepoint,
                                "replicate": replicate,
                                "column": col,
                                "n_sites": n_common,
                                "offset": float(np.median(diff)),})

    offsets = pd.DataFrame(records)
    offsets["systematic"] = offsets.groupby(["condition", "timepoint"])["offset"].transform("mean")
    offsets["random"] = offsets["offset"] - offsets["systematic"]
    offsets["applied"] = offsets["random"] if keep_systematic else offsets["offset"]

    stale = [c for c in df.columns if c.startswith(f"{cell_line}_log2:") or c.startswith(f"{cell_line}_raw:mean")]
    if stale:
        warnings.warn(f"correct_channel_offsets: {len(stale)} derived columns (e.g. '{stale[0]}') are now stale — "
                      "re-run run_all_transformations on the corrected raw columns.")

    result = df.copy()
    factors = 2.0 ** offsets.set_index("column")["applied"]
    result[factors.index.tolist()] = result[factors.index.tolist()].astype(float) / factors.to_numpy()
    return result, offsets


# ---------------------------------------------------------------------------
# DEPRECATED — statistics moved to R/limma (2026-08-06)
# ---------------------------------------------------------------------------
# compute_pvalues / compute_fdr / compute_log10_fdr are no longer part of the
# transformation pipeline. Differential statistics (moderated t / F, BH-FDR) are
# computed downstream with the limma package in R. Kept commented for reference.

# def compute_pvalues(df: pd.DataFrame,
#                     log2_groups: dict,
#                     cell_line: str = "WT") -> pd.DataFrame:
#     """
#     Compute unpaired t-test p-values comparing log2:abs replicates at each timepoint against the starve timepoint, per treatment.
#
#     Uses scipy.stats.ttest_ind with equal_var=False (Welch's t-test).
#     Returns NaN for any (peptide, timepoint) where either group has fewer
#     than 2 valid (non-NaN) replicate values.
#
#     Output column names:
#         {cell_line}_log2:pvalue_{treatment}_{timepoint}
#
#     Args:
#         df: DataFrame with log2:abs replicate columns.
#         log2_groups: nested dict returned by compute_log2_abs(), structured as
#             {cell_line: {condition: {timepoint: [cols]}}}.
#         cell_line: cell line identifier prefix, e.g. 'WT'.
#
#     Returns:
#         Copy of df with the new log2:pvalue columns appended.
#     """
#     result = df.copy()
#     n_rows = len(df)
#     pvalue_cols = {}
#
#     for condition, timepoints in log2_groups[cell_line].items():
#         treatment = condition.strip('_')
#
#         if "starve" not in timepoints:
#             warnings.warn(
#                 f"compute_pvalues: no log2:abs starve columns for treatment "
#                 f"'{treatment}' — skipping p-values."
#             )
#             continue
#
#         starve_vals = result[timepoints["starve"]].values.astype(float)
#
#         for timepoint in _sort_timepoints([tp for tp in timepoints if tp != "starve"]):
#             tp_vals = result[timepoints[timepoint]].values.astype(float)
#             pvalues = np.full(n_rows, np.nan)
#
#             for i in range(n_rows):
#                 sv = starve_vals[i][~np.isnan(starve_vals[i])]
#                 tv = tp_vals[i][~np.isnan(tp_vals[i])]
#                 if len(sv) >= 2 and len(tv) >= 2:
#                     _, p = ttest_ind(tv, sv, equal_var=False)
#                     pvalues[i] = p
#
#             result[f"{cell_line}_log2:pvalue_{treatment}_{timepoint}"] = pvalues
#
#     for col_name, pvalues in pvalue_cols.items():
#         result[col_name] = pvalues
#
#     return result
#
#
# def compute_fdr(df: pd.DataFrame,
#                 cell_line: str = "WT") -> pd.DataFrame:
#     """
#     Apply Benjamini-Hochberg FDR correction to p-values across all peptides
#     for each (treatment, timepoint) comparison.
#
#     NaN p-values (peptides with insufficient replicates) are excluded from the
#     correction and remain NaN in the output.
#
#     Output column order: mirrors the order of the pvalue columns.
#     Output column names:
#         {cell_line}_log2:FDR_{treatment}_{timepoint}
#
#     Args:
#         df: DataFrame with log2:pvalue columns (produced by compute_pvalues).
#         cell_line: cell line identifier prefix, e.g. 'WT'.
#
#     Returns:
#         Copy of df with the new log2:FDR columns appended.
#     """
#     result = df.copy()
#     fdr_cols = {}
#
#     pval_cols = [c for c in result.columns if c.startswith(f"{cell_line}_log2:pvalue_")]
#     for pval_col in pval_cols:
#         fdr_col = pval_col.replace("_log2:pvalue_", "_log2:FDR_")
#
#         pvals = result[pval_col].values.astype(float)
#         valid_mask = ~np.isnan(pvals)
#         fdr_values = np.full(len(pvals), np.nan)
#
#         if valid_mask.sum() > 0:
#             _, fdr_corrected, _, _ = multipletests(pvals[valid_mask], method="fdr_bh")
#             fdr_values[valid_mask] = fdr_corrected
#
#         fdr_cols[fdr_col] = fdr_values
#
#     for col_name, fdr_values in fdr_cols.items():
#         result[col_name] = fdr_values
#
#     return result
#
# def compute_log10_fdr(df: pd.DataFrame,
#                       cell_line: str = "WT" ) -> pd.DataFrame:
#     """
#     Compute -log10(FDR) for each FDR column produced by compute_fdr().
#
#     NaN FDR values remain NaN.
#
#     Output column order: mirrors the order of the FDR columns.
#
#     Output column names:
#         {cell_line}_log2:adjustedFDR_{treatment}_{timepoint}
#
#     Args:
#         df: DataFrame with log2:FDR columns (produced by compute_fdr).
#         cell_line: cell line identifier prefix, e.g. 'WT'.
#
#     Returns:
#         Copy of df with the new -log10(FDR) columns appended.
#     """
#     result = df.copy()
#     log10_cols = {}
#
#     fdr_col_list = [c for c in result.columns if c.startswith(f"{cell_line}_log2:FDR_")]
#     for fdr_col in fdr_col_list:
#         log10_col = fdr_col.replace("_log2:FDR_", "_log2:adjustedFDR_")
#
#         fdr_vals = result[fdr_col].values.astype(float)
#
#         zero_mask = (fdr_vals == 0)
#         if zero_mask.sum() > 0:
#             warnings.warn(
#                 f"compute_log10_fdr: {zero_mask.sum()} zero FDR value(s) in '{fdr_col}' "
#                 f"would produce +inf — setting to NaN."
#             )
#             fdr_vals[zero_mask] = np.nan
#
#         log10_values = np.full(len(fdr_vals), np.nan)
#         valid_mask = ~np.isnan(fdr_vals)
#         log10_values[valid_mask] = -np.log10(fdr_vals[valid_mask])
#
#         log10_cols[log10_col] = log10_values
#
#     for col_name, log10_values in log10_cols.items():
#         result[col_name] = log10_values
#
#     return result


def run_all_transformations(df: pd.DataFrame,
                            cell_lines: list = ['WT'],
                            data_type: str = "raw:abs",
                            conditions: list = ['_EGF_', '_INS_', '_EGFnINS_']) -> pd.DataFrame:
    """
    Run the complete transformation pipeline on a phosphoproteomics dataset,
    iterating over all provided cell lines and accumulating results into a
    single DataFrame.

    Transformations applied per cell line, in order:
        1. n:reps
        2. raw:mean, raw:median, raw:sd, raw:cv
        3. log2:abs (per replicate, zeros treated as NaN)
        4. log2:mean, log2:median, log2:sd
        5. log2:FC  (fold change vs. starve, per treatment)
        6. log2:FFC (fold change vs. full media, per treatment)
        7. log2:scaled (max-normalized fold change, from log2:FC)
        8. log2:zscore (per-site z-score of the temporal profile, per condition per cell line, from log2:FC)

    No statistics (p-values / FDR) are computed here — differential testing is done
    downstream with the limma package in R.

    All cell lines share the same output DataFrame — their derived columns are
    simply appended side-by-side.  Cell lines that have no matching columns are
    skipped with a warning rather than raising an error.

    Args:
        df: Input DataFrame with raw:abs replicate columns following the
            naming convention {CellLine}_{DataType}_{Treatment}_{TimePoint}_{Replicate}.
        cell_lines: List of cell line identifiers used as column prefixes,
            e.g. ['WT', 'BRAFS151A'].
        data_type: DataType field for the raw abundance columns, default 'raw:abs'.
        conditions: List of condition substrings to match, e.g. ['_EGF_', '_INS_'].

    Returns:
        Transformed DataFrame with all new columns for every cell line appended.
        The original DataFrame is not modified.
    """
    result = df.copy()
    original_ncols = df.shape[1]

    for cell_line in cell_lines:
        groups = parse_columns(result, cell_lines=[cell_line], data_type=data_type, conditions=conditions,
                               replicates=True)

        if not any(groups[cell_line].values()):
            warnings.warn(
                f"run_all_transformations: no '{data_type}' columns found for "
                f"cell_line='{cell_line}' — skipping."
            )
            continue

        n_groups = sum(len(tps) for tps in groups[cell_line].values())
        print(f"[{cell_line}] Found {len(groups[cell_line])} conditions, "
              f"{n_groups} (treatment, timepoint) groups.")

        cols_before = result.shape[1]

        result = check_replicates(result, groups, cell_line=cell_line, time_point_to_check="starve", reference_condition="_EGF_")
        result = compute_raw_stats(result, groups, cell_line=cell_line)
        result, log2_groups = compute_log2_abs(result, groups, cell_line=cell_line)
        result = compute_log2_stats(result, log2_groups, cell_line=cell_line)
        result = compute_fold_change(result, log2_groups, cell_line=cell_line)
        result = compute_full_fold_change(result,
                                          log2_groups,
                                          cell_line=cell_line,)
        result = compute_scaled_fc(result, cell_line=cell_line, conditions=conditions)
        result = compute_zscore_fc(result, cell_line=cell_line, conditions=conditions)
        # Statistics removed — p-values / FDR are computed downstream with limma (R):
        # result = compute_pvalues(result, log2_groups, cell_line=cell_line)
        # result = compute_fdr(result, cell_line=cell_line)
        # result = compute_log10_fdr(result, cell_line=cell_line)

        print(f"[{cell_line}] Done. Added {result.shape[1] - cols_before} columns.")

    print(f"\nAll cell lines processed. Total columns: {original_ncols} -> {result.shape[1]}")
    return result


# ---------------------------------------------------------------------------
# diaPASEF (LFQ) transformations
# ---------------------------------------------------------------------------
# Parallel implementation of the transformation chain for the hme1_lfq diaPASEF
# dataset. The functions above were written for a single TMT cell line and are
# kept untouched; these differ in three ways that matter for this dataset:
#
#   1. Timepoint order. _sort_timepoints() sorts against the fixed _TP_ORDER list
#      and appends anything unknown afterwards, so the diaPASEF grid
#      {full, starve, 2, 5, 10, 15, 20, 30, 90} comes out as ... 15, 90, 20, 30.
#      _sort_timepoints_numeric() below sorts the numeric labels by value instead.
#   2. All 8 cell lines are handled in one pass, and each column is assigned to a
#      cell line by its exact first field rather than by str.startswith, so a name
#      that prefixes another (BRAFS151A vs BRAFS151A1/2) cannot pull in both.
#   3. New columns are attached with a single pd.concat per statistic block rather
#      than one insertion at a time — this dataset adds ~1500 columns, where
#      repeated single-column insertion both fragments the frame and is slow.
#
# Chain produced:
#     raw:mean, raw:median, raw:sd, raw:cv
#     log2:abs (zeros treated as NaN)
#     log2:mean, log2:median, log2:sd
#     log2:FC     (vs starve; sites with no starve abundance stay NaN)
#     log2:scaled (amplitude normalisation, per cell line across conditions)
#     log2:zscore (shape normalisation, per cell line per condition)
#
# The two normalisations mirror compute_scaled_fc / compute_zscore_fc but differ in
# one deliberate way: which timepoints define the normalisation basis. In the TMT
# functions the basis is every timepoint present, `full` included — and `full` is a
# different media state, not a response to stimulation, so it inflates the scaling
# denominator and, for the z-score, was measured to carry ~26% of the clustering
# variance on hme1_2 (see clustering_method_decision.md §1). Here the basis is
# explicit and excludes `full` by default (and `starve` as well for the z-score, where
# it is a structural zero). The columns are still written for every timepoint, so
# nothing is lost — only the basis over which they are standardised changes.
# ---------------------------------------------------------------------------

def _split_data_column(col: str) -> dict:
    """
    Split a data-column name into its naming-convention fields.

    Args:
        col: column name, e.g. 'WT_raw:abs_EGF_2_r1' or 'WT_log2:FC_EGF_2'.

    Returns:
        Dict with keys cell_line, data_type, condition, timepoint, replicate
        (replicate is '' for columns without a replicate suffix), or None if the
        name has fewer than the four mandatory fields.
    """
    parts = col.split("_")
    if len(parts) < 4:
        return None
    return {"cell_line": parts[0],
            "data_type": parts[1],
            "condition": parts[2],
            "timepoint": parts[3],
            "replicate": parts[4] if len(parts) > 4 else "",}


def _sort_timepoints_numeric(timepoints) -> list:
    """
    Sort timepoint labels as full, starve, then every numeric label by value.

    Unlike _sort_timepoints() this does not rely on a hard-coded list of known
    timepoints, so timepoint grids that differ between datasets (the diaPASEF grid
    adds 20 and 30 min) still come out in experimental order. Labels that are
    neither named nor numeric are appended alphabetically rather than dropped.

    Args:
        timepoints: iterable of timepoint labels, e.g. ['90', '2', 'full', '20'].

    Returns:
        List of the unique labels in experimental order.
    """
    labels = list(dict.fromkeys(timepoints))
    named = [tp for tp in ("full", "starve",) if tp in labels]
    numeric = sorted([tp for tp in labels
                      if tp not in ("full", "starve",) and str(tp).replace(".", "", 1).isdigit()],
                     key=float)
    other = sorted([tp for tp in labels if tp not in named and tp not in numeric])
    return named + numeric + other


def dia_parse_groups(df: pd.DataFrame,
                     cell_lines: list = None,
                     conditions: list = None,
                     data_type: str = "raw:abs") -> dict:
    """
    Group the replicate columns of every cell line by condition and timepoint.

    Equivalent to parse_columns(replicates=True) but for all cell lines at once,
    matching the cell line on the exact first field of the column name and ordering
    timepoints with _sort_timepoints_numeric.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ['WT', 'EGFRT693A']. If None,
            every cell line found among the `data_type` replicate columns is used.
        conditions: list of condition substrings, e.g. ['_EGF_']; the surrounding
            underscores are optional. If None, every condition found is used.
        data_type: DataType field of the input columns, default 'raw:abs'.

    Returns:
        Nested dict {cell_line: {condition: {timepoint: [replicate columns]}}},
        with conditions keyed in the '_EGF_' delimited form used by the rest of
        this module, and timepoints in experimental order.
    """
    # ColumnSpec does the naming-convention selection; the exact-field check below
    # then guards against its startswith() matching of the cell-line prefix.
    all_cells = list(dict.fromkeys(
        info["cell_line"] for info in (_split_data_column(c) for c in df.columns)
        if info is not None and info["data_type"] == data_type and info["replicate"]))
    all_conds = list(dict.fromkeys(
        info["condition"] for info in (_split_data_column(c) for c in df.columns)
        if info is not None and info["data_type"] == data_type and info["replicate"]))

    if cell_lines is None:
        cell_lines = all_cells
    if conditions is None:
        conditions = all_conds
    conditions = [f"_{c.strip('_')}_" for c in conditions]

    groups: dict = {}
    for cell_line in cell_lines:
        cell_groups: dict = {}
        for condition in conditions:
            cols = ColumnSpec.select(df,
                                     cell_lines=[cell_line],
                                     data_type=data_type,
                                     conditions=[condition],)
            timepoint_cols: dict = {}
            for col in cols:
                info = _split_data_column(col)
                if info is None or not info["replicate"]:
                    continue
                if info["cell_line"] != cell_line or info["condition"] != condition.strip("_"):
                    continue
                timepoint_cols.setdefault(info["timepoint"], []).append(col)

            if timepoint_cols:
                cell_groups[condition] = {tp: timepoint_cols[tp]
                                          for tp in _sort_timepoints_numeric(timepoint_cols.keys())}

        if cell_groups:
            groups[cell_line] = cell_groups
        else:
            warnings.warn(f"dia_parse_groups: no '{data_type}' replicate columns found for "
                          f"cell_line='{cell_line}' — skipped.")

    return groups


def dia_compute_raw_stats(df: pd.DataFrame,
                          groups: dict,
                          min_reps: int = 1) -> pd.DataFrame:
    """
    Compute raw:mean, raw:median, raw:sd and raw:cv per cell line × condition × timepoint.

    Zeros are treated as missing alongside NaN, so a site that was not detected in a
    replicate does not drag its mean towards zero. The statistics are taken over the
    detected replicates only.

    Output column order: all means, then all medians, then all sds, then all cvs;
    within each block, cell line, then condition, then timepoint in experimental order.

    Output column names (no replicate suffix):
        {cell_line}_raw:mean_{treatment}_{timepoint}
        {cell_line}_raw:median_{treatment}_{timepoint}
        {cell_line}_raw:sd_{treatment}_{timepoint}     (sample sd, ddof=1 — NaN for 1 replicate)
        {cell_line}_raw:cv_{treatment}_{timepoint}     (sd / |mean| × 100; NaN where mean = 0)

    Args:
        df: DataFrame with raw:abs replicate columns.
        groups: nested dict returned by dia_parse_groups().
        min_reps: minimum number of detected replicates required for a statistic to
            be reported; groups with fewer detections give NaN. Default 1 (report
            whatever was detected).

    Returns:
        Copy of df with the new statistic columns appended.
    """
    means, medians, sds, cvs = {}, {}, {}, {}

    for cell_line, cell_groups in groups.items():
        for condition, timepoints in cell_groups.items():
            treatment = condition.strip("_")
            for timepoint in _sort_timepoints_numeric(timepoints.keys()):
                cols = timepoints[timepoint]
                data = df[cols].replace(0, np.nan)
                enough = data.notna().sum(axis=1) >= min_reps
                pfx = f"{cell_line}_raw"

                mean = data.mean(axis=1, skipna=True).where(enough)
                sd = data.std(axis=1, skipna=True).where(enough)

                cv = sd / mean.abs() * 100
                cv[mean == 0] = np.nan

                means[f"{pfx}:mean_{treatment}_{timepoint}"] = mean
                medians[f"{pfx}:median_{treatment}_{timepoint}"] = data.median(axis=1, skipna=True).where(enough)
                sds[f"{pfx}:sd_{treatment}_{timepoint}"] = sd
                cvs[f"{pfx}:cv_{treatment}_{timepoint}"] = cv

    new_cols = {**means, **medians, **sds, **cvs}
    return pd.concat([df.copy(), pd.DataFrame(new_cols, index=df.index)], axis=1)


def dia_compute_log2_abs(df: pd.DataFrame,
                         groups: dict) -> tuple:
    """
    Compute log2 of every raw:abs replicate column.

    Zeros are replaced with NaN before the transformation: log2(0) is undefined, and a
    zero here means "not detected", not "abundance zero". NaN stays NaN.

    Output column names (replicate suffix retained):
        {cell_line}_log2:abs_{treatment}_{timepoint}_{replicate}

    Args:
        df: DataFrame with raw:abs replicate columns.
        groups: nested dict returned by dia_parse_groups().

    Returns:
        Tuple (updated_df, log2_groups), where log2_groups mirrors the structure of
        `groups` but maps to the new log2:abs column names — pass it to
        dia_compute_log2_stats() and dia_compute_fold_change().
    """
    new_cols = {}
    log2_groups: dict = {}

    for cell_line, cell_groups in groups.items():
        log2_groups[cell_line] = {}
        for condition, timepoints in cell_groups.items():
            treatment = condition.strip("_")
            log2_groups[cell_line][condition] = {}
            for timepoint in _sort_timepoints_numeric(timepoints.keys()):
                tp_cols = []
                for col in timepoints[timepoint]:
                    replicate = col.split("_")[-1]
                    new_col = f"{cell_line}_log2:abs_{treatment}_{timepoint}_{replicate}"
                    new_cols[new_col] = np.log2(df[col].replace(0, np.nan))
                    tp_cols.append(new_col)
                if tp_cols:
                    log2_groups[cell_line][condition][timepoint] = tp_cols

    result = pd.concat([df.copy(), pd.DataFrame(new_cols, index=df.index)], axis=1)
    return result, log2_groups


def dia_compute_log2_stats(df: pd.DataFrame,
                           log2_groups: dict,
                           min_reps: int = 1) -> pd.DataFrame:
    """
    Compute log2:mean, log2:median and log2:sd per cell line × condition × timepoint.

    These are statistics *of the log2 values*, not the log2 of the raw statistics: the
    mean of log2:abs is the log2 geometric mean of the intensities, which is the scale
    the fold changes and all downstream modelling work on.

    Output column order: all means, then all medians, then all sds.

    Output column names (no replicate suffix):
        {cell_line}_log2:mean_{treatment}_{timepoint}
        {cell_line}_log2:median_{treatment}_{timepoint}
        {cell_line}_log2:sd_{treatment}_{timepoint}    (sample sd, ddof=1)

    Args:
        df: DataFrame with log2:abs replicate columns.
        log2_groups: nested dict returned by dia_compute_log2_abs().
        min_reps: minimum number of detected replicates required for a statistic to be
            reported; groups with fewer detections give NaN. Default 1.

    Returns:
        Copy of df with the new log2 statistic columns appended.
    """
    means, medians, sds = {}, {}, {}

    for cell_line, cell_groups in log2_groups.items():
        for condition, timepoints in cell_groups.items():
            treatment = condition.strip("_")
            for timepoint in _sort_timepoints_numeric(timepoints.keys()):
                data = df[timepoints[timepoint]]
                enough = data.notna().sum(axis=1) >= min_reps
                pfx = f"{cell_line}_log2"

                means[f"{pfx}:mean_{treatment}_{timepoint}"] = data.mean(axis=1, skipna=True).where(enough)
                medians[f"{pfx}:median_{treatment}_{timepoint}"] = data.median(axis=1, skipna=True).where(enough)
                sds[f"{pfx}:sd_{treatment}_{timepoint}"] = data.std(axis=1, skipna=True).where(enough)

    new_cols = {**means, **medians, **sds}
    return pd.concat([df.copy(), pd.DataFrame(new_cols, index=df.index)], axis=1)


def dia_compute_fold_change(df: pd.DataFrame,
                            log2_groups: dict,
                            reference: str = "starve",
                            verbose: bool = True) -> pd.DataFrame:
    """
    Compute log2 fold change relative to the starve timepoint, per cell line × condition.

        log2:FC(timepoint) = log2:mean(timepoint) − log2:mean(starve)

    A site with no abundance detected in starve has no reference to divide by, so its
    fold change is undefined: the site is skipped and every FC of that cell line ×
    condition stays NaN for it. This is a per-site, per-cell-line decision — a site can
    have a usable FC in one cell line and none in another — and the counts are reported
    so the loss is visible rather than silent. NaN is used rather than 0 on purpose: 0
    would read as "no change" everywhere downstream.

    log2:FC_{treatment}_starve is computed too and is identically 0 by construction; the
    rest of the project relies on that structural zero.

    Output column names:
        {cell_line}_log2:FC_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:mean columns (produced by dia_compute_log2_stats).
        log2_groups: nested dict returned by dia_compute_log2_abs().
        reference: timepoint used as the baseline, default 'starve'.
        verbose: if True, print how many sites were skipped per cell line × condition.

    Returns:
        Copy of df with the new log2:FC columns appended.
    """
    fold_changes = {}
    skipped = []

    for cell_line, cell_groups in log2_groups.items():
        for condition, timepoints in cell_groups.items():
            treatment = condition.strip("_")

            ref_col = f"{cell_line}_log2:mean_{treatment}_{reference}"
            if ref_col not in df.columns:
                warnings.warn(f"dia_compute_fold_change: reference column '{ref_col}' not found "
                              f"— skipping FC for {cell_line} / {treatment}.")
                continue

            ref = df[ref_col]
            # Sites with no reference abundance: the subtraction below already leaves
            # them NaN, this only records how many they are.
            skipped.append({"cell_line": cell_line,
                            "condition": treatment,
                            "n_sites": len(df),
                            "n_no_starve": int(ref.isna().sum()),
                            "pct_no_starve": round(ref.isna().sum() / len(df) * 100, 1) if len(df) else 0.0,})

            for timepoint in _sort_timepoints_numeric(timepoints.keys()):
                mean_col = f"{cell_line}_log2:mean_{treatment}_{timepoint}"
                if mean_col not in df.columns:
                    continue
                fold_changes[f"{cell_line}_log2:FC_{treatment}_{timepoint}"] = df[mean_col] - ref

    if verbose and skipped:
        print(f"Sites without a '{reference}' reference (log2:FC left as NaN):")
        for row in skipped:
            print(f"  {row['cell_line']:<14} {row['condition']:<10} "
                  f"{row['n_no_starve']:>7} / {row['n_sites']} ({row['pct_no_starve']:.1f}%)")

    return pd.concat([df.copy(), pd.DataFrame(fold_changes, index=df.index)], axis=1)


def _dia_fc_columns(df: pd.DataFrame,
                    cell_line: str,
                    timepoints: dict,
                    treatment: str,
                    exclude: tuple) -> tuple:
    """
    List the log2:FC columns of one cell line × condition, split into all columns and
    the subset that may define a normalisation basis.

    Args:
        df: DataFrame holding the log2:FC columns.
        cell_line: cell-line prefix, e.g. 'BRAFS151A1'.
        timepoints: {timepoint: [log2:abs columns]} for this cell line × condition,
            i.e. one leaf of the dict returned by dia_compute_log2_abs().
        treatment: condition label without delimiters, e.g. 'EGF'.
        exclude: timepoint labels kept out of the basis, e.g. ('full', 'starve').

    Returns:
        Tuple (all_cols, basis_cols) of column names in experimental order; basis_cols
        is all_cols minus the excluded timepoints. Columns absent from df are dropped
        from both.
    """
    all_cols, basis_cols = [], []
    for timepoint in _sort_timepoints_numeric(timepoints.keys()):
        col = f"{cell_line}_log2:FC_{treatment}_{timepoint}"
        if col not in df.columns:
            continue
        all_cols.append(col)
        if str(timepoint) not in exclude:
            basis_cols.append(col)
    return all_cols, basis_cols


def dia_compute_scaled_fc(df: pd.DataFrame,
                          log2_groups: dict,
                          exclude_from_scale: tuple = ("full",),
                          verbose: bool = True) -> pd.DataFrame:
    """
    Scale the fold changes of each site so its largest stimulation response is ±1.

        log2:scaled(condition, timepoint) = log2:FC(condition, timepoint) / max(|log2:FC|)

    The denominator is taken per site **per cell line, jointly across that cell line's
    conditions**, so the relative amplitude between conditions is preserved (an INS arm
    that responds half as strongly as the EGF arm still reads as half). Only the
    timepoints outside `exclude_from_scale` enter the maximum.

    Why `full` is excluded by default: cells in full media are a different media state,
    not a response to the stimulation, and their |log2:FC| vs starve is routinely the
    largest value in the row. Including it makes the denominator "how different is full
    media from starvation", which squashes the actual response towards zero. The
    log2:scaled column for `full` is still written — it is simply allowed to exceed 1.

    Sites whose basis is all-NaN, or flat at exactly 0, give NaN rather than an infinite
    scale factor.

    Output column names:
        {cell_line}_log2:scaled_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:FC columns (produced by dia_compute_fold_change).
        log2_groups: nested dict returned by dia_compute_log2_abs().
        exclude_from_scale: timepoint labels kept out of the maximum, default ('full',).
            Pass () to use every timepoint, i.e. the compute_scaled_fc behaviour.
        verbose: if True, print per cell line how many sites got a usable scale factor.

    Returns:
        Copy of df with the new log2:scaled columns appended.
    """
    scaled_cols = {}
    report = []

    for cell_line, cell_groups in log2_groups.items():
        all_cols, basis_cols = [], []
        for condition, timepoints in cell_groups.items():
            cond_all, cond_basis = _dia_fc_columns(df,
                                                   cell_line=cell_line,
                                                   timepoints=timepoints,
                                                   treatment=condition.strip("_"),
                                                   exclude=tuple(exclude_from_scale),)
            all_cols.extend(cond_all)
            basis_cols.extend(cond_basis)

        if not all_cols:
            warnings.warn(f"dia_compute_scaled_fc: no log2:FC columns found for "
                          f"cell_line='{cell_line}' — skipped.")
            continue
        if not basis_cols:
            warnings.warn(f"dia_compute_scaled_fc: every timepoint of '{cell_line}' is in "
                          f"exclude_from_scale={exclude_from_scale} — skipped.")
            continue

        # replace(0, nan): a site flat at exactly 0 has no amplitude to scale by.
        max_abs_fc = df[basis_cols].abs().max(axis=1).replace(0, np.nan)

        for fc_col in all_cols:
            scaled_cols[fc_col.replace("log2:FC", "log2:scaled")] = df[fc_col] / max_abs_fc

        report.append({"cell_line": cell_line,
                       "n_scaled": int(max_abs_fc.notna().sum()),
                       "n_sites": len(df),})

    if verbose and report:
        print(f"log2:scaled — scale factor from timepoints excluding {tuple(exclude_from_scale)}:")
        for row in report:
            print(f"  {row['cell_line']:<14} {row['n_scaled']:>7} / {row['n_sites']} sites scaled")

    return pd.concat([df.copy(), pd.DataFrame(scaled_cols, index=df.index)], axis=1)


def dia_compute_zscore_fc(df: pd.DataFrame,
                          log2_groups: dict,
                          exclude_from_basis: tuple = ("full", "starve",),
                          min_timepoints: int = 3,
                          verbose: bool = True) -> pd.DataFrame:
    """
    Standardise each site's temporal profile, separately per cell line × condition.

        log2:zscore(timepoint) = (log2:FC(timepoint) − mean_t) / sd_t

    where mean_t and the population sd (ddof=0) are taken across the **stimulation**
    timepoints of that condition only — every condition of every cell line standardised
    independently. This removes amplitude, leaving the SHAPE of the response, which is
    what profile clustering should see.

    Two timepoints are excluded from the basis by default:
      - `full`, because full media is a different state rather than a response, and
        standardising over it makes a quarter of the resulting geometry "how different
        is this site in full media" (measured on hme1_2, clustering_method_decision.md §1);
      - `starve`, which is identically 0 in FC space by construction and so contributes
        a constant, not information.
    Both columns are still written — they are just expressed in the units the
    stimulation timepoints define, so log2:zscore at starve reads as "how far the
    baseline sits below the mean response", in SDs.

    Sites with fewer than `min_timepoints` measured basis timepoints, or a flat basis
    (sd = 0), give NaN for that cell line × condition. NaN timepoints are skipped when
    computing the mean and sd.

    Note: z-scoring is invariant to an additive shift, so standardising log2:FC gives the
    same answer as standardising log2:mean — log2:FC is used because the pipeline already
    produced it.

    Output column names:
        {cell_line}_log2:zscore_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:FC columns (produced by dia_compute_fold_change).
        log2_groups: nested dict returned by dia_compute_log2_abs().
        exclude_from_basis: timepoint labels kept out of the mean/sd, default
            ('full', 'starve'). Pass () for the compute_zscore_fc behaviour.
        min_timepoints: minimum number of non-NaN basis timepoints required, default 3.
            A sd over 1–2 points is not a shape, and the z-scores it produces are ±1 by
            construction rather than by biology.
        verbose: if True, print per cell line × condition how many sites were standardised.

    Returns:
        Copy of df with the new log2:zscore columns appended.
    """
    zscore_cols = {}
    report = []

    for cell_line, cell_groups in log2_groups.items():
        for condition, timepoints in cell_groups.items():
            treatment = condition.strip("_")
            all_cols, basis_cols = _dia_fc_columns(df,
                                                   cell_line=cell_line,
                                                   timepoints=timepoints,
                                                   treatment=treatment,
                                                   exclude=tuple(exclude_from_basis),)

            if not all_cols:
                warnings.warn(f"dia_compute_zscore_fc: no log2:FC columns found for "
                              f"cell_line='{cell_line}', condition='{treatment}' — skipped.")
                continue
            if not basis_cols:
                warnings.warn(f"dia_compute_zscore_fc: every timepoint of '{cell_line}' / "
                              f"'{treatment}' is in exclude_from_basis={exclude_from_basis} "
                              f"— skipped.")
                continue

            basis = df[basis_cols]
            enough = basis.notna().sum(axis=1) >= min_timepoints
            row_mean = basis.mean(axis=1).where(enough)
            row_std = basis.std(axis=1, ddof=0).replace(0, np.nan).where(enough)  # flat -> NaN

            for fc_col in all_cols:
                zscore_cols[fc_col.replace("log2:FC", "log2:zscore")] = (df[fc_col] - row_mean) / row_std

            report.append({"cell_line": cell_line,
                           "condition": treatment,
                           "n_zscored": int(row_std.notna().sum()),
                           "n_sites": len(df),})

    if verbose and report:
        print(f"log2:zscore — basis excludes {tuple(exclude_from_basis)}, "
              f"min_timepoints={min_timepoints}:")
        for row in report:
            print(f"  {row['cell_line']:<14} {row['condition']:<10} "
                  f"{row['n_zscored']:>7} / {row['n_sites']} sites standardised")

    return pd.concat([df.copy(), pd.DataFrame(zscore_cols, index=df.index)], axis=1)


def run_diapasef_transformations(df: pd.DataFrame,
                                 cell_lines: list = None,
                                 conditions: list = None,
                                 data_type: str = "raw:abs",
                                 min_reps: int = 1,
                                 reference: str = "starve",
                                 exclude_from_scale: tuple = ("full",),
                                 exclude_from_zscore_basis: tuple = ("full", "starve",),
                                 min_zscore_timepoints: int = 3,
                                 verbose: bool = True) -> pd.DataFrame:
    """
    Run the diaPASEF transformation chain on all cell lines at once.

    Transformations applied, in order:
        1. raw:mean, raw:median, raw:sd, raw:cv   (zeros treated as missing)
        2. log2:abs                               (per replicate, zeros treated as NaN)
        3. log2:mean, log2:median, log2:sd
        4. log2:FC                                (vs starve; no starve -> site skipped, NaN)
        5. log2:scaled                            (amplitude, per cell line across conditions)
        6. log2:zscore                            (shape, per cell line per condition)

    Steps 5 and 6 normalise the same log2:FC values in two different ways and neither
    reads the other, so both are written and the downstream analysis picks one — they are
    alternative representations, not a sequence. Their normalisation basis excludes `full`
    (and `starve` for the z-score) by default; see dia_compute_scaled_fc /
    dia_compute_zscore_fc for why, and pass () to reproduce the TMT-side behaviour.

    No differential statistics are computed here — those are done downstream in R/limma.

    Args:
        df: DataFrame with raw:abs replicate columns following the naming convention.
        cell_lines: list of cell-line prefixes; None (default) auto-detects all of them.
        conditions: list of condition substrings, e.g. ['_EGF_']; None auto-detects.
        data_type: DataType field of the input columns, default 'raw:abs'.
        min_reps: minimum detected replicates for a statistic to be reported, default 1.
        reference: baseline timepoint for the fold change, default 'starve'.
        exclude_from_scale: timepoints kept out of the log2:scaled denominator,
            default ('full',).
        exclude_from_zscore_basis: timepoints kept out of the log2:zscore mean/sd,
            default ('full', 'starve').
        min_zscore_timepoints: minimum non-NaN basis timepoints for a z-score, default 3.
        verbose: if True, print the per-step column counts and the FC skip report.

    Returns:
        Transformed DataFrame with all new columns appended. The input is not modified.
    """
    groups = dia_parse_groups(df,
                              cell_lines=cell_lines,
                              conditions=conditions,
                              data_type=data_type,)
    if not groups:
        raise ValueError(f"run_diapasef_transformations: no '{data_type}' replicate columns found.")

    if verbose:
        n_groups = sum(len(tps) for cg in groups.values() for tps in cg.values())
        print(f"Found {len(groups)} cell lines, "
              f"{n_groups} (cell line, condition, timepoint) groups.")

    n_before = df.shape[1]

    result = dia_compute_raw_stats(df, groups, min_reps=min_reps,)
    result, log2_groups = dia_compute_log2_abs(result, groups,)
    result = dia_compute_log2_stats(result, log2_groups, min_reps=min_reps,)
    result = dia_compute_fold_change(result, log2_groups, reference=reference, verbose=verbose,)
    result = dia_compute_scaled_fc(result,
                                   log2_groups,
                                   exclude_from_scale=exclude_from_scale,
                                   verbose=verbose,)
    result = dia_compute_zscore_fc(result,
                                   log2_groups,
                                   exclude_from_basis=exclude_from_zscore_basis,
                                   min_timepoints=min_zscore_timepoints,
                                   verbose=verbose,)

    if verbose:
        print(f"\nDone. Columns: {n_before} -> {result.shape[1]} "
              f"(+{result.shape[1] - n_before})")

    return result


# ---------------------------------------------------------------------------
# Step size and peak timing — TMT and diaPASEF alike
# ---------------------------------------------------------------------------
# `dia_log2_step_size()` is the diaPASEF twin of `log2_step_size()` above (same
# definition, all cell lines in one pass, exact first-field cell-line matching,
# one concat instead of column-by-column insertion).
#
# `add_peak_timepoints()` is NOT duplicated per platform: it selects its columns
# through `_enumerate_data_columns()`, which matches the cell line on the exact
# first field, so it is safe on the 8-cell-line diaPASEF table and behaves
# identically on the single-cell-line TMT tables.
# ---------------------------------------------------------------------------

def _enumerate_data_columns(df: pd.DataFrame,
                            data_type: str,
                            cell_lines: list = None,
                            conditions: list = None) -> dict:
    """
    Map every non-replicate data column of one data type to cell line, condition and timepoint.

    The cell line and the condition are read from their own fields of the column name rather
    than matched as substrings, so a name that prefixes another (BRAFS151A1 vs BRAFS151A2)
    cannot pull in both, and flat annotation columns (`site`, `peak:FC_...`, cluster labels)
    are ignored because they do not have the four mandatory fields.

    Args:
        df: DataFrame following the project naming convention.
        data_type: DataType field to collect, e.g. 'log2:FC' or 'log2:step'.
        cell_lines: cell-line prefixes to keep; None (default) keeps every one found.
        conditions: condition names to keep, with or without the surrounding underscores
            (e.g. 'EGF' or '_EGF_'); None keeps every one found.

    Returns:
        Nested dict {cell_line: {condition: {timepoint: column name}}}, with the timepoints of
        each condition in experimental order (full, starve, then ascending minutes).
    """
    wanted_conditions = None if conditions is None else [c.strip("_") for c in conditions]

    found: dict = {}
    for col in df.columns:
        info = _split_data_column(col)
        if info is None or info["data_type"] != data_type or info["replicate"]:
            continue
        if cell_lines is not None and info["cell_line"] not in cell_lines:
            continue
        if wanted_conditions is not None and info["condition"] not in wanted_conditions:
            continue
        found.setdefault(info["cell_line"], {}).setdefault(info["condition"], {})[info["timepoint"]] = col

    return {cell_line: {condition: {tp: cols[tp] for tp in _sort_timepoints_numeric(cols.keys())}
                        for condition, cols in conditions_found.items()}
            for cell_line, conditions_found in found.items()}


def dia_log2_step_size(df: pd.DataFrame,
                       cell_lines: list = None,
                       conditions: list = None,
                       baseline: str = "starve",
                       exclude_full: bool = True,
                       verbose: bool = True) -> pd.DataFrame:
    """
    Compute the step between consecutive timepoints of the log2:FC profile, for every cell line.

    Same definition as log2_step_size() (the TMT function, left untouched):

        log2:step(t_i) = log2:FC(t_i) − log2:FC(t_{i-1})

    with the baseline timepoint ('starve' by default) as t_0. Where log2:FC measures every
    timepoint against the same reference — so a site that rises early and stays up keeps a large
    FC forever — log2:step asks what changed *during that interval*.

    A step column is labelled by the timepoint it arrives at: `..._log2:step_EGF_5` is the change
    between 2 and 5 min. There is therefore no step column for the baseline itself, nor for
    'full', which is a separate media control rather than the timepoint preceding starve and is
    left out of the chain entirely (exclude_full=True). The baseline column is subtracted
    explicitly rather than assumed to be 0, so the function stays correct against another
    reference.

    The steps telescope: summing a condition's steps returns its last log2:FC.

    ⚠ The diaPASEF grid {2, 5, 10, 15, 20, 30, 90} is strongly unequal, so a step is an increment
    *per interval*, not a rate per minute — the 30 → 90 step covers 60 minutes and the 2 → 5 step
    covers 3. Divide by the interval width if a rate is wanted.

    Missing values propagate: one missing log2:FC blanks TWO step columns (the step into that
    timepoint and the step out of it). With DIA's per-run missingness this is common, so the
    verbose report counts the sites with a complete step series per cell line.

    Output column names:
        {cell_line}_log2:step_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:FC columns (produced by dia_compute_fold_change).
        cell_lines: cell-line prefixes to process; None (default) auto-detects all of them.
        conditions: condition names, e.g. ['_EGF_']; None auto-detects.
        baseline: timepoint used as the first reference of the chain, default 'starve'.
        exclude_full: if True (default) 'full' is left out of the chain entirely — no step column
            for it, and it is never used as a previous timepoint.
        verbose: if True, print the step columns produced and the complete-series counts.

    Returns:
        Copy of df with the new log2:step columns appended.
    """
    groups = _enumerate_data_columns(df, "log2:FC", cell_lines=cell_lines, conditions=conditions)
    if not groups:
        warnings.warn("dia_log2_step_size: no log2:FC columns found — nothing to do.")
        return df.copy()

    step_cols = {}
    report = []

    for cell_line, conditions_found in groups.items():
        for condition, tp_cols in conditions_found.items():
            timepoints = [tp for tp in tp_cols if not (exclude_full and tp == "full")]

            if baseline in timepoints:
                # The chain always starts at the baseline, whatever its position in the sort order.
                timepoints = [baseline] + [tp for tp in timepoints if tp != baseline]
            else:
                warnings.warn(
                    f"dia_log2_step_size: baseline timepoint '{baseline}' not found for "
                    f"'{cell_line}' / '{condition}' — the first available timepoint "
                    f"('{timepoints[0]}') is used as the chain reference instead and gets no "
                    f"step column."
                )

            made = []
            for previous_tp, timepoint in zip(timepoints[:-1], timepoints[1:]):
                step_col = f"{cell_line}_log2:step_{condition}_{timepoint}"
                step_cols[step_col] = df[tp_cols[timepoint]] - df[tp_cols[previous_tp]]
                made.append(step_col)

            if made:
                complete = df[[tp_cols[tp] for tp in timepoints]].notna().all(axis=1)
                report.append({"cell_line": cell_line,
                               "condition": condition,
                               "n_steps": len(made),
                               "n_complete": int(complete.sum()),
                               "n_sites": len(df),})

    if verbose and report:
        print(f"log2:step — {len(step_cols)} columns "
              f"(baseline '{baseline}'{', full excluded' if exclude_full else ''}):")
        for row in report:
            print(f"  {row['cell_line']:<14} {row['condition']:<10} {row['n_steps']} steps | "
                  f"complete series in {row['n_complete']:>7} / {row['n_sites']} sites")

    return pd.concat([df.copy(), pd.DataFrame(step_cols, index=df.index)], axis=1)


def dia_compute_wt_fold_change(df: pd.DataFrame,
                               cell_lines: list = None,
                               conditions: list = None,
                               reference_cell_line: str = "WT",
                               reference: str = "starve",
                               verbose: bool = True) -> pd.DataFrame:
    """
    Compute the log2 fold change of every cell line against the starve of the reference (WT) cell line.

        log2:wtFC(cell line X, t) = log2:mean(X, t) − log2:mean(WT, starve)

    log2:FC compares each cell line with its own starve, so it removes any difference in
    the baseline between cell lines. log2:wtFC puts every cell line on one common baseline
    instead, so a mutant whose site is already higher at rest shows that offset at every
    timepoint:
      - for WT, log2:wtFC is identical to log2:FC (full and starve included);
      - for a mutant, log2:wtFC_starve = log2:mean(X, starve) − log2:mean(WT, starve) is the
        basal difference between X and WT, no longer a structural zero, and
        log2:wtFC(t) = log2:FC(t) + log2:wtFC_starve.

    Columns are written for every timepoint present, `full` and `starve` included. The
    reference is matched per condition: X's EGF arm is compared with WT's EGF starve.

    ⚠ log2:wtFC mixes the response with the baseline difference between cell lines, and
    that difference also contains whatever differs between the cultures and runs (loading,
    clone, batch) — diaPASEF has no between-cell-line normalisation. Read a mutant's
    starve column as "basal difference plus technical offset", not as pure biology.

    Missing values: a site with no WT starve has no reference, so every log2:wtFC of that
    site stays NaN in every cell line (NaN, never 0). A site measured in X but not in WT
    starve is therefore lost here even if its own log2:FC exists; the counts are reported.
    The reverse also happens: a mutant site with no starve of its own has no log2:FC but
    does get a log2:wtFC, as long as WT starve was measured.

    Output column names:
        {cell_line}_log2:wtFC_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:mean columns (produced by run_diapasef_transformations /
            dia_compute_log2_stats).
        cell_lines: cell-line prefixes to process, matched on the exact first field; None
            (default) processes every cell line with log2:mean columns. The reference cell
            line does not have to be in this list, but its columns must be in df.
        conditions: condition names, e.g. ['_EGF_'] or ['EGF']; None auto-detects.
        reference_cell_line: cell line whose baseline is the common reference, default 'WT'.
        reference: timepoint of the reference cell line used as baseline, default 'starve'.
        verbose: if True, print per cell line × condition how many sites got a log2:wtFC.

    Returns:
        Copy of df with the new log2:wtFC columns appended.
    """
    groups = _enumerate_data_columns(df, "log2:mean", cell_lines=cell_lines, conditions=conditions)
    reference_groups = _enumerate_data_columns(df, "log2:mean", cell_lines=[reference_cell_line],
                                               conditions=conditions)
    if not groups:
        warnings.warn("dia_compute_wt_fold_change: no log2:mean columns found — nothing to do.")
        return df.copy()
    if reference_cell_line not in reference_groups:
        raise ValueError(f"dia_compute_wt_fold_change: no log2:mean columns for reference "
                         f"cell line '{reference_cell_line}'.")

    wt_fc_cols = {}
    report = []

    for cell_line, conditions_found in groups.items():
        for condition, tp_cols in conditions_found.items():
            ref_col = reference_groups[reference_cell_line].get(condition, {}).get(reference)
            if ref_col is None:
                warnings.warn(f"dia_compute_wt_fold_change: '{reference_cell_line}_log2:mean_"
                              f"{condition}_{reference}' not found — skipping log2:wtFC for "
                              f"{cell_line} / {condition}.")
                continue

            ref = df[ref_col]
            for timepoint, mean_col in tp_cols.items():
                wt_fc_cols[f"{cell_line}_log2:wtFC_{condition}_{timepoint}"] = df[mean_col] - ref

            # Sites that have their own starve (so a log2:FC) but no reference starve: they get
            # no log2:wtFC, which is the one loss this step adds on top of log2:FC.
            own_starve = tp_cols.get(reference)
            measured = df[list(tp_cols.values())].notna().any(axis=1)
            lost = (df[own_starve].notna() & ref.isna() & measured) if own_starve is not None else ref.isna() & False
            report.append({"cell_line": cell_line,
                           "condition": condition,
                           "n_timepoints": len(tp_cols),
                           "n_with_wtfc": int((measured & ref.notna()).sum()),
                           "n_no_reference": int(ref.isna().sum()),
                           "n_own_starve_lost": int(lost.sum()),
                           "n_sites": len(df),})

    if verbose and report:
        print(f"log2:wtFC — {len(wt_fc_cols)} columns, baseline '{reference_cell_line}' / '{reference}':")
        for row in report:
            print(f"  {row['cell_line']:<14} {row['condition']:<8} {row['n_timepoints']} tps | "
                  f"wtFC at >=1 tp: {row['n_with_wtfc']:>6} / {row['n_sites']} | "
                  f"no {reference_cell_line} {reference}: {row['n_no_reference']:>6} | "
                  f"own {reference} but no {reference_cell_line} {reference}: {row['n_own_starve_lost']:>6}")

    return pd.concat([df.copy(), pd.DataFrame(wt_fc_cols, index=df.index)], axis=1)


def dia_compute_full_fold_change(df: pd.DataFrame,
                                 cell_lines: list = None,
                                 conditions: list = None,
                                 reference: str = "full",
                                 verbose: bool = True,) -> pd.DataFrame:
    """
    Compute the log2 fold change of every cell line against its OWN full-media control.

        log2:FFC(cell line X, t) = log2:mean(X, t) − log2:mean(X, full)

    diaPASEF counterpart of the TMT `compute_full_fold_change()`. Where log2:FC uses each
    cell line's own starve and log2:wtFC uses the WT starve, log2:FFC uses each cell line's
    own full-media sample, so:
      - log2:FFC_full is identically 0;
      - log2:FFC_starve = −log2:FC_full, i.e. the effect of the 2 h starvation itself;
      - log2:FFC(t) = log2:FC(t) − log2:FC_full.

    Columns are written for every timepoint present, `full` and `starve` included, in the
    same numeric temporal order as log2:FC (full, starve, 2, 5, 10, 15, 20, 30, 90). The
    reference is matched per cell line and per condition.

    Missing values: a site with no full-media abundance in cell line X has no reference, so
    every log2:FFC of that site stays NaN in X (NaN, never 0). This is independent of the
    starve: a site can have a log2:FC but no log2:FFC, or the reverse; the counts are reported.

    Output column names:
        {cell_line}_log2:FFC_{treatment}_{timepoint}

    Args:
        df: DataFrame with log2:mean columns (produced by run_diapasef_transformations /
            dia_compute_log2_stats).
        cell_lines: cell-line prefixes to process, matched on the exact first field; None
            (default) processes every cell line with log2:mean columns.
        conditions: condition names, e.g. ['_EGF_'] or ['EGF']; None auto-detects.
        reference: timepoint used as the baseline, default 'full'.
        verbose: if True, print per cell line × condition how many sites got a log2:FFC.

    Returns:
        Copy of df with the new log2:FFC columns appended.
    """
    groups = _enumerate_data_columns(df,
                                     "log2:mean",
                                     cell_lines=cell_lines,
                                     conditions=conditions,)
    if not groups:
        warnings.warn("dia_compute_full_fold_change: no log2:mean columns found — nothing to do.")
        return df.copy()

    ffc_cols = {}
    report = []

    for cell_line, conditions_found in groups.items():
        for condition, tp_cols in conditions_found.items():
            ref_col = tp_cols.get(reference)
            if ref_col is None:
                warnings.warn(f"dia_compute_full_fold_change: '{cell_line}_log2:mean_{condition}_"
                              f"{reference}' not found — skipping log2:FFC for {cell_line} / {condition}.")
                continue

            ref = df[ref_col]
            for timepoint, mean_col in tp_cols.items():      # already in temporal order
                ffc_cols[f"{cell_line}_log2:FFC_{condition}_{timepoint}"] = df[mean_col] - ref

            measured = df[list(tp_cols.values())].notna().any(axis=1)
            report.append({"cell_line": cell_line,
                           "condition": condition,
                           "n_timepoints": len(tp_cols),
                           "n_with_ffc": int((measured & ref.notna()).sum()),
                           "n_no_reference": int((measured & ref.isna()).sum()),
                           "n_sites": len(df),})

    if verbose and report:
        print(f"log2:FFC — {len(ffc_cols)} columns, baseline: own '{reference}':")
        for row in report:
            print(f"  {row['cell_line']:<14} {row['condition']:<8} {row['n_timepoints']} tps | "
                  f"FFC at >=1 tp: {row['n_with_ffc']:>6} / {row['n_sites']} | "
                  f"measured but no {reference}: {row['n_no_reference']:>6}")

    return pd.concat([df.copy(), pd.DataFrame(ffc_cols, index=df.index)], axis=1)


def add_peak_timepoints(df: pd.DataFrame,
                        cell_lines: list = None,
                        conditions: list = None,
                        data_types: tuple = ("log2:FC", "log2:step",),
                        exclude_timepoints: tuple = ("full", "starve",),
                        verbose: bool = True) -> pd.DataFrame:
    """
    Label, per site, the timepoint at which each profile reaches its largest absolute value.

    Two questions, one per data type:

        {cell_line}_peak:FC_{condition}    at which timepoint is |log2:FC| largest?
                                           — when the site is furthest from its starve baseline
        {cell_line}_peak:step_{condition}  at which timepoint is |log2:step| largest?
                                           — during which interval did the site change most

    The comparison is on the ABSOLUTE value, so a downregulated site peaks at its deepest point
    and the largest negative step counts as a peak. The direction is therefore not recoverable
    from these columns alone; read the corresponding log2:FC / log2:step value for the sign.

    A step column is named after the timepoint it arrives at, so `peak:step = "5"` means the
    biggest change happened between the previous timepoint and 5 min, not after 5 min.

    The value stored is the timepoint LABEL as a string ('2', '10', '90'), not a number, and NaN
    for a site whose whole profile is missing. Ties go to the earliest timepoint. A site with a
    partially missing profile is scored over the timepoints it does have — the label is the peak
    of what was measured, which for the sparse DIA sites is not the same claim as the peak of the
    true profile.

    Note these columns do not carry a timepoint field, so they do not follow the
    {CellLine}_{DataType}_{Treatment}_{TimePoint} scheme and `ColumnSpec.select()` will not
    return them — they are flat per-site annotations, like the kinase-prediction columns.

    Args:
        df: DataFrame with the log2:FC (and, for peak:step, log2:step) columns.
        cell_lines: cell-line prefixes to process; None (default) auto-detects all of them.
        conditions: condition names, e.g. ['_EGF_']; None auto-detects.
        data_types: data types to summarise; the output name replaces 'log2' with 'peak', so
            ('log2:FC', 'log2:step') gives peak:FC and peak:step. A data type absent from df is
            skipped with a warning.
        exclude_timepoints: timepoints never allowed to win, default ('full', 'starve') — 'full'
            is a media control rather than a response, and log2:FC at 'starve' is identically 0.
            Step columns never include either, so the setting only affects peak:FC.
        verbose: if True, print how often each timepoint wins, per cell line and condition.

    Returns:
        Copy of df with the new peak columns appended.
    """
    peak_cols = {}
    report = []

    for data_type in data_types:
        groups = _enumerate_data_columns(df, data_type, cell_lines=cell_lines, conditions=conditions)
        if not groups:
            warnings.warn(f"add_peak_timepoints: no '{data_type}' columns found — skipped.")
            continue

        suffix = "peak:" + data_type.split(":")[-1]

        for cell_line, conditions_found in groups.items():
            for condition, tp_cols in conditions_found.items():
                timepoints = [tp for tp in tp_cols if tp not in exclude_timepoints]
                if not timepoints:
                    warnings.warn(
                        f"add_peak_timepoints: every timepoint of '{cell_line}' / '{condition}' "
                        f"is in exclude_timepoints={exclude_timepoints} — skipped."
                    )
                    continue

                values = df[[tp_cols[tp] for tp in timepoints]].to_numpy(dtype=float)
                magnitudes = np.abs(values)
                missing = np.isnan(magnitudes)

                # -inf for missing so argmax never selects one; ties keep the earliest timepoint.
                winner = np.argmax(np.where(missing, -np.inf, magnitudes), axis=1)
                labels = np.array(timepoints, dtype=object)[winner]
                labels = np.where(missing.all(axis=1), None, labels)

                peak_col = f"{cell_line}_{suffix}_{condition}"
                peak_cols[peak_col] = pd.Series(labels, index=df.index, dtype=object)

                report.append({"column": peak_col,
                               "counts": peak_cols[peak_col].value_counts(),
                               "n_missing": int(peak_cols[peak_col].isna().sum()),
                               "timepoints": timepoints,})

    if verbose and report:
        print(f"peak timepoints — {len(peak_cols)} columns:")
        for row in report:
            counts = row["counts"]
            shown = ", ".join(f"{tp}: {counts.get(tp, 0)}" for tp in row["timepoints"])
            print(f"  {row['column']:<34} {shown} | no data: {row['n_missing']}")

    return pd.concat([df.copy(), pd.DataFrame(peak_cols, index=df.index)], axis=1)


def _timepoint_label(value):
    """
    Normalise a stored peak label to the string form add_peak_timepoints writes.

    A peak column read back from a .tsv is parsed as float when it holds only minutes
    (10 -> 10.0), so it would never equal the string '10'.

    Args:
        value: stored label (str, int, float or NaN).

    Returns:
        The label as a string ('10', 'full'), or None for a missing value.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def add_peak_rise(df: pd.DataFrame,
                  cell_lines: list = None,
                  conditions: list = None,
                  exclude_timepoints: tuple = ("full", "starve",),
                  nan_on_gap: bool = True,
                  gap_scope: str = "series",
                  verbose: bool = True,) -> pd.DataFrame:
    """
    Label, per site, the largest step that BUILDS the peak: {cell_line}_peak:rise_{condition}.

    `peak:step` (add_peak_timepoints) is the largest |log2:step| anywhere in the profile, so on a
    transient site the fall after the maximum often wins. `peak:rise` answers a narrower question:
    in which interval did the site move most TOWARDS its maximum? Three rules:

        1. window — only steps arriving at or before the peak:FC timepoint. A step column is
           named after the timepoint it arrives at, so the step INTO the peak is included; a
           site peaking at the first stimulation timepoint gets that timepoint.
        2. direction — only steps with the same sign as log2:FC at the peak, and the largest of
           those wins (most positive for an upregulated site, most negative for a downregulated
           one). Ties go to the earliest timepoint. A peak with log2:FC exactly 0 gives NaN.
        3. continuity — with nan_on_gap=True, a site with a missing timepoint in the time series
           gets NaN (a step across a gap does not exist, so the largest rise cannot be located).
           gap_scope sets where a gap counts: 'series' = any stimulation timepoint (starve to the
           last timepoint; a gap after the peak also means the measured peak may not be the true
           one), 'window' = only timepoints up to the peak. With nan_on_gap=False the largest
           same-direction step among the observed ones in the window is used.

    With a complete window the steps sum to log2:FC at the peak, so at least one step has the
    peak's sign and the label always exists. peak:FC is recomputed here with the same rule as
    add_peak_timepoints (largest |log2:FC|, exclude_timepoints removed, ties to the earliest), so
    the function does not depend on a stored peak column; if one is present, disagreements are
    reported. Like the other peak columns this is a flat per-site annotation, ignored by
    ColumnSpec.select(). An existing peak:rise column is replaced.

    Args:
        df: DataFrame with the log2:FC and log2:step columns.
        cell_lines: cell-line prefixes to process; None (default) auto-detects all of them.
        conditions: condition names, e.g. ['_EGF_'] or ['EGF']; None auto-detects.
        exclude_timepoints: timepoints never allowed to be the peak:FC, default ('full', 'starve'),
            as in add_peak_timepoints.
        nan_on_gap: if True (default), sites with a missing log2:FC in the gap_scope range get NaN.
        gap_scope: 'series' (default) or 'window', see rule 3. Ignored when nan_on_gap is False.
        verbose: if True, print how often each timepoint wins, how many sites were blanked by a
            gap, and how many differ from peak:step.

    Returns:
        Copy of df with one {cell_line}_peak:rise_{condition} column per cell line and condition
        (timepoint label as string, NaN where undefined).
    """
    if gap_scope not in ("series", "window"):
        raise ValueError(f"gap_scope must be 'series' or 'window', got {gap_scope!r}")

    fc_groups = _enumerate_data_columns(df,
                                        "log2:FC",
                                        cell_lines=cell_lines,
                                        conditions=conditions,)
    step_groups = _enumerate_data_columns(df,
                                          "log2:step",
                                          cell_lines=cell_lines,
                                          conditions=conditions,)
    if not fc_groups or not step_groups:
        warnings.warn("add_peak_rise: no log2:FC or no log2:step columns found — nothing added.")
        return df.copy()

    rise_cols = {}
    report = []

    for cell_line, fc_conditions in fc_groups.items():
        for condition, fc_cols in fc_conditions.items():
            step_cols = step_groups.get(cell_line, {}).get(condition)
            if not step_cols:
                warnings.warn(f"add_peak_rise: no log2:step columns for '{cell_line}' / '{condition}' — skipped.")
                continue

            # Step timepoints are the stimulation series in order; the peak can only be one of them.
            step_tps = list(step_cols.keys())
            peak_tps = [tp for tp in fc_cols if tp not in exclude_timepoints and tp in step_cols]
            if not peak_tps:
                warnings.warn(f"add_peak_rise: no usable timepoints for '{cell_line}' / '{condition}' — skipped.")
                continue

            fc = df[[fc_cols[tp] for tp in peak_tps]].to_numpy(dtype=float)
            steps = df[[step_cols[tp] for tp in step_tps]].to_numpy(dtype=float)
            n_sites = len(df)

            # peak:FC, same rule as add_peak_timepoints: largest |FC|, ties to the earliest.
            fc_missing = np.isnan(fc)
            no_peak = fc_missing.all(axis=1)
            peak_idx = np.argmax(np.where(fc_missing, -np.inf, np.abs(fc)), axis=1)
            peak_value = fc[np.arange(n_sites), peak_idx]
            peak_sign = np.sign(peak_value)

            # Position of each site's peak in the step series -> window mask (steps up to the peak).
            peak_pos = np.array([step_tps.index(tp) for tp in peak_tps])[peak_idx]
            positions = np.arange(len(step_tps))
            in_window = positions[None, :] <= peak_pos[:, None]

            step_missing = np.isnan(steps)
            if gap_scope == "series":
                has_gap = step_missing.any(axis=1)
            else:
                has_gap = (step_missing & in_window).any(axis=1)

            # Same-direction steps inside the window; everything else can never win.
            signed = steps * peak_sign[:, None]
            candidate = in_window & ~step_missing & (signed > 0)
            winner = np.argmax(np.where(candidate, signed, -np.inf), axis=1)
            labels = np.array(step_tps, dtype=object)[winner]

            undefined = no_peak | (peak_sign == 0) | ~candidate.any(axis=1)
            blanked_by_gap = np.zeros(n_sites, dtype=bool)
            if nan_on_gap:
                blanked_by_gap = has_gap & ~undefined
                undefined = undefined | has_gap
            labels = np.where(undefined, None, labels)

            rise_col = f"{cell_line}_peak:rise_{condition}"
            rise_cols[rise_col] = pd.Series(labels, index=df.index, dtype=object)

            # Diagnostics against the stored peak columns, when present.
            stored_fc = f"{cell_line}_peak:FC_{condition}"
            fc_mismatch = None
            if stored_fc in df.columns:
                recomputed = np.where(no_peak, None, np.array(peak_tps, dtype=object)[peak_idx])
                stored = df[stored_fc].map(_timepoint_label)
                fc_mismatch = int(sum(a != b for a, b in zip(recomputed, stored)))
            stored_step = f"{cell_line}_peak:step_{condition}"
            differs_from_step = None
            if stored_step in df.columns:
                step_vals = df[stored_step].map(_timepoint_label)
                both = rise_cols[rise_col].notna() & step_vals.notna()
                differs_from_step = (int((rise_cols[rise_col][both] != step_vals[both]).sum()), int(both.sum()))

            report.append({"column": rise_col,
                           "counts": rise_cols[rise_col].value_counts(),
                           "n_missing": int(rise_cols[rise_col].isna().sum()),
                           "n_gap": int(blanked_by_gap.sum()),
                           "fc_mismatch": fc_mismatch,
                           "differs_from_step": differs_from_step,
                           "timepoints": step_tps,})

    if verbose and report:
        print(f"peak:rise — {len(rise_cols)} columns (nan_on_gap={nan_on_gap}, gap_scope='{gap_scope}'):")
        for row in report:
            counts = row["counts"]
            shown = ", ".join(f"{tp}: {counts.get(tp, 0)}" for tp in row["timepoints"])
            print(f"  {row['column']:<36} {shown} | NaN: {row['n_missing']} (of which gap: {row['n_gap']})")
            if row["differs_from_step"] is not None:
                n_diff, n_both = row["differs_from_step"]
                print(f"      differs from stored peak:step in {n_diff} of {n_both} sites with both")
            if row["fc_mismatch"]:
                print(f"      ⚠ recomputed peak:FC disagrees with the stored column in {row['fc_mismatch']} sites")

    out = df.drop(columns=[c for c in rise_cols if c in df.columns])
    return pd.concat([out, pd.DataFrame(rise_cols, index=df.index)], axis=1)


#----------------------
# Merging PhosphoSitePlus data
#----------------------

def get_average_score(protein_id: str,
                      localized_phsopho: str,
                      phospho_lookup: dict):
    """
    Extract all individual sites, look up their functional scores,
    and return the average (ignoring NaN/NA values).
    Args:
        protein_id : str (uniprot ID)
        localized_phsopho : str (residues with localized phosphorylations)
        phospho_lookup : dict
    Returns:
        funtional_score value if 1 phosphorylated site was localized
        Average functional_score if more than one phosphorylated site was localized
        NaN if no phsopho was localized

    """
    # Extract all individual sites from the string e.g. "S23T26" -> ["S23", "T26"]
    sites = re.findall(r'[A-Z]\d+', localized_phsopho) if isinstance(localized_phsopho, str) else []

    if not sites:
        return float("nan")

    scores = []
    for site in sites:
        score = phospho_lookup.get((protein_id, site), float("nan"))
        try:
            scores.append(float(score))
        except (ValueError, TypeError):
            pass  # skip "NA" strings and actual NaNs

    return float("nan") if not scores else sum(scores) / len(scores)

def merge_functional_score(df: pd.DataFrame,
                           phosphosite_df: pd.DataFrame,
                           ph_residue: str,
                           ph_position: str,) -> pd.DataFrame:
    """
    Match phosphosites from experimental data (df) with phosphoPlus annotations (phosphosite_df).

    Args:
        df : pd.DataFrame
        phosphosite_df : pd.DataFrame
        ph_residue : str
            Column name in phosphosite_df for the amino acid residue (e.g. 'aa').
        ph_position : str
            Column name in phosphosite_df for the sequence position (e.g. 'prot_seq_position').

    Returns
        pd.DataFrame: with functional score added
    """
    result = df.copy()
    info_df = phosphosite_df.copy()

    # Build the "info_column" key in phosphoPlus: combine residue + position (e.g. "S12")
    if ph_residue == ph_position:
        info_df["info_column"] = info_df[ph_residue].astype(str)
    else:
        # Fix: use + operator for Series string concatenation, not "".join()
        info_df["info_column"] = info_df[ph_residue].astype(str) + info_df[ph_position].astype(str)

    # Build a lookup dictionary from PhosphoPlus dataset
    phospho_lookup = info_df.set_index(["protein_Id", "info_column"])["functional_score"].to_dict()

    # Extract the localization label part form the site column
    if "~" in result["site"].iloc[0]:
        result["_loc_label"] = (result["site"].str.split("~").str[0].str.split("_").str[-1])
    else:
        result["_loc_label"] = (result["site"].str.split("_").str[-1])

    # Apply the lookup dictionary and the averaging fucntion
    result["functional_score"] = result.apply(lambda row: get_average_score(row["protein_Id"], row["_loc_label"], phospho_lookup), axis=1)

    result = result.drop(columns=["_loc_label"])

    return result

def get_column_infos(protein_id: str,
                     site_str: str,
                     phospho_lookup: dict) -> str:
    """
        Extract all individual sites, look up their info values,
        and return them concatenated with '|'.
        Args:
            protein_id : str (uniprot ID)
            site_str : str (residues with localized phosphorylations)
            phospho_lookup : dict {(protein_id, site): info_value}
        Returns:
            str with info values concatenated with '|'
            NaN if no phospho was localized
        """

    # Extract all individual sites from the string e.g. "S23T26" -> ["S23", "T26"]
    sites = re.findall(r'[A-Z]\d+', site_str) if isinstance(site_str, str) else []

    if not sites:
        return float("nan")

    infos = []
    for site in sites:
        value = phospho_lookup.get((protein_id, site), None)
        if value is not None and not (isinstance(value, float) and pd.isna(value)):
            infos.append(str(value))

    return float("nan") if not infos else "|".join(infos)


def merge_phosphoplus_info(df: pd.DataFrame,
                           phosphosite_df: pd.DataFrame,
                           ph_residue: str,
                           ph_position: str,
                           adding_info: list,
                           regulatory_sites: bool = False) -> pd.DataFrame:
    """
    Add extra info columns from phosphoPlus to experimental data.
    If a site has multiple localizations, values are concatenated with '|'.
    Args:
        df : pd.DataFrame
        phosphosite_df : pd.DataFrame
        ph_residue : str
        ph_position : str
        adding_info : list of column names to add from phosphosite_df
    Returns:
        pd.DataFrame with new info columns added
    """
    result = df.copy()
    info_df = phosphosite_df.copy()

    # Build the "info_column" key in phosphoPlus: combine residue + position (e.g. "S12")
    if regulatory_sites == True:
        info_df["info_column"] = info_df["MOD_RSD"].str.split("-").str[0]
    else:
        if ph_residue == ph_position:
            info_df["info_column"] = info_df[ph_residue].astype(str)
        else:
            # Fix: use + operator for Series string concatenation, not "".join()
            info_df["info_column"] = info_df[ph_residue].astype(str) + info_df[ph_position].astype(str)

    # Extract the localization label part form the site column
    if "~" in result["site"].iloc[0]:
        result["_loc_label"] = (result["site"].str.split("~").str[0].str.split("_").str[-1])
    else:
        result["_loc_label"] = (result["site"].str.split("_").str[-1])

    for info in adding_info:
        # Build a lookup dictionary from PhosphoPlus dataset
        phospho_lookup = info_df.set_index(["protein_Id", "info_column"])[info].to_dict()

        result[info] = result.apply(lambda row: get_column_infos(row["protein_Id"], row["_loc_label"], phospho_lookup), axis=1)

    result = result.drop(columns=["_loc_label"])
    return result


#----------------------
# Merging limma statistics
#----------------------

# Statistics columns written by the limma notebooks. The optional "vs<Line>" tag covers contrasts
# against a reference cell line (proteome: `limmaFCvsWT`, `FDRvsWT`, `FFDRvsWT`, ...); without it
# (before 2026-11-23) merge_limma_results treated those columns as identifiers and dropped them.
_LIMMA_STAT_PATTERN = re.compile(
    r"_log2:(limmaFC|pvalue|FDR|adjustedFDR|Fpvalue|FFDR|adjustedFFDR)(vs[A-Za-z0-9]+)?_|_n_cell_lines_tested_"
)


def merge_limma_results(df: pd.DataFrame,
                        limma_path,
                        key: str = "site",
                        verbose: bool = True) -> pd.DataFrame:
    """
    Merge the limma statistics table into a transformed dataset.

    The statistics themselves are computed in R, which writes one
    {dataset}_limma_pvalues.tsv per dataset keyed by `site`. This function joins that
    table back onto the Python frame so the rest of the pipeline can use the p-values.

    The merge is a left join on `key`, so every row of df is kept. Sites that limma did not
    test (those below its MIN_PLEX threshold, i.e. detected in too few TMT plexes to have a
    variance estimate) receive NaN rather than being dropped.

    Only **statistics** columns are taken from the limma table (`log2:limmaFC`, `pvalue`,
    `FDR`, `adjustedFDR`, `Fpvalue`, `FFDR`, `adjustedFFDR`, `n_cell_lines_tested`).
    Any other non-key column it carries (e.g. `site` when joining on `peptide_index`) is an
    identifier, and the dataset's own copy is kept. Before 2026-10-07 every non-key column
    was treated as a statistic, so joining on `peptide_index` replaced the dataset's `site`
    with limma's — NaN for every site limma did not test (27,264 of 71,087 rows in
    `20261007_peptide_MS2quant_None_batchCorrected_complete.tsv`).

    Re-running the merge is safe: any limma column already present in df is removed first,
    so the join never produces _x / _y suffixed duplicates.

    Args:
        df: transformed dataset containing the key column.
        limma_path: path to the {dataset}_limma_pvalues.tsv written by the R notebook, or
            the limma table already loaded as a DataFrame (e.g. after deriving the key
            column in memory, so the R output never has to be re-saved).
        key: column to join on, default 'site'.
        verbose: if True, print how many sites carry statistics after the merge.

    Returns:
        Copy of df with the limma columns appended. The original DataFrame is not modified.
    """
    if isinstance(limma_path, pd.DataFrame):
        limma_df = limma_path
        limma_path = "<limma DataFrame>"
    else:
        limma_df = pd.read_csv(limma_path, sep="\t", low_memory=False)

    if key not in df.columns:
        raise KeyError(f"merge_limma_results: '{key}' not found in the dataset columns.")
    if key not in limma_df.columns:
        raise KeyError(f"merge_limma_results: '{key}' not found in '{limma_path}'.")

    # Keep only the key + statistics columns: identifier columns of the limma table must
    # never overwrite the dataset's own (see docstring).
    id_cols = [col for col in limma_df.columns
               if col != key and not _LIMMA_STAT_PATTERN.search(col)]
    if id_cols:
        if verbose:
            print(f"  ignoring non-statistics column(s) of the limma table: {id_cols}")
        limma_df = limma_df.drop(columns=id_cols)

    if limma_df[key].duplicated().any():
        raise ValueError(
            f"merge_limma_results: '{key}' is not unique in '{limma_path}' — the join would duplicate rows."
        )
    if df[key].duplicated().any():
        warnings.warn(
            f"merge_limma_results: '{key}' is not unique in the dataset — limma statistics will be repeated across the duplicated rows."
        )

    stat_cols = [col for col in limma_df.columns if col != key]

    # Drop any previous merge so re-running does not create _x / _y suffixes.
    already_present = [col for col in stat_cols if col in df.columns]
    result = df.drop(columns=already_present) if already_present else df.copy()
    if already_present and verbose:
        print(f"  replacing {len(already_present)} limma column(s) from a previous merge")

    result = result.merge(limma_df, on=key, how="left")

    if verbose:
        # A site counts as tested if it carries ANY statistic. Counting the first column only
        # undercounts on diaPASEF, where each cell line is fitted separately and a single
        # contrast is NA whenever that timepoint was never observed (27,096 vs 43,823 sites).
        matched = result[stat_cols].notna().any(axis=1).sum()
        unmatched_in_limma = (~limma_df[key].isin(df[key])).sum()
        print(f"  merged {len(stat_cols)} limma columns from {limma_path}")
        print(f"  {matched} / {len(result)} sites carry statistics "
              f"({len(result) - matched} not tested by limma)")
        if unmatched_in_limma:
            warnings.warn(
                f"merge_limma_results: {unmatched_in_limma} site(s) in '{limma_path}' are absent from the dataset and were discarded by the left join."
            )

    return result






#----------------------
# Merging SIGNOR kinase -> phosphosite annotations
#----------------------

_SIGNOR_RESIDUE = re.compile(r"(Ser|Thr|Tyr)\s*(\d+)")
_SIGNOR_AA = {"Ser": "S", "Thr": "T", "Tyr": "Y"}
_SITE_RESIDUES = re.compile(r"_((?:[STY]\d+)+)$")
_ONE_RESIDUE = re.compile(r"[STY]\d+")
SIGNOR_COLUMNS = ["signor_kinase", "signor_effect", "signor_site"]


def load_signor_phosphorylations(path,
                                 mechanisms: tuple = ("phosphorylation",),
                                 kinase_column: str = "IDA",) -> pd.DataFrame:
    """
    Read the SIGNOR phosphorylation export and reduce it to one row per (substrate site, kinase).

    ENTITYA is the enzyme, ENTITYB the substrate whose residue is modified. Rows are kept only
    when ENTITYB is a UniProt protein (DATABASEB == 'UNIPROT') and RESIDUE names at least one
    Ser/Thr/Tyr. Rows with an empty RESIDUE (the modified residue is not known) are skipped, as
    are His residues. RESIDUE values such as 'Ser189; Ser283' or 'Tyr 132' are parsed into one row
    per residue. The kinase is reported by its identifier IDA (UniProt accession, e.g. 'P28482')
    by default; for a protein family or complex IDA is a SIGNOR id ('SIGNOR-PF25' = MEK1/2,
    'SIGNOR-C17' = CyclinB/CDK1), not a UniProt accession.

    Args:
        path: path to the SIGNOR tsv (e.g. External_Data/Metadata/Signor/
            human_phosphorylations_09_10_26_signor.tsv), or the table already loaded.
        mechanisms: MECHANISM values to keep. The default keeps 'phosphorylation' only; the
            export also holds 'dephosphorylation' rows, where ENTITYA is a phosphatase. Pass
            ("phosphorylation", "dephosphorylation") to keep both.
        kinase_column: SIGNOR column reported as signor_kinase: 'IDA' (default, the kinase's
            UniProt / SIGNOR id) or 'ENTITYA' (its name, e.g. 'MAPK1').

    Returns:
        DataFrame with columns protein_Id (= IDB), residue (one-letter + position, e.g. 'S20',
        the format of the dataset `site` key), signor_kinase (= kinase_column) and signor_effect
        (= EFFECT), with exact duplicates (same site, kinase and effect from several papers)
        removed.

    """
    signor = path if isinstance(path, pd.DataFrame) else pd.read_csv(path, sep="\t", dtype=str)
    keep = (signor["MECHANISM"].isin(mechanisms)
            & (signor["DATABASEB"] == "UNIPROT")
            & signor["RESIDUE"].notna()
            & (signor["RESIDUE"].str.strip() != ""))
    if kinase_column not in ("IDA", "ENTITYA"):
        raise ValueError("kinase_column must be 'IDA' or 'ENTITYA'")
    signor = signor.loc[keep, ["IDB", "RESIDUE", kinase_column, "EFFECT"]].copy()
    signor["residue"] = [[_SIGNOR_AA[aa] + pos for aa, pos in _SIGNOR_RESIDUE.findall(text)]
                         for text in signor["RESIDUE"]]
    signor = signor.explode("residue").dropna(subset=["residue"])
    signor = signor.rename(columns={"IDB": "protein_Id",
                                    kinase_column: "signor_kinase",
                                    "EFFECT": "signor_effect",})
    signor = signor[["protein_Id", "residue", "signor_kinase", "signor_effect"]]
    return signor.drop_duplicates().reset_index(drop=True)


def site_residues(df: pd.DataFrame,
                  site_col: str = "site",
                  protein_col: str = "protein_Id",) -> pd.DataFrame:
    """
    Parse every localized phospho-residue of every row from the composite `site` key.

    TMT and diaPASEF share the key format
    '{protein}_{start}_{end}_{n_mods}_{n_localized}[_{residues}]~{sequence}', e.g.
    'P27361_198_207_2_2_T202Y204~IADPEHDHTGFLtEyVATR'. The trailing residue field lists the
    localized S/T/Y positions and is absent when nothing was localized, so a non-localized row
    yields no residue. When `site` is NaN the `peptide_index` column (the same key without
    '~sequence') is used if present.

    Args:
        df: dataset carrying site_col and protein_col.
        site_col: column holding the composite site key.
        protein_col: column holding the UniProt accession.

    Returns:
        Long DataFrame with columns row (positional row number in df), protein_Id and residue
        (e.g. 'T202'), one row per localized residue; rows of df without a localized residue
        are absent.

    """
    key = df[site_col].astype("string").str.split("~").str[0]
    if "peptide_index" in df.columns:
        key = key.fillna(df["peptide_index"].astype("string"))
    residue_field = key.str.extract(_SITE_RESIDUES, expand=False)
    long = pd.DataFrame({"row": np.arange(len(df)),
                         "protein_Id": df[protein_col].astype(str).to_numpy(),
                         "residue": residue_field.str.findall(_ONE_RESIDUE).to_numpy(),})
    long = long.explode("residue").dropna(subset=["residue"])
    return long.reset_index(drop=True)


def merge_signor_kinases(df: pd.DataFrame,
                         signor,
                         site_col: str = "site",
                         protein_col: str = "protein_Id",
                         mechanisms: tuple = ("phosphorylation",),
                         kinase_column: str = "IDA",
                         verbose: bool = True,) -> pd.DataFrame:
    """
    Annotate each phosphosite with the kinases SIGNOR reports for it.

    Each localized residue of a row (protein accession + residue + position, parsed from the
    `site` key by site_residues) is looked up in SIGNOR as ENTITYB / RESIDUE. A left join: no row
    is added or removed, SIGNOR sites absent from the dataset are ignored, and a row with no
    match (or with no localized residue) gets NaN in all three columns.

    Columns added (any previous copies are replaced):
        signor_kinase — IDA by default (UniProt id of the kinase phosphorylating the site; a SIGNOR
                        id for a kinase family / complex), or ENTITYA with kinase_column='ENTITYA';
        signor_effect — EFFECT of that phosphorylation on the substrate;
        signor_site   — the residue that entry refers to.
    A site can have several kinases, and a multi-site peptide several residues, so each column
    holds ';'-separated lists that are ALIGNED entry by entry: the i-th kinase, i-th effect and
    i-th residue belong together. Example for 'P27361_..._T202Y204~...':
        signor_kinase 'Q02750;P36507;Q02750' / signor_site 'T202;T202;Y204'.
    The same kinase can appear twice for one residue when SIGNOR records two different effects.

    Args:
        df: TMT or diaPASEF dataset carrying site_col and protein_col.
        signor: path to the SIGNOR export, the raw table, or the output of
            load_signor_phosphorylations.
        site_col: column holding the composite site key.
        protein_col: column holding the UniProt accession.
        mechanisms: passed to load_signor_phosphorylations when signor is not already reduced.
        kinase_column: passed to load_signor_phosphorylations ('IDA' or 'ENTITYA') when signor is
            not already reduced.
        verbose: print how many rows and residues were matched.

    Returns:
        Copy of df with signor_kinase, signor_effect and signor_site appended. The original
        DataFrame is not modified.

    """
    if isinstance(signor, pd.DataFrame) and {"residue", "signor_kinase"}.issubset(signor.columns):
        signor_sites = signor
    else:
        signor_sites = load_signor_phosphorylations(signor,
                                                    mechanisms=mechanisms,
                                                    kinase_column=kinase_column,)

    result = df.drop(columns=[c for c in SIGNOR_COLUMNS if c in df.columns])
    residues = site_residues(result,
                             site_col=site_col,
                             protein_col=protein_col,)
    # Residue order inside a row follows the peptide (T202 before Y204), then the kinase name.
    residues["_res_order"] = np.arange(len(residues))
    hits = residues.merge(signor_sites, on=["protein_Id", "residue"], how="inner")
    hits = hits.sort_values(["_res_order", "signor_kinase", "signor_effect"], kind="stable")

    joined = hits.groupby("row").agg(signor_kinase=("signor_kinase", ";".join),
                                     signor_effect=("signor_effect", ";".join),
                                     signor_site=("residue", ";".join),)
    for column in SIGNOR_COLUMNS:
        values = np.full(len(result), np.nan, dtype=object)
        values[joined.index.to_numpy()] = joined[column].to_numpy()
        result[column] = values

    if verbose:
        n_rows = int(result["signor_kinase"].notna().sum())
        n_res = hits[["protein_Id", "residue"]].drop_duplicates().shape[0]
        n_res_total = residues[["protein_Id", "residue"]].drop_duplicates().shape[0]
        print(f"  SIGNOR: {n_rows} / {len(result)} rows annotated "
              f"({n_res} of {n_res_total} distinct localized residues have a SIGNOR kinase; "
              f"{len(signor_sites)} SIGNOR site-kinase entries available)")
    return result


# ---------------------------------------------------------------------------
# Proteome (protein-level diaPASEF) — column clean-up before the transformations
# ---------------------------------------------------------------------------
# Used by notebooks/01_preprocessing/Proteomics.ipynb. The renamed proteome table
# has (1) samples that were injected twice under one name and (2) column names
# without the treatment field; both must be fixed before dia_parse_groups() and
# the dia_compute_* functions can read it.
# ---------------------------------------------------------------------------

def collapse_reinjections(df: pd.DataFrame,
                          key: str = "protein_name",
                          verbose: bool = True) -> pd.DataFrame:
    """
    Collapse columns that share one sample name into a single column.

    Two cases are recognised as injections of the same sample:
      - columns with exactly the same name (e.g. two raw files renamed to the same label in
        memory), and
      - names that differ only by the '.1', '.2', ... suffix pandas appends to duplicated
        headers when a table is read from disk.
    Exact copies are dropped, and the distinct injections are averaged (missing values
    ignored, so a protein seen in only one injection keeps that value). Columns are handled by
    position, so duplicated names do not make pandas return every copy twice.

    Edited 2026-11-19: added the exact-duplicate-name case (renaming now happens in memory, before
    the table is written).

    Args:
        df: DataFrame with one identifier column and one column per injection.
        key: name of the identifier column, left untouched.
        verbose: if True, print one line per collapsed sample.

    Returns:
        DataFrame with one column per sample, in the original column order.

    """
    positions = {}
    for position, col in enumerate(df.columns):
        if col == key:
            continue
        positions.setdefault(re.sub(r"\.\d+$", "", col), []).append(position)
    collapsed = {key: df[key]}
    for base, cols in positions.items():
        if len(cols) == 1:
            collapsed[base] = df.iloc[:, cols[0]]
            continue
        injections = df.iloc[:, cols]
        injections.columns = range(len(cols))
        distinct = injections.T.drop_duplicates().T
        collapsed[base] = distinct.mean(axis=1,
                                        skipna=True,)
        if verbose:
            print(f"{base}: {len(cols)} columns, {distinct.shape[1]} distinct injections "
                  f"-> 1 column (mean)")
    return pd.DataFrame(collapsed,
                        index=df.index,)


def rename_to_convention(df: pd.DataFrame,
                         treatment: str = "EGF",
                         key: str = "protein_name") -> pd.DataFrame:
    """
    Rename the sample columns to {CellLine}_{DataType}_{Treatment}_{TimePoint}_{Replicate}.

    Inserts the treatment field and strips the 'min' suffix of the timepoint, e.g.
    'WT_raw:abs_15min_r1' -> 'WT_raw:abs_EGF_15_r1', 'WT_raw:abs_starve_r1' ->
    'WT_raw:abs_EGF_starve_r1'.

    Args:
        df: DataFrame whose sample columns are named
            {CellLine}_{DataType}_{TimePoint}_{Replicate}.
        treatment: treatment label to insert, default 'EGF'.
        key: name of the identifier column, left untouched.

    Returns:
        Copy of df with the sample columns renamed.

    """
    rename = {}
    for col in df.columns:
        if col == key:
            continue
        cell_line, data_type, timepoint, replicate = col.split("_")
        timepoint = timepoint.removesuffix("min")
        rename[col] = f"{cell_line}_{data_type}_{treatment}_{timepoint}_{replicate}"
    return df.rename(columns=rename,)


def run_diapasef_full_chain(df: pd.DataFrame,
                            cell_lines: list,
                            condition: str = "EGF",
                            verbose: bool = False,) -> pd.DataFrame:
    """
    The complete diaPASEF transformation chain used for the corrected tables (2026-11-25).

    run_diapasef_transformations -> dia_log2_step_size -> dia_compute_wt_fold_change (vs WT starve)
    -> dia_compute_full_fold_change -> add_peak_timepoints -> add_peak_rise (nan_on_gap=True,
    gap_scope="series"), with the same settings as `LFQ_diaPASEF.ipynb`.

    Args:
        df: DataFrame with linear `raw:abs` replicate columns of every cell line.
        cell_lines: Exact cell-line fields, e.g. the 8 diaPASEF lines.
        condition: Treatment token without underscores (default "EGF").
        verbose: Passed to every step.

    Returns:
        The transformed DataFrame (input columns plus all derived columns).
    """
    out = run_diapasef_transformations(df,
                                       cell_lines=list(cell_lines),
                                       conditions=[f"_{condition}_"],
                                       data_type="raw:abs",
                                       min_reps=1,
                                       reference="starve",
                                       verbose=verbose,)
    out = dia_log2_step_size(out,
                             cell_lines=list(cell_lines),
                             conditions=[condition],
                             baseline="starve",
                             exclude_full=True,
                             verbose=verbose,)
    out = dia_compute_wt_fold_change(out,
                                     cell_lines=list(cell_lines),
                                     conditions=[condition],
                                     reference_cell_line="WT",
                                     reference="starve",
                                     verbose=verbose,)
    out = dia_compute_full_fold_change(out,
                                       cell_lines=list(cell_lines),
                                       conditions=[condition],
                                       reference="full",
                                       verbose=verbose,)
    out = add_peak_timepoints(out,
                              cell_lines=list(cell_lines),
                              conditions=[condition],
                              verbose=verbose,)
    out = add_peak_rise(out,
                        cell_lines=list(cell_lines),
                        conditions=[condition],
                        exclude_timepoints=("full", "starve",),
                        nan_on_gap=True,
                        gap_scope="series",
                        verbose=verbose,)
    return out

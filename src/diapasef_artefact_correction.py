"""
Per-run artefact detection and correction for the hme1_diaPASEF dataset.

Written for `notebooks/01_preprocessing/diaPASEF_artefact_correction.ipynb`. The notebook keeps the
narrative, the diagnosis and the validation; every function it calls lives here.

The problem
───────────
Some diaPASEF runs under-recover the most negatively charged phosphopeptides. The loss is a smooth,
monotone function of a *computable peptide property* (predicted net charge), it is present in the
uncorrected FragPipe table, detection is unaffected (the peptides are seen, just lower), and it is
flat in other cell lines at the same timepoint. That points at the one workflow step that separates
molecules by negative charge — the IMAC/TiO2 phosphopeptide enrichment — and not at biology, which
has no reason to scale with charge.

The correction
──────────────
Exactly parallel to `correct_channel_offsets` in `src/transformations.py`, which removes the
plex-to-plex *scatter* of each TMT channel's offset while keeping the systematic shift. Here, for
each run we estimate how log2 intensity depends on net charge, and subtract only the part of that
dependence which is **specific to the run**:

    d_i(run)        = log2 I_i(run) - ref_i          ref_i = site median over that cell line's runs
    f_run(c)        = smooth median of d over net charge c, estimated per run
    f_ref(c)        = median over the cell line's runs of f_run(c)
    corrected_i     = log2 I_i(run) - [f_run(c_i) - f_ref(c_i)]

Keeping `f_ref` matters: phosphopeptide enrichment genuinely favours certain charges in *every* run,
and that common behaviour is a property of the method, not an artefact of one injection. Only the
between-run scatter is removed. The run's overall loading offset is handled as a separate,
independently switchable term, so the two corrections can be reasoned about — and turned off — one
at a time.

Nothing here writes to the original dataset. Every entry point returns a new DataFrame.

Requires: pandas, numpy, matplotlib.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# The experimental layout of hme1_diaPASEF.
CELL_LINES = ("WT", "EGFRT693A", "BRAFS151A1", "SOS1S1178A",
              "SHOC2T71A", "BRAFS151A2", "GAB1Y259A", "RPS6KA3S375A")
ALL_TIMEPOINTS = ("full", "starve", "2", "5", "10", "15", "20", "30", "90")
REPLICATES = (1, 2, 3)

# Kyte-Doolittle hydropathy, used only as one of the properties the artefact scan sweeps.
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Properties the scan tests every run against. net_charge is the one the correction acts on.
SCAN_PROPERTIES = ("net_charge", "peptide_length", "acidity", "basicity",
                   "n_phospho", "hydrophobicity")


# ── 1. Peptide properties ────────────────────────────────────────────────────────────────


def peptide_properties(df: pd.DataFrame,
                       sequence_column: str = "peptide_seq",
                       multiplicity_column: str = "Multiplicity",) -> pd.DataFrame:
    """
    Compute the physicochemical properties the artefact scan and the correction are built on.

    The sequence is upper-cased and stripped of every non-letter, so UniMod annotations and the
    ';'-separated alternatives FragPipe sometimes reports do not corrupt the residue counts. Where
    several sequences are listed the first is used.

    `net_charge` is the quantity the enrichment step separates on:

        net_charge = #D + #E + 2 * n_phospho - #K - #R

    A phosphate carries roughly two negative charges at the pH of an IMAC/TiO2 binding buffer,
    while D/E contribute one each and K/R one positive each. It is an approximation — it ignores
    the termini, histidine and pKa shifts — but it only has to *order* peptides correctly, and the
    measured loss is monotone in it.

    Args:
      df: DataFrame carrying the peptide sequence and multiplicity columns.
      sequence_column: Name of the peptide-sequence column.
      multiplicity_column: Name of the column holding the number of phospho groups.

    Returns:
      DataFrame aligned to df.index with the columns net_charge, peptide_length, acidity
      (fraction D+E), basicity (fraction K+R), n_phospho and hydrophobicity (mean
      Kyte-Doolittle).
    """
    sequence = (df[sequence_column].astype(str)
                .str.split(";").str[0]
                .str.upper()
                .str.replace(r"[^A-Z]", "", regex=True))
    length = sequence.str.len().clip(lower=1)
    aspartate = sequence.str.count("D")
    glutamate = sequence.str.count("E")
    lysine = sequence.str.count("K")
    arginine = sequence.str.count("R")
    n_phospho = pd.to_numeric(df[multiplicity_column], errors="coerce").fillna(1.0)

    hydrophobicity = sequence.map(
        lambda s: float(np.mean([KYTE_DOOLITTLE.get(residue, 0.0) for residue in s])) if s else np.nan
    )

    return pd.DataFrame({
        "net_charge": (aspartate + glutamate + 2.0 * n_phospho - lysine - arginine).astype(float),
        "peptide_length": length.astype(float),
        "acidity": ((aspartate + glutamate) / length).astype(float),
        "basicity": ((lysine + arginine) / length).astype(float),
        "n_phospho": n_phospho.astype(float),
        "hydrophobicity": hydrophobicity.astype(float),
    }, index=df.index)


# ── 2. Run bookkeeping ───────────────────────────────────────────────────────────────────


def run_columns(cell_lines: Sequence[str] = CELL_LINES,
                timepoints: Sequence[str] = ALL_TIMEPOINTS,
                replicates: Sequence[int] = REPLICATES,
                condition: str = "EGF",) -> list:
    """
    List every per-replicate raw intensity column, with the run it belongs to.

    Args:
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.

    Returns:
      List of (column_name, cell_line, timepoint, replicate) tuples.
    """
    return [(f"{cell_line}_raw:abs_{condition}_{timepoint}_r{replicate}",
             cell_line, timepoint, replicate)
            for cell_line in cell_lines
            for timepoint in timepoints
            for replicate in replicates]


def log2_run_matrix(df: pd.DataFrame,
                    cell_lines: Sequence[str] = CELL_LINES,
                    timepoints: Sequence[str] = ALL_TIMEPOINTS,
                    replicates: Sequence[int] = REPLICATES,
                    condition: str = "EGF",) -> pd.DataFrame:
    """
    Extract the per-run log2 intensity matrix, with non-positive values treated as missing.

    Args:
      df: DataFrame carrying the raw:abs columns.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.

    Returns:
      DataFrame of log2 intensities, one column per run, aligned to df.index. Missing and
      non-positive intensities become NaN. Raises ValueError if a column is absent.
    """
    columns = [name for name, _, _, _ in run_columns(cell_lines, timepoints, replicates, condition)]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing {len(missing)} raw:abs columns, e.g. {missing[:3]}")
    values = df[columns].to_numpy(dtype=float)
    return pd.DataFrame(np.log2(np.where(values > 0, values, np.nan)),
                        index=df.index, columns=columns)


# ── 3. The artefact scan ─────────────────────────────────────────────────────────────────


def well_covered_mask(log2_values: pd.DataFrame,
                      min_run_coverage: float = 0.90,) -> np.ndarray:
    """
    Sites detected in at least this fraction of runs — the set the bias is measured on.

    This is not a detail. Measured across all 71,087 sites the charge bias of WT's three 5-minute
    runs comes out at -0.17 / -0.37 / -0.11 log2, which looks like scatter; measured on the 7,624
    sites detected in >= 90% of runs it is -0.30 / -0.63 / -0.52, which is the artefact. Sparse
    sites dilute the statistic, because a site missing from a run contributes nothing to that
    run's median but still sets the quantile boundaries. The bias is therefore *estimated* on
    well-covered sites and *applied* to all of them.

    Args:
      log2_values: Per-run log2 intensity matrix from `log2_run_matrix`.
      min_run_coverage: Fraction of runs a site must be detected in.

    Returns:
      Boolean array aligned to the rows of log2_values.
    """
    detected = log2_values.notna().sum(axis=1).to_numpy()
    return detected >= min_run_coverage * log2_values.shape[1]




def property_bias(log2_values: pd.DataFrame,
                  property_values: pd.Series,
                  cell_lines: Sequence[str] = CELL_LINES,
                  timepoints: Sequence[str] = ALL_TIMEPOINTS,
                  replicates: Sequence[int] = REPLICATES,
                  condition: str = "EGF",
                  top_quantile: float = 0.90,
                  bottom_quantile: float = 0.50,
                  site_mask: Optional[np.ndarray] = None,) -> pd.DataFrame:
    """
    Measure, per run, how much the extreme-property peptides are under- or over-recovered.

    The statistic is the median log2 intensity of the top decile of the property minus that of the
    bottom half, then centred on the median run **of the same cell line**. Centring per cell line
    is what makes it a statement about one injection rather than about the cell line: a genuine
    biological or preparation difference between lines shifts every one of that line's runs
    together and cancels.

    Args:
      log2_values: Per-run log2 intensity matrix from `log2_run_matrix`.
      property_values: The peptide property, aligned to the same index.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.
      top_quantile: Quantile above which a peptide counts as high-property.
      bottom_quantile: Quantile below which a peptide counts as the reference group.
      site_mask: Optional boolean array restricting the sites the statistic is computed on.
        Normally `well_covered_mask(...)` — see its docstring for why this matters.

    Returns:
      DataFrame with one row per run: cell_line, timepoint, replicate, column, bias (centred) and
      raw_bias (uncentred), plus n_detected for the run.
    """
    values = property_values.to_numpy(dtype=float)
    finite = np.isfinite(values)
    if site_mask is not None:
        finite = finite & np.asarray(site_mask, dtype=bool)
    high = finite & (values >= np.nanquantile(values, top_quantile))
    low = finite & (values <= np.nanquantile(values, bottom_quantile))

    rows = []
    for column, cell_line, timepoint, replicate in run_columns(cell_lines, timepoints,
                                                               replicates, condition):
        run = log2_values[column].to_numpy(dtype=float)
        rows.append({"cell_line": cell_line,
                     "timepoint": timepoint,
                     "replicate": replicate,
                     "column": column,
                     "raw_bias": np.nanmedian(run[high]) - np.nanmedian(run[low]),
                     "n_detected": int(np.isfinite(run).sum()),
                     "run_median": np.nanmedian(run),})
    table = pd.DataFrame(rows)
    centre = table.groupby("cell_line")["raw_bias"].transform("median")
    table["bias"] = table["raw_bias"] - centre
    table["loading_offset"] = table["run_median"] - table.groupby("cell_line")["run_median"].transform("median")
    return table


def scan_artefacts(df: pd.DataFrame,
                   properties: Optional[pd.DataFrame] = None,
                   scan_properties: Sequence[str] = SCAN_PROPERTIES,
                   cell_lines: Sequence[str] = CELL_LINES,
                   timepoints: Sequence[str] = ALL_TIMEPOINTS,
                   replicates: Sequence[int] = REPLICATES,
                   condition: str = "EGF",
                   min_run_coverage: float = 0.90,
                   threshold: Optional[float] = None,
                   n_mad: float = 4.0,) -> tuple:
    """
    Sweep every run against every peptide property and flag the ones that stand out.

    This is the general form of the hand diagnosis that found the charge artefact: rather than
    testing one hypothesis, it asks of each property "does any single run recover high-property
    peptides differently from its cell line's other runs?". A property that flags nothing is
    evidence of absence for that class of artefact.

    Args:
      df: DataFrame carrying the raw:abs columns and the peptide metadata.
      properties: Precomputed property table from `peptide_properties`. Computed when None.
      scan_properties: Which property columns to sweep.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.
      min_run_coverage: Fraction of runs a site must be detected in to enter the statistic.
      threshold: Absolute |bias| in log2 above which a run is flagged. When None the threshold is
        derived per property from the data instead.
      n_mad: Used when `threshold` is None. A run is flagged when its bias is more than this many
        median absolute deviations from that property's median bias. A fixed cutoff cannot serve
        every property, because their bias distributions have genuinely different spreads
        (net_charge is about twice as wide as hydrophobicity), so the cutoff is scaled to each.

    Returns:
      Tuple of (long, flagged). `long` has one row per run and property with its centred bias and
      the per-property `threshold` and `z_mad` used; `flagged` is the flagged subset, sorted by
      severity.
    """
    if properties is None:
        properties = peptide_properties(df)
    log2_values = log2_run_matrix(df, cell_lines, timepoints, replicates, condition)
    mask = well_covered_mask(log2_values, min_run_coverage)

    frames = []
    for name in scan_properties:
        table = property_bias(log2_values, properties[name], cell_lines, timepoints,
                              replicates, condition, site_mask=mask,)
        table.insert(0, "property", name)
        deviation = (table["bias"] - table["bias"].median()).abs()
        scale = float(deviation.median()) * 1.4826
        table["z_mad"] = deviation / scale if scale > 0 else np.nan
        table["threshold"] = threshold if threshold is not None else n_mad * scale
        frames.append(table)
    long = pd.concat(frames, ignore_index=True)
    long["n_sites_used"] = int(mask.sum())
    flagged = (long.loc[long["bias"].abs() > long["threshold"]]
                   .reindex(long["bias"].abs().sort_values(ascending=False).index)
                   .dropna(subset=["bias"]))
    return long, flagged


def timepoint_concordance(long: pd.DataFrame,
                          min_abs_z: float = 3.0,
                          require_same_sign: bool = True,) -> pd.DataFrame:
    """
    Find (cell line, timepoint) groups whose replicates are ALL biased the same way.

    The run-level scan of `scan_artefacts` asks whether one injection is an outlier. That is not
    the question that matters most here. A single bad run is diluted by averaging over replicates;
    what produces a systematic, reproducible-looking difference is **every replicate of one
    timepoint being biased in the same direction**, which is precisely the WT 5-minute case. On
    net charge the three WT 5-minute runs sit at -0.30, -0.63 and -0.52 log2 — individually within
    the run-to-run spread, jointly not.

    The statistic is the mean bias over the group's replicates, scaled by the standard error a
    group of that size would have under the property's own run-to-run scatter (robust MAD
    estimate). Requiring a common sign as well removes groups where one extreme replicate carries
    the mean.

    Args:
      long: Long bias table from `scan_artefacts`.
      min_abs_z: |z| above which a group is reported.
      require_same_sign: Whether every replicate in the group must share the sign of the mean.

    Returns:
      DataFrame with one row per flagged (property, cell_line, timepoint): mean_bias, n_runs,
      z, same_sign and the per-replicate values, sorted by |z| descending.
    """
    rows = []
    for (name, cell_line, timepoint), group in long.groupby(["property", "cell_line", "timepoint"]):
        values = group["bias"].dropna().to_numpy(dtype=float)
        if values.size < 2:
            continue
        scale = float(long.loc[long["property"] == name, "threshold"].iloc[0]) / 4.0
        if not scale > 0:
            continue
        mean_bias = float(values.mean())
        same_sign = bool(np.all(np.sign(values) == np.sign(mean_bias)))
        rows.append({"property": name,
                     "cell_line": cell_line,
                     "timepoint": timepoint,
                     "n_runs": int(values.size),
                     "mean_bias": mean_bias,
                     "z": mean_bias / (scale / np.sqrt(values.size)),
                     "same_sign": same_sign,
                     "replicate_values": np.round(values, 2).tolist(),})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    keep = table["z"].abs() > min_abs_z
    if require_same_sign:
        keep = keep & table["same_sign"]
    return table.loc[keep].sort_values("z", key=np.abs, ascending=False).reset_index(drop=True)


def failed_runs(df: pd.DataFrame,
                cell_lines: Sequence[str] = CELL_LINES,
                timepoints: Sequence[str] = ALL_TIMEPOINTS,
                replicates: Sequence[int] = REPLICATES,
                condition: str = "EGF",
                min_detection_fraction: float = 0.30,) -> pd.DataFrame:
    """
    Find runs that failed outright, as opposed to runs that are merely biased.

    A biased run measures the right peptides at the wrong intensities and can be corrected. A
    failed run did not measure them at all, and no rescaling recovers information that was never
    acquired — the only honest treatment is to drop it and let the remaining replicates carry the
    timepoint. The two cases are distinguished by detection count, not by intensity.

    Args:
      df: DataFrame carrying the raw:abs columns.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.
      min_detection_fraction: A run detecting fewer than this fraction of the median run's sites
        is called failed.

    Returns:
      DataFrame with one row per failed run: column, cell_line, timepoint, replicate,
      n_detected, fraction_of_median and median_log2.
    """
    log2_values = log2_run_matrix(df, cell_lines, timepoints, replicates, condition)
    detected = log2_values.notna().sum()
    median_detected = float(detected.median())

    rows = []
    for column, cell_line, timepoint, replicate in run_columns(cell_lines, timepoints,
                                                               replicates, condition):
        fraction = detected[column] / median_detected if median_detected else np.nan
        if fraction < min_detection_fraction:
            rows.append({"column": column, "cell_line": cell_line, "timepoint": timepoint,
                         "replicate": replicate, "n_detected": int(detected[column]),
                         "fraction_of_median": float(fraction),
                         "median_log2": float(log2_values[column].median()),})
    return pd.DataFrame(rows).sort_values("fraction_of_median") if rows else pd.DataFrame(
        columns=["column", "cell_line", "timepoint", "replicate", "n_detected",
                 "fraction_of_median", "median_log2"])


def drop_runs(df: pd.DataFrame,
              columns: Sequence[str],) -> pd.DataFrame:
    """
    Blank the given runs, so every downstream step treats them as not acquired.

    The values are set to NaN rather than 0, because 0 means "measured as absent" to some of the
    pipeline and NaN means "not measured" to all of it. Replicate means, standard deviations and
    the replicate-coverage rules then skip the run automatically instead of averaging a failure in.

    Args:
      df: DataFrame carrying the raw:abs columns. Never modified.
      columns: Run columns to blank.

    Returns:
      A copy of df with those columns set to NaN.
    """
    cleaned = df.copy()
    for column in columns:
        if column in cleaned.columns:
            cleaned[column] = np.nan
    return cleaned


# ── 4. The correction ────────────────────────────────────────────────────────────────────


def _joint_bin_index(property_matrix: np.ndarray,
                     edge_list: list,) -> tuple:
    """
    Map each site to one cell of the joint grid over several peptide properties.

    Args:
      property_matrix: (n_sites, n_properties) array of property values.
      edge_list: One array of bin edges per property.

    Returns:
      Tuple of (flat cell index per site, total number of cells). Sites with a non-finite
      property fall in the nearest edge bin rather than being dropped, so every site is
      correctable.
    """
    index = np.zeros(property_matrix.shape[0], dtype=np.int64)
    total = 1
    for position, edges in enumerate(edge_list):
        values = property_matrix[:, position]
        values = np.where(np.isfinite(values), values, np.nanmedian(values))
        bins = np.digitize(values, edges[1:-1], right=True)
        index = index * (len(edges) - 1) + bins
        total *= len(edges) - 1
    return index, total


def _binned_surface(bin_index: np.ndarray,
                    n_cells: int,
                    deviations: np.ndarray,
                    min_per_bin: int,) -> np.ndarray:
    """
    Robust median deviation per grid cell, used as one run's bias surface.

    Cells with too few observations are left NaN and then filled with the overall median of the
    run's populated cells, so a sparsely populated corner can never invent a large correction.

    Args:
      bin_index: Flat grid-cell index per site, from `_joint_bin_index`.
      n_cells: Total number of grid cells.
      deviations: log2 deviation of the run from each site's reference level.
      min_per_bin: Minimum finite observations for a cell to be estimated.

    Returns:
      Array of length n_cells holding the median deviation in each cell.
    """
    surface = np.full(n_cells, np.nan)
    finite = np.isfinite(deviations)
    if not finite.any():
        return np.zeros(n_cells)
    order = np.argsort(bin_index[finite], kind="mergesort")
    cells = bin_index[finite][order]
    values = deviations[finite][order]
    boundaries = np.flatnonzero(np.diff(cells)) + 1
    for chunk, cell in zip(np.split(values, boundaries), cells[np.r_[0, boundaries]]):
        if chunk.size >= min_per_bin:
            surface[cell] = np.median(chunk)
    fallback = np.nanmedian(surface) if np.isfinite(surface).any() else 0.0
    return np.where(np.isfinite(surface), surface, fallback)


def fit_charge_curves(df: pd.DataFrame,
                      properties: Optional[pd.DataFrame] = None,
                      property_names: Sequence[str] = ("net_charge",),
                      cell_lines: Sequence[str] = CELL_LINES,
                      timepoints: Sequence[str] = ALL_TIMEPOINTS,
                      replicates: Sequence[int] = REPLICATES,
                      condition: str = "EGF",
                      n_bins: int = 12,
                      min_per_bin: int = 50,
                      min_run_coverage: float = 0.90,
                      loading_scope: str = "replicate_group",) -> dict:
    """
    Estimate each run's intensity-versus-property curve, and its cell line's reference curve.

    For every run, sites are compared against their own reference level — the median over that cell
    line's runs — so a site's abundance drops out and only the run's behaviour remains. The
    deviations are then summarised as a median per property bin. Bins are quantile-spaced, so each
    carries a comparable number of peptides rather than a comparable width.

    Args:
      df: DataFrame carrying the raw:abs columns.
      properties: Precomputed property table. Computed when None.
      property_names: Which properties to build the correction surface over. One name gives a
        curve; several give a joint grid. Pass weakly correlated properties only — correcting
        sequentially on correlated ones re-introduces bias (measured: net_charge then
        peptide_length, rho = 0.45, took the concordant-group count from 7 back up to 9).
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.
      n_bins: Number of quantile bins over the property.
      min_per_bin: Minimum finite observations for a bin to be estimated directly.
      min_run_coverage: Fraction of runs a site must be detected in to contribute to the curve
        estimate. The curve is estimated on those sites and applied to every site.
      loading_scope: What the per-run loading offset is measured against.

        * `"replicate_group"` (default) — the median of the **3 replicates of the same cell line
          and timepoint**. Those three share identical expected biology, so what is left is
          purely technical: in this experiment they are three different batches, so it is the
          between-batch, sample-to-sample variation. This is the same principle as
          `correct_channel_offsets` in the TMT pipeline — remove the scatter, keep the
          systematic shift.
        * `"cell_line"` — the median of all 27 runs of the cell line. **Do not use this to
          correct.** Its deviation also contains that timepoint's biology, so the offset absorbs
          any genuine global response. Measured on hme1_diaPASEF: 33% of its variance is
          timepoint-level, dominated by 90 min at -0.35 log2 *consistently across all eight cell
          lines* (sd 0.14) — which is what a late global dephosphorylation looks like, not what a
          loading difference looks like. Kept only so the two can be compared.

    Returns:
      Dict with 'edges' (the bin edges), 'curves' (DataFrame, one row per run, one column per
      bin), 'reference' (DataFrame, one row per cell line), 'loading' (Series of per-run median
      deviation) and 'property' (the property values used).
    """
    if properties is None:
        properties = peptide_properties(df)
    property_names = tuple(property_names)
    matrix = properties[list(property_names)].to_numpy(dtype=float)
    log2_values = log2_run_matrix(df, cell_lines, timepoints, replicates, condition)

    if loading_scope not in ("replicate_group", "cell_line"):
        raise ValueError(f"loading_scope must be 'replicate_group' or 'cell_line', "
                         f"got {loading_scope!r}")
    estimation_mask = well_covered_mask(log2_values, min_run_coverage)
    edge_list = []
    for position in range(matrix.shape[1]):
        column = matrix[:, position]
        edges = np.unique(np.nanquantile(column[np.isfinite(column)],
                                         np.linspace(0, 1, n_bins + 1)))
        edges = np.asarray(edges, dtype=float)
        edges[0], edges[-1] = -np.inf, np.inf
        edge_list.append(edges)
    bin_index, n_cells = _joint_bin_index(matrix, edge_list)

    curve_rows, loading_rows = {}, {}
    for cell_line in cell_lines:
        columns = [name for name, line, _, _ in run_columns(cell_lines, timepoints, replicates,
                                                            condition) if line == cell_line]
        block = log2_values[columns].to_numpy(dtype=float)
        observed_any = np.isfinite(block).any(axis=1)
        reference = np.full(block.shape[0], np.nan)
        reference[observed_any] = np.nanmedian(block[observed_any], axis=1)
        # The loading offset is measured against whichever reference `loading_scope` selects.
        # The charge curve keeps using the cell-line reference, because it needs the full span of
        # runs to estimate a shape and its shape is insensitive to the constant that is removed
        # from it anyway.
        if loading_scope == "replicate_group":
            group_reference = {}
            for timepoint in timepoints:
                trio = [f"{cell_line}_raw:abs_{condition}_{timepoint}_r{replicate}"
                        for replicate in replicates]
                trio = [name for name in trio if name in log2_values.columns]
                trio_block = log2_values[trio].to_numpy(dtype=float)
                observed_trio = np.isfinite(trio_block).any(axis=1)
                trio_median = np.full(trio_block.shape[0], np.nan)
                trio_median[observed_trio] = np.nanmedian(trio_block[observed_trio], axis=1)
                for name in trio:
                    group_reference[name] = trio_median

        for position, column in enumerate(columns):
            deviation = block[:, position] - reference
            if loading_scope == "replicate_group":
                loading_deviation = log2_values[column].to_numpy(dtype=float) - group_reference[column]
            else:
                loading_deviation = deviation
            loading_rows[column] = float(np.nanmedian(loading_deviation[estimation_mask]))
            estimation_deviation = np.where(estimation_mask,
                                            deviation - float(np.nanmedian(deviation[estimation_mask])),
                                            np.nan)
            curve_rows[column] = _binned_surface(bin_index, n_cells, estimation_deviation,
                                                 min_per_bin,)

    curves = pd.DataFrame(curve_rows).T
    curves.columns = [f"bin{position}" for position in range(curves.shape[1])]
    run_index = pd.DataFrame(
        [(name, line, timepoint, replicate)
         for name, line, timepoint, replicate in run_columns(cell_lines, timepoints,
                                                             replicates, condition)],
        columns=["column", "cell_line", "timepoint", "replicate"],
    ).set_index("column")
    curves = curves.join(run_index)

    reference_curves = curves.groupby("cell_line")[[c for c in curves.columns
                                                    if c.startswith("bin")]].median()
    return {"edges": edge_list[0],
            "edge_list": edge_list,
            "bin_index": bin_index,
            "property_names": property_names,
            "curves": curves,
            "reference": reference_curves,
            "loading": pd.Series(loading_rows),
            "property": pd.Series(matrix[:, 0], index=df.index),
            "n_estimation_sites": int(estimation_mask.sum()),}


def correct_charge_bias(df: pd.DataFrame,
                        fit: Optional[dict] = None,
                        properties: Optional[pd.DataFrame] = None,
                        property_names: Sequence[str] = ("net_charge",),
                        cell_lines: Sequence[str] = CELL_LINES,
                        timepoints: Sequence[str] = ALL_TIMEPOINTS,
                        replicates: Sequence[int] = REPLICATES,
                        condition: str = "EGF",
                        correct_property: bool = True,
                        correct_loading: bool = False,
                        n_bins: int = 12,
                        min_per_bin: int = 50,
                        min_run_coverage: float = 0.90,
                        loading_scope: str = "replicate_group",
                        reference_scope: str = "cell_line",) -> tuple:
    """
    Remove each run's property-specific recovery bias from the raw intensities.

    The correction subtracted from a run is `f_run(c) - f_ref(c)`, i.e. only the part of that run's
    charge dependence that differs from its cell line's typical behaviour. The shared part is kept,
    because phosphopeptide enrichment genuinely favours some charges in every run and that is a
    property of the method, not a defect of one injection. A run that behaves like its siblings is
    therefore left essentially untouched — which is the no-op check the notebook validates on.

    `correct_loading` is a separate switch for the per-run median offset. It is off by default
    because it is a different artefact with different consequences: it is what a normalisation step
    would do, it interacts with the log2:FC baseline, and it should be decided on its own evidence.

    Args:
      df: DataFrame carrying the raw:abs columns. Never modified.
      fit: Precomputed output of `fit_charge_curves`. Computed when None.
      properties: Precomputed property table. Computed when None.
      property_names: Which properties to correct on, jointly. See `fit_charge_curves`.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.
      correct_property: Whether to apply the property-curve correction.
      correct_loading: Whether to also remove the per-run median offset.
      n_bins: Number of quantile bins, when `fit` has to be computed.
      min_per_bin: Minimum observations per bin, when `fit` has to be computed.
      min_run_coverage: Coverage threshold for curve estimation, when `fit` has to be computed.
      loading_scope: See `fit_charge_curves`. Default `"replicate_group"` measures the offset
        within the three replicates of the same cell line and timepoint, which is technical by
        construction; `"cell_line"` also absorbs that timepoint's biology.
      reference_scope: Which curve counts as "normal" and is kept (added 2026-11-25).

        * `"cell_line"` (original default) — the median curve over all runs of the run's cell
          line. Everything timepoint-specific is removed, including a charge pattern that every
          cell line shares at that timepoint (measured on hme1_diaPASEF: acidic peptides about
          -0.4 log2 in `full` and +0.24 at 90 min in all 8 lines — most likely biology).
        * `"timepoint"` — the median curve over all runs **at the same timepoint, across cell
          lines** (`fit_timepoint_reference`). Only what one run deviates from the other lines at
          that timepoint is removed (e.g. the WT 5-min enrichment loss); patterns shared by every
          line at a timepoint are kept. Cannot distinguish a genuine line-specific change in
          acidic sites from an artefact.

    Returns:
      Tuple of (corrected DataFrame, report). The DataFrame is a copy of df with the raw:abs
      columns replaced by their corrected linear-scale values; every other column is untouched and
      zeros/missing values stay missing. The report has one row per run with the median and maximum
      absolute correction applied, in log2 units.
    """
    if properties is None:
        properties = peptide_properties(df)
    if fit is None:
        fit = fit_charge_curves(df, properties, property_names, cell_lines, timepoints,
                                replicates, condition, n_bins, min_per_bin, min_run_coverage,
                                loading_scope,)

    bin_index = fit["bin_index"]
    bin_columns = [c for c in fit["curves"].columns if c.startswith("bin")]
    if reference_scope not in ("cell_line", "timepoint",):
        raise ValueError(f"reference_scope must be 'cell_line' or 'timepoint', got {reference_scope!r}")

    corrected = df.copy()
    rows = []
    for column, cell_line, timepoint, replicate in run_columns(cell_lines, timepoints,
                                                               replicates, condition):
        adjustment = np.zeros(len(df), dtype=float)
        if correct_property:
            run_curve = fit["curves"].loc[column, bin_columns].to_numpy(dtype=float)
            reference_curve = reference_curve_for(fit,
                                                  column,
                                                  reference_scope=reference_scope,)
            adjustment = adjustment + (run_curve - reference_curve)[bin_index]
        if correct_loading:
            adjustment = adjustment + float(fit["loading"].get(column, 0.0))

        raw = df[column].to_numpy(dtype=float)
        observed = np.isfinite(raw) & (raw > 0)
        new = raw.copy()
        new[observed] = raw[observed] * np.power(2.0, -adjustment[observed])
        corrected[column] = new

        applied = adjustment[observed]
        rows.append({"column": column, "cell_line": cell_line, "timepoint": timepoint,
                     "replicate": replicate,
                     "median_abs_correction_log2": float(np.median(np.abs(applied))) if applied.size else np.nan,
                     "max_abs_correction_log2": float(np.max(np.abs(applied))) if applied.size else np.nan,})
    return corrected, pd.DataFrame(rows)


# ── 5. Validation ────────────────────────────────────────────────────────────────────────


def inject_charge_loss(df: pd.DataFrame,
                       target_columns: Sequence[str],
                       properties: Optional[pd.DataFrame] = None,
                       property_name: str = "net_charge",
                       slope: float = -0.08,
                       knee: float = 3.0,) -> tuple:
    """
    Add a synthetic charge-dependent loss to chosen runs, to test whether the fix recovers it.

    The injected loss is hinged, `slope * max(c - knee, 0)`, which is the shape the real artefact
    has: flat for weakly charged peptides, then increasingly negative. Injecting into runs that the
    scan found clean gives a ground truth the correction can be scored against — the check that
    matters, because a correction that removes a bias it invented is indistinguishable from one
    that works until you know the answer.

    Args:
      df: DataFrame carrying the raw:abs columns. Never modified.
      target_columns: The run columns to damage.
      properties: Precomputed property table. Computed when None.
      property_name: Which property the injected loss scales with.
      slope: log2 loss per unit property above the knee.
      knee: Property value below which nothing is lost.

    Returns:
      Tuple of (damaged DataFrame, truth) where `truth` is the log2 offset applied to each site,
      as a Series aligned to df.index (the same for every target column).
    """
    if properties is None:
        properties = peptide_properties(df)
    values = properties[property_name].to_numpy(dtype=float)
    offset = slope * np.clip(values - knee, 0.0, None)
    offset = np.where(np.isfinite(offset), offset, 0.0)

    damaged = df.copy()
    for column in target_columns:
        raw = df[column].to_numpy(dtype=float)
        observed = np.isfinite(raw) & (raw > 0)
        new = raw.copy()
        new[observed] = raw[observed] * np.power(2.0, offset[observed])
        damaged[column] = new
    return damaged, pd.Series(offset, index=df.index)


def recovery_score(original: pd.DataFrame,
                   repaired: pd.DataFrame,
                   target_columns: Sequence[str],) -> pd.DataFrame:
    """
    Score how close a repaired table is to the undamaged original, run by run.

    Args:
      original: The undamaged DataFrame.
      repaired: The damaged-then-corrected DataFrame.
      target_columns: The run columns that were damaged.

    Returns:
      DataFrame with one row per run holding the median and 90th-percentile absolute log2
      residual against the original, over the sites observed in both.
    """
    rows = []
    for column in target_columns:
        before = original[column].to_numpy(dtype=float)
        after = repaired[column].to_numpy(dtype=float)
        usable = np.isfinite(before) & np.isfinite(after) & (before > 0) & (after > 0)
        residual = np.abs(np.log2(after[usable]) - np.log2(before[usable]))
        rows.append({"column": column,
                     "n_sites": int(usable.sum()),
                     "median_abs_residual_log2": float(np.median(residual)) if residual.size else np.nan,
                     "p90_abs_residual_log2": float(np.quantile(residual, 0.90)) if residual.size else np.nan,})
    return pd.DataFrame(rows)


# ── 6. Plots ─────────────────────────────────────────────────────────────────────────────

VIZ_SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
VIZ_INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8880"}
VIZ_GRID = "#e4e3df"
VIZ_DIVERGING = ("#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f0a3a3", "#d03b3b", "#7a1f1f")


def _style_axis(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    """
    Apply the shared chart styling: recessive spines and grid, text in ink tokens.

    Args:
      ax: Matplotlib axes, modified in place.
      title: Axes title.
      xlabel: X axis label.
      ylabel: Y axis label.

    Returns:
      None.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(VIZ_GRID)
    ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    if title:
        ax.set_title(title, color=VIZ_INK["primary"], fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=VIZ_INK["secondary"], fontsize=9)
    ax.set_ylabel(ylabel, color=VIZ_INK["secondary"], fontsize=9)


def plot_bias_heatmap(long: pd.DataFrame,
                      property_name: str = "net_charge",
                      threshold: float = 0.7,
                      title: Optional[str] = None,
                      ax=None,):
    """
    Heatmap of one property's per-run bias: cell lines and replicates down, timepoints across.

    Diverging blue-to-red on a neutral midpoint, because the value has a meaningful zero and a
    sign: blue is under-recovery of high-property peptides, red over-recovery. Runs past the
    threshold are ringed so the flagged set is identifiable without reading every number.

    Args:
      long: Long bias table from `scan_artefacts`.
      property_name: Which property to draw.
      threshold: |bias| above which a run is ringed.
      title: Axes title; a default naming the property is used when None.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the heatmap was drawn on.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    subset = long[long["property"] == property_name]
    matrix = subset.pivot_table(index=["cell_line", "replicate"], columns="timepoint",
                                values="bias", aggfunc="first",)
    order = [t for t in ALL_TIMEPOINTS if t in matrix.columns]
    matrix = matrix[order]
    lines = [line for line in CELL_LINES
             if line in matrix.index.get_level_values("cell_line")]
    matrix = matrix.reindex([(line, replicate) for line in lines for replicate in REPLICATES
                             if (line, replicate) in matrix.index])

    if ax is None:
        _, ax = plt.subplots(figsize=(0.8 * matrix.shape[1] + 4.0, 0.27 * len(matrix) + 2.0))
    span = float(np.nanmax(np.abs(matrix.to_numpy(dtype=float)))) or 1.0
    cmap = LinearSegmentedColormap.from_list("div", VIZ_DIVERGING[::-1])
    image = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=-span, vmax=span, aspect="auto")

    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=0)
    ax.set_yticks(range(len(matrix)), [f"{line}  r{replicate}" for line, replicate in matrix.index],
                  fontsize=7,)
    for i in range(len(matrix)):
        for j in range(matrix.shape[1]):
            value = matrix.to_numpy(dtype=float)[i, j]
            if not np.isfinite(value):
                continue
            if abs(value) > threshold:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=VIZ_INK["primary"], linewidth=1.6,))
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(value) > 0.6 * span else VIZ_INK["primary"],)
    _style_axis(ax, title or f"Per-run bias in {property_name} (log2, centred on the cell line)")
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("log2 bias", color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def plot_charge_curves(fit: dict,
                       highlight_columns: Sequence[str] = (),
                       cell_line: str = "WT",
                       title: Optional[str] = None,
                       ax=None,):
    """
    Draw every run's charge-bias curve for one cell line, with the flagged runs picked out.

    This is the plot the correction is built from: each grey line is one injection's recovery
    profile across net charge, the blue line is the cell line's reference (their median), and the
    orange lines are the runs that deviate. The correction subtracts the vertical gap between an
    orange line and the blue one.

    Args:
      fit: Output of `fit_charge_curves`.
      highlight_columns: Run columns to draw in the highlight colour.
      cell_line: Which cell line's runs to draw.
      title: Axes title; a default is used when None.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the curves were drawn on.
    """
    import matplotlib.pyplot as plt

    curves = fit["curves"]
    bin_columns = [c for c in curves.columns if c.startswith("bin")]
    edges = fit["edges"]
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    centres[0] = edges[1] - (edges[2] - edges[1]) / 2
    centres[-1] = edges[-2] + (edges[-2] - edges[-3]) / 2

    subset = curves[curves["cell_line"] == cell_line]
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.4))
    for column, row in subset.iterrows():
        if column in highlight_columns:
            continue
        ax.plot(centres, row[bin_columns].to_numpy(dtype=float), color=VIZ_INK["muted"],
                linewidth=1.0, alpha=0.45,)
    ax.plot(centres, fit["reference"].loc[cell_line].to_numpy(dtype=float), color=VIZ_SERIES[0],
            linewidth=2.5, label=f"{cell_line} reference (median run)",)
    for position, column in enumerate([c for c in highlight_columns if c in subset.index]):
        ax.plot(centres, subset.loc[column, bin_columns].to_numpy(dtype=float),
                color=VIZ_SERIES[1], linewidth=2.0,
                label=column.split("_EGF_")[-1] if position < 6 else None,)
    ax.axhline(0, color=VIZ_GRID, linewidth=1.0)
    ax.grid(axis="y", color=VIZ_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style_axis(ax, title or f"{cell_line}: recovery versus predicted net charge, per run",
                "predicted net charge", "log2 deviation from the site's own level",)
    ax.legend(frameon=False, fontsize=8, labelcolor=VIZ_INK["secondary"])
    return ax


def plot_before_after(before: pd.DataFrame,
                      after: pd.DataFrame,
                      property_name: str = "net_charge",
                      threshold: float = 0.7,
                      title: str = "Per-run bias, before and after correction",):
    """
    Two bias heatmaps side by side, on a shared colour scale, to show what the fix removed.

    Args:
      before: Long bias table from `scan_artefacts` on the uncorrected data.
      after: Long bias table from `scan_artefacts` on the corrected data.
      property_name: Which property to draw.
      threshold: |bias| above which a run is ringed.
      title: Figure title.

    Returns:
      The matplotlib figure holding the two panels.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(20, 0.27 * 24 + 2.5))
    plot_bias_heatmap(before, property_name, threshold, title="before correction", ax=axes[0])
    plot_bias_heatmap(after, property_name, threshold, title="after correction", ax=axes[1])
    figure.suptitle(title, color=VIZ_INK["primary"], fontsize=12, x=0.02, ha="left")
    return figure


# ── 7. Before / after comparison ─────────────────────────────────────────────────────────
#
# Helpers for `notebooks/01_preprocessing/diaPASEF_correction_impact.ipynb`, which asks what the
# correction actually changed. Everything here takes two already-transformed tables carrying
# `{cell_line}_log2:FC_{condition}_{timepoint}` and `{cell_line}_peak:FC_{condition}` columns,
# aligned row for row.

# Proteins of the MAPK/ERK cascade and its immediate inputs/outputs, used to ask whether the
# pathway that matters for this project is affected differently from the bulk phosphoproteome.
MAPK_ERK_PROTEINS = (
    "EGFR", "GRB2", "SHC1", "GAB1", "PTPN11", "SOS1", "HRAS", "KRAS", "NRAS",
    "RAF1", "BRAF", "ARAF", "KSR1", "KSR2", "SHOC2", "PEBP1",
    "MAP2K1", "MAP2K2", "MAPK1", "MAPK3",
    "RPS6KA1", "RPS6KA2", "RPS6KA3",
    "DUSP1", "DUSP4", "DUSP6", "ELK1", "ERF", "JUN", "FOS", "MYC",
)

# The residues the mutant cell lines carry, plus the canonical activation sites. Written as
# (protein, site-token) where the token is matched against the tail of `peptide_index`.
# Tokens verified present in hme1_diaPASEF. Two caveats found while checking: MAP2K1 contributes
# only S25/S304 (its activation loop is not detected), and the mutated residues GAB1 Y259 and
# RPS6KA3 S375-alone are absent — RPS6KA3 S375 appears only in the doubly/triply phosphorylated
# forms, so S369S375 stands in for it. A site listed here may still be incomplete in a given cell
# line; the notebook reports that rather than dropping it.
MAPK_ERK_KEY_SITES = (
    ("MAPK1", "T185Y187"), ("MAPK1", "Y187"), ("MAPK3", "T202Y204"), ("MAPK3", "Y204"),
    ("MAP2K2", "S222S226"), ("MAP2K2", "S222"),
    ("RAF1", "S259"), ("RAF1", "S621"), ("BRAF", "S365"), ("BRAF", "S729"),
    ("RPS6KA1", "S380"), ("RPS6KA3", "S369S375"), ("RPS6KA3", "T365"),
    ("EGFR", "T693"), ("SOS1", "S1178"), ("SHOC2", "T71"), ("GAB1", "Y627"),
    ("BRAF", "S151"),
)


def site_label(peptide_index: pd.Series) -> pd.Series:
    """
    Human-readable site token from a peptide_index, for plot and table labels.

    Args:
      peptide_index: Series of peptide_index strings.

    Returns:
      Series of position tokens, e.g. 'S166' or 'T185Y187', and 'unloc' where the peptide index
      carries no localized position field.
    """
    token = peptide_index.astype(str).str.extract(r"_((?:[STY]\d+)+)$")[0]
    return token.fillna("unloc")


def profile_delta(before: pd.DataFrame,
                  after: pd.DataFrame,
                  cell_lines: Sequence[str] = CELL_LINES,
                  timepoints: Sequence[str] = ALL_TIMEPOINTS,
                  condition: str = "EGF",) -> pd.DataFrame:
    """
    Per-site change in log2 fold change, for every cell line and timepoint.

    Args:
      before: Transformed table before correction.
      after: Transformed table after correction, row-aligned to `before`.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      condition: Treatment token in the column names.

    Returns:
      DataFrame with a MultiIndex column (cell_line, timepoint) holding `after - before`.
    """
    delta = {}
    for cell_line in cell_lines:
        for timepoint in timepoints:
            column = f"{cell_line}_log2:FC_{condition}_{timepoint}"
            delta[(cell_line, timepoint)] = after[column].to_numpy(dtype=float) - \
                                            before[column].to_numpy(dtype=float)
    return pd.DataFrame(delta, index=before.index)


def profile_correlation(before: pd.DataFrame,
                        after: pd.DataFrame,
                        cell_line: str,
                        timepoints: Sequence[str],
                        condition: str = "EGF",) -> np.ndarray:
    """
    Per-site Pearson correlation between the before and after temporal profiles.

    Mean-centred per site, so it measures whether the **shape** of the response survived the
    correction, independently of any shift in level. A site whose profile is a flat noise cloud
    will score low simply because it has no shape to preserve — read this together with the
    response amplitude, which `amplitude` returns.

    Args:
      before: Transformed table before correction.
      after: Transformed table after correction, row-aligned.
      cell_line: Cell-line prefix.
      timepoints: Post-stimulation timepoints forming the profile.
      condition: Treatment token in the column names.

    Returns:
      Array of correlations aligned to the rows, NaN where either profile is incomplete.
    """
    matrix_before = np.vstack([before[f"{cell_line}_log2:FC_{condition}_{t}"].to_numpy(dtype=float)
                               for t in timepoints]).T
    matrix_after = np.vstack([after[f"{cell_line}_log2:FC_{condition}_{t}"].to_numpy(dtype=float)
                              for t in timepoints]).T
    usable = np.isfinite(matrix_before).all(axis=1) & np.isfinite(matrix_after).all(axis=1)
    centred_before = matrix_before - matrix_before.mean(axis=1, keepdims=True)
    centred_after = matrix_after - matrix_after.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = ((centred_before * centred_after).sum(axis=1)
                       / np.sqrt((centred_before ** 2).sum(axis=1) * (centred_after ** 2).sum(axis=1)))
    return np.where(usable, correlation, np.nan)


def amplitude(table: pd.DataFrame,
              cell_line: str,
              timepoints: Sequence[str],
              condition: str = "EGF",) -> np.ndarray:
    """
    Per-site response amplitude, the largest |log2 FC| over the post-stimulation timepoints.

    Args:
      table: Transformed table.
      cell_line: Cell-line prefix.
      timepoints: Post-stimulation timepoints.
      condition: Treatment token in the column names.

    Returns:
      Array of amplitudes aligned to the rows.
    """
    columns = [f"{cell_line}_log2:FC_{condition}_{t}" for t in timepoints]
    return table[columns].abs().max(axis=1).to_numpy(dtype=float)


def peak_shift_matrix(before: pd.DataFrame,
                      after: pd.DataFrame,
                      cell_line: str,
                      timepoints: Sequence[str],
                      condition: str = "EGF",
                      min_amplitude: Optional[float] = None,) -> pd.DataFrame:
    """
    Cross-tabulate each site's peak timepoint before against after correction.

    Args:
      before: Transformed table before correction.
      after: Transformed table after correction, row-aligned.
      cell_line: Cell-line prefix.
      timepoints: Post-stimulation timepoints, in grid order.
      condition: Treatment token in the column names.
      min_amplitude: Optional minimum |log2 FC| before correction. Restricting to responders is
        important: on a flat site the peak is the argmax of noise and moves for free.

    Returns:
      DataFrame of counts, rows = peak before, columns = peak after, both ordered by the grid.
    """
    peak_before = before[f"{cell_line}_peak:FC_{condition}"]
    peak_after = after[f"{cell_line}_peak:FC_{condition}"]
    usable = peak_before.notna() & peak_after.notna()
    if min_amplitude is not None:
        usable = usable & (amplitude(before, cell_line, timepoints, condition) >= min_amplitude)
    order = [float(t) for t in timepoints]
    table = pd.crosstab(peak_before[usable], peak_after[usable])
    return table.reindex(index=order, columns=order, fill_value=0)


def plot_delta_heatmap(delta: pd.DataFrame,
                       cell_lines: Sequence[str] = CELL_LINES,
                       timepoints: Sequence[str] = ALL_TIMEPOINTS,
                       title: str = "Median |change in log2 FC| after correction",
                       ax=None,):
    """
    Heatmap of the median absolute change per cell line and timepoint.

    Args:
      delta: Output of `profile_delta`.
      cell_lines: Row order.
      timepoints: Column order.
      title: Axes title.
      ax: Optional matplotlib axes.

    Returns:
      The matplotlib axes the heatmap was drawn on.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    matrix = delta.abs().median().unstack()
    matrix = matrix.reindex(index=[c for c in cell_lines if c in matrix.index],
                            columns=[t for t in timepoints if t in matrix.columns],)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.85 * matrix.shape[1] + 4.0, 0.42 * len(matrix) + 2.0))
    cmap = LinearSegmentedColormap.from_list("seq", ("#cde2fb", "#9ec5f4", "#6da7ec",
                                                     "#3987e5", "#256abf", "#184f95", "#0d366b"))
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
    for i in range(len(matrix)):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if values[i, j] > 0.6 * np.nanmax(values) else VIZ_INK["primary"],)
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("median |delta log2 FC|", color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def plot_peak_shift(matrix: pd.DataFrame,
                    title: str = "Peak timepoint, before vs after correction",
                    ax=None,):
    """
    Heatmap of the peak-timepoint cross-tabulation, row-normalised.

    The diagonal is "peak unchanged". Mass off the diagonal is the correction moving when a site
    is called to respond, which is what propagates into any downstream analysis keyed on peak
    time.

    Args:
      matrix: Counts from `peak_shift_matrix`.
      title: Axes title.
      ax: Optional matplotlib axes.

    Returns:
      The matplotlib axes the heatmap was drawn on.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    totals = matrix.sum(axis=1).replace(0, np.nan)
    fraction = matrix.div(totals, axis=0)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.75 * matrix.shape[1] + 3.5, 0.75 * len(matrix) + 2.5))
    cmap = LinearSegmentedColormap.from_list("seq", ("#cde2fb", "#9ec5f4", "#6da7ec",
                                                     "#3987e5", "#256abf", "#184f95", "#0d366b"))
    values = fraction.to_numpy(dtype=float)
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), [f"{int(c)}" for c in matrix.columns])
    ax.set_yticks(range(len(matrix)), [f"{int(i)}" for i in matrix.index])
    for i in range(len(matrix)):
        for j in range(matrix.shape[1]):
            if not np.isfinite(values[i, j]) or values[i, j] == 0:
                continue
            ax.text(j, i, f"{values[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if values[i, j] > 0.55 else VIZ_INK["primary"],)
    _style_axis(ax, title, "peak timepoint AFTER (min)", "peak timepoint BEFORE (min)")
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label("fraction of the row", color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def plot_profile_panel(before: pd.DataFrame,
                       after: pd.DataFrame,
                       rows: Sequence[int],
                       cell_line: str,
                       timepoints: Sequence[str],
                       labels: Optional[Sequence[str]] = None,
                       condition: str = "EGF",
                       n_columns: int = 4,
                       title: str = "",):
    """
    Small multiples of the before and after temporal profile for chosen sites.

    Args:
      before: Transformed table before correction.
      after: Transformed table after correction, row-aligned.
      rows: Positional row indices of the sites to draw.
      cell_line: Cell-line prefix.
      timepoints: Post-stimulation timepoints, in grid order.
      labels: Panel titles, one per row; positional indices are used when omitted.
      condition: Treatment token in the column names.
      n_columns: Panels per row of the figure.
      title: Figure title.

    Returns:
      The matplotlib figure holding the panels.
    """
    import matplotlib.pyplot as plt

    minutes = [float(t) for t in timepoints]
    n_rows = int(np.ceil(len(rows) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns,
                                figsize=(3.1 * n_columns, 2.35 * n_rows),
                                squeeze=False,)
    for position, row in enumerate(rows):
        ax = axes[position // n_columns][position % n_columns]
        values_before = [before[f"{cell_line}_log2:FC_{condition}_{t}"].iloc[row] for t in timepoints]
        values_after = [after[f"{cell_line}_log2:FC_{condition}_{t}"].iloc[row] for t in timepoints]
        ax.axhline(0, color=VIZ_GRID, linewidth=1.0)
        ax.plot(minutes, values_before, color=VIZ_INK["muted"], marker="o", markersize=3.5,
                linewidth=1.6, label="before",)
        ax.plot(minutes, values_after, color=VIZ_SERIES[0], marker="o", markersize=3.5,
                linewidth=2.0, label="after",)
        ax.set_xscale("log")
        ax.set_xticks(minutes, [str(int(m)) for m in minutes], fontsize=7)
        _style_axis(ax, labels[position] if labels is not None else str(row))
        ax.grid(axis="y", color=VIZ_GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        if position == 0:
            ax.legend(frameon=False, fontsize=8, labelcolor=VIZ_INK["secondary"])
    for empty in range(len(rows), n_rows * n_columns):
        axes[empty // n_columns][empty % n_columns].axis("off")
    figure.supxlabel("minutes after EGF (log scale)", color=VIZ_INK["secondary"], fontsize=9)
    figure.supylabel("log2 FC vs starve", color=VIZ_INK["secondary"], fontsize=9)
    if title:
        figure.suptitle(title, color=VIZ_INK["primary"], fontsize=12, x=0.01, ha="left")
    return figure


# ── 8. Batch correction (Python port of limma::removeBatchEffect) ───────────────────────
#
# Added 2026-11-25 so the whole diaPASEF correction chain (batch -> failed runs -> charge ->
# loading) can run in one Python notebook (`diaPASEF_full_correction.ipynb`). It reproduces
# `limma::removeBatchEffect(x, batch = batch, design = model.matrix(~ 0 + bio_group))` as run by
# `notebooks/01_preprocessing/batch_correction_diapasef.rmd`; the notebook checks the two agree.


def load_batch_sheet(path,
                     columns: Optional[Sequence[str]] = None,) -> pd.DataFrame:
    """
    Read the diaPASEF sample sheet (`Experiment/hme1_diaPASEF/Data/batch_info.tsv`).

    The biological group of a run is its cell line x timepoint, the finest biological unit in the
    experiment (the same `bio_group` as `build_bio_group()` in `src/batch_correction_diapasef.R`).
    The pooled MIX references share one group, "reference".

    Args:
      path: Path of the sample sheet (columns `sample_Id` or `sample_id`, `batch`,
        `is_reference`, optionally `injection_order`).
      columns: Optional list of data columns; if given, the sheet is restricted and ordered to
        them and a ValueError is raised for any column the sheet does not know.

    Returns:
      DataFrame indexed by the sample column name with cell_line, timepoint, replicate, batch
      (string), is_reference (bool), injection_order and group.
    """
    sheet = pd.read_csv(path, sep="\t")
    id_column = "sample_id" if "sample_id" in sheet.columns else "sample_Id"
    sheet = sheet.set_index(id_column)
    parts = sheet.index.to_series().str.split("_")
    is_reference = sheet["is_reference"].astype(str).str.upper().eq("TRUE")
    out = pd.DataFrame({"cell_line": parts.str[0],
                        "timepoint": parts.str[3],
                        "replicate": parts.str[4],
                        "batch": sheet["batch"].astype(str),
                        "is_reference": is_reference,
                        "injection_order": sheet.get("injection_order"),},
                       index=sheet.index)
    out["group"] = np.where(out["is_reference"], "reference", out["cell_line"] + "_" + out["timepoint"])
    out.index.name = "column"
    if columns is not None:
        unknown = [column for column in columns if column not in out.index]
        if unknown:
            raise ValueError(f"{len(unknown)} columns are not in the sample sheet, e.g. {unknown[:3]}")
        out = out.loc[list(columns)]
    return out


def remove_batch_effect(df: pd.DataFrame,
                        sheet: pd.DataFrame,
                        columns: Optional[Sequence[str]] = None,
                        tol: float = 1e-7,) -> tuple:
    """
    Remove an additive per-site batch offset, protecting the biological groups — a vectorised
    port of `limma::removeBatchEffect(x, batch, design = ~ 0 + group)`.

    Per site, on the log2 scale and on the observed runs only, the model
    `log2 I = group mean + batch effect` is fitted (batch in sum-to-zero coding, as limma does),
    and the batch part is subtracted from every observed value. Because the batch effects sum to
    zero, the overall level of a site is kept. With the group means in the model, the batch
    coefficients are the regression of the within-group-centred intensities on the within-group-
    centred batch codes (Frisch-Waugh), which is what makes it vectorisable. A batch coefficient
    that cannot be estimated for a site (e.g. the site is seen in one batch only) is set to 0, as
    limma does; the aliasing rule is R's QR pivoting (column dropped when its norm after removing
    the earlier columns falls below `tol` x its original norm).

    Missing values stay missing; nothing is imputed. The correction is location-only.

    Args:
      df: DataFrame with linear (raw:abs) intensity columns. Never modified.
      sheet: Output of `load_batch_sheet` (needs `group` and `batch`), indexed by column name.
      columns: Data columns to correct; default every column of `sheet` present in df. All of
        them enter the fit (the MIX references too, as their own group).
      tol: Aliasing tolerance, as in R's lm.fit.

    Returns:
      Tuple (corrected DataFrame, details). The DataFrame is a copy of df with the columns replaced
      by corrected linear intensities. `details` is a DataFrame aligned to df.index with one
      column per batch coefficient (`beta_batch<level>`, the levels except the last, as in
      limma) and `n_nonestimable` (number of batch coefficients set to 0 for that site).
    """
    if columns is None:
        columns = [column for column in sheet.index if column in df.columns]
    columns = list(columns)
    info = sheet.loc[columns]

    values = df[columns].to_numpy(dtype=float)
    observed = np.isfinite(values) & (values > 0)
    log2_values = np.where(observed, np.log2(np.where(observed, values, 1.0)), np.nan)
    n_sites, n_runs = log2_values.shape

    # sum-to-zero batch codes (contr.sum): level k -> +1 in column k, last level -> -1 everywhere
    levels = sorted(info["batch"].unique())
    batch = info["batch"].to_numpy()
    codes = np.zeros((n_runs, len(levels) - 1))
    for k, level in enumerate(levels[:-1]):
        codes[batch == level, k] = 1.0
    codes[batch == levels[-1], :] = -1.0

    group_labels, group_index = np.unique(info["group"].to_numpy(), return_inverse=True)
    one_hot = np.zeros((n_runs, len(group_labels)))
    one_hot[np.arange(n_runs), group_index] = 1.0

    weight = observed.astype(float)
    counts = weight @ one_hot                                   # sites x groups
    safe_counts = np.where(counts > 0, counts, 1.0)
    y_zero = np.where(observed, log2_values, 0.0)
    y_centred = np.where(observed, y_zero - ((y_zero @ one_hot) / safe_counts)[:, group_index], 0.0)

    n_codes = codes.shape[1]
    z_centred = np.empty((n_codes, n_sites, n_runs))
    original_norm = np.empty((n_sites, n_codes))
    for k in range(n_codes):
        z_mean = ((weight * codes[:, k]) @ one_hot) / safe_counts
        z_centred[k] = np.where(observed, codes[:, k][None, :] - z_mean[:, group_index], 0.0)
        original_norm[:, k] = np.sqrt((weight * codes[:, k] ** 2).sum(axis=1))

    gram = np.einsum("ksr,lsr->skl", z_centred, z_centred)      # sites x k x k
    rhs = np.einsum("ksr,sr->sk", z_centred, y_centred)         # sites x k

    # Cholesky with R's pivoting rule: a column aliased with the earlier ones is dropped (beta = 0)
    chol = np.zeros((n_sites, n_codes, n_codes))
    kept = np.zeros((n_sites, n_codes), dtype=bool)
    for j in range(n_codes):
        residual_sq = gram[:, j, j].copy()
        for i in range(j):
            numerator = gram[:, j, i] - (chol[:, j, :i] * chol[:, i, :i]).sum(axis=1)
            chol[:, j, i] = np.where(kept[:, i], numerator / np.where(kept[:, i], chol[:, i, i], 1.0), 0.0)
            residual_sq = residual_sq - chol[:, j, i] ** 2
        residual = np.sqrt(np.clip(residual_sq, 0.0, None))
        kept[:, j] = (original_norm[:, j] > 0) & (residual >= tol * original_norm[:, j])
        chol[:, j, j] = np.where(kept[:, j], residual, 0.0)

    forward = np.zeros((n_sites, n_codes))
    for j in range(n_codes):
        partial = rhs[:, j] - (chol[:, j, :j] * forward[:, :j]).sum(axis=1)
        forward[:, j] = np.where(kept[:, j], partial / np.where(kept[:, j], chol[:, j, j], 1.0), 0.0)
    beta = np.zeros((n_sites, n_codes))
    for j in reversed(range(n_codes)):
        partial = forward[:, j] - (chol[:, j + 1:, j] * beta[:, j + 1:]).sum(axis=1)
        beta[:, j] = np.where(kept[:, j], partial / np.where(kept[:, j], chol[:, j, j], 1.0), 0.0)

    corrected_log2 = log2_values - beta @ codes.T
    corrected = df.copy()
    corrected[columns] = np.where(observed, np.power(2.0, corrected_log2), np.nan)

    details = pd.DataFrame(beta, index=df.index, columns=[f"beta_batch{level}" for level in levels[:-1]])
    details["n_nonestimable"] = (~kept).sum(axis=1)
    return corrected, details


def loading_offsets(df: pd.DataFrame,
                    min_run_coverage: float = 0.90,
                    cell_lines: Sequence[str] = CELL_LINES,
                    timepoints: Sequence[str] = ALL_TIMEPOINTS,
                    replicates: Sequence[int] = REPLICATES,
                    condition: str = "EGF",) -> pd.DataFrame:
    """
    Per-run loading offset against the other replicates of the same cell line and timepoint.

    The offset of a run is the median, over well-covered sites, of its log2 intensity minus the
    median of its replicate group at that site — the quantity `correct_charge_bias(...,
    correct_loading=True, loading_scope="replicate_group")` removes. Runs that are entirely
    missing (excluded) get NaN.

    Args:
      df: DataFrame carrying the raw:abs columns (linear).
      min_run_coverage: Fraction of runs a site must be detected in to enter the median.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.

    Returns:
      DataFrame with one row per run: column, cell_line, timepoint, replicate, offset (log2).
    """
    log2_values = log2_run_matrix(df, cell_lines, timepoints, replicates, condition)
    mask = well_covered_mask(log2_values.dropna(axis=1, how="all"), min_run_coverage)
    rows = []
    for cell_line in cell_lines:
        for timepoint in timepoints:
            trio = [f"{cell_line}_raw:abs_{condition}_{timepoint}_r{r}" for r in replicates]
            block = log2_values[trio].to_numpy(dtype=float)[mask]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)   # all-NaN (excluded) runs
                centre = np.nanmedian(block, axis=1)
                for position, column in enumerate(trio):
                    rows.append({"column": column, "cell_line": cell_line, "timepoint": timepoint,
                                 "replicate": replicates[position],
                                 "offset": float(np.nanmedian(block[:, position] - centre)),})
    return pd.DataFrame(rows)


def replicate_group_stats(df: pd.DataFrame,
                          cell_lines: Sequence[str] = CELL_LINES,
                          timepoints: Sequence[str] = ALL_TIMEPOINTS,
                          replicates: Sequence[int] = REPLICATES,
                          condition: str = "EGF",) -> tuple:
    """
    Per site and replicate group (cell line x timepoint): mean and SD of log2 intensity.

    A light version of what `run_diapasef_transformations` computes (`log2:mean`, `log2:sd`), used
    to compare correction stages without building the full transformed table each time.

    Args:
      df: DataFrame carrying the raw:abs columns (linear).
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      replicates: Replicate numbers.
      condition: Treatment token in the column names.

    Returns:
      Tuple (means, sds): DataFrames aligned to df.index with one column per group, named
      "{cell_line}_{timepoint}". The mean uses the observed replicates; the SD (ddof=1) is NaN
      with fewer than 2 observed replicates.
    """
    log2_values = log2_run_matrix(df, cell_lines, timepoints, replicates, condition)
    means, sds = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for cell_line in cell_lines:
            for timepoint in timepoints:
                trio = [f"{cell_line}_raw:abs_{condition}_{timepoint}_r{r}" for r in replicates]
                block = log2_values[trio].to_numpy(dtype=float)
                n_obs = np.isfinite(block).sum(axis=1)
                means[f"{cell_line}_{timepoint}"] = np.nanmean(block, axis=1)
                sds[f"{cell_line}_{timepoint}"] = np.where(n_obs >= 2, np.nanstd(block, axis=1, ddof=1), np.nan)
    return pd.DataFrame(means, index=df.index), pd.DataFrame(sds, index=df.index)


def reference_curve_for(fit: dict,
                        column: str,
                        reference_scope: str = "cell_line",) -> np.ndarray:
    """
    The "normal" charge curve a run is corrected towards.

    Runs without any data (excluded runs, all-NaN) have an all-zero curve in `fit["curves"]` and
    are left out of every median.

    Args:
      fit: Output of `fit_charge_curves`.
      column: Run column the reference is wanted for.
      reference_scope: "cell_line" — median curve of the run's cell line (all its timepoints);
        "timepoint" — median curve of every run at the run's timepoint, across cell lines.

    Returns:
      1-D array, one value per property bin (log2).
    """
    curves = fit["curves"]
    bin_columns = [c for c in curves.columns if c.startswith("bin")]
    values = curves[bin_columns]
    has_data = ~(values == 0).all(axis=1)
    if reference_scope == "cell_line":
        members = has_data & (curves["cell_line"] == curves.loc[column, "cell_line"])
    elif reference_scope == "timepoint":
        members = has_data & (curves["timepoint"] == curves.loc[column, "timepoint"])
    else:
        raise ValueError(f"reference_scope must be 'cell_line' or 'timepoint', got {reference_scope!r}")
    return values.loc[members].median().to_numpy(dtype=float)


def _run_deviation(df: pd.DataFrame,
                   column: str,
                   min_run_coverage: float = 0.90,) -> np.ndarray:
    """
    A run's log2 deviation from its cell line's per-site median, minus its own median deviation —
    the quantity the charge curves are estimated from — on well-covered sites (NaN elsewhere).

    Args:
      df: DataFrame carrying the raw:abs columns (linear).
      column: Run column.
      min_run_coverage: Coverage threshold defining well-covered sites.

    Returns:
      1-D array aligned to df.index.
    """
    log2_values = log2_run_matrix(df)
    mask = well_covered_mask(log2_values, min_run_coverage)
    cell_line = column.split("_")[0]
    line_columns = [c for c in log2_values.columns if c.split("_")[0] == cell_line]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        reference = np.nanmedian(log2_values[line_columns].to_numpy(dtype=float), axis=1)
    deviation = log2_values[column].to_numpy(dtype=float) - reference
    deviation = np.where(mask, deviation, np.nan)
    return deviation - np.nanmedian(deviation)


def plot_run_charge_correction(before: pd.DataFrame,
                               after: pd.DataFrame,
                               fit: dict,
                               column: str,
                               properties: pd.DataFrame,
                               reference_scope: str = "timepoint",
                               property_name: str = "net_charge",
                               min_run_coverage: float = 0.90,
                               n_points: int = 4000,
                               seed: int = 0,
                               axes=None,):
    """
    Show the charge correction of one run: its sites' deviation against net charge before and
    after, with the run's curve and the reference curve it is corrected towards.

    Left panel (before): each dot is a well-covered site, y = how far this run reads it from the
    cell line's usual level (log2, run's overall offset removed). Black line = the run's median
    per charge bin (its charge curve); dashed lines = the reference curves (cell-line and
    timepoint); the shaded gap between the run curve and the chosen reference is what is
    subtracted. Right panel (after): the same sites after the correction, with the new median
    per bin.

    Args:
      before: Table the fit was estimated on (linear raw:abs columns).
      after: The charge-corrected table.
      fit: Output of `fit_charge_curves` on `before`.
      column: Run column to show, e.g. "WT_raw:abs_EGF_5_r3".
      properties: Output of `peptide_properties`.
      reference_scope: Reference the correction used ("cell_line" or "timepoint"), highlighted.
      property_name: Property on the x axis (the one the fit was made on).
      min_run_coverage: Coverage threshold for the sites shown.
      n_points: Number of sites drawn as dots (random subsample; the curves use all sites).
      seed: Random seed for the subsample.
      axes: Optional pair of matplotlib axes.

    Returns:
      The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    if axes is None:
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True,)
    else:
        figure = axes[0].figure
    x = properties[property_name].to_numpy(dtype=float)
    bin_index = fit["bin_index"]
    bin_columns = [c for c in fit["curves"].columns if c.startswith("bin")]
    centres = np.array([np.nanmedian(x[bin_index == k]) if (bin_index == k).any() else np.nan
                        for k in range(len(bin_columns))])
    run_curve = fit["curves"].loc[column, bin_columns].to_numpy(dtype=float)
    references = {scope: reference_curve_for(fit, column, reference_scope=scope,)
                  for scope in ("cell_line", "timepoint",)}
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-0.3, 0.3, size=len(x))

    for ax, table, label in ((axes[0], before, "before"), (axes[1], after, "after"),):
        deviation = _run_deviation(table, column, min_run_coverage)
        shown = np.flatnonzero(np.isfinite(deviation))
        if shown.size > n_points:
            shown = rng.choice(shown, n_points, replace=False)
        ax.scatter(x[shown] + jitter[shown], deviation[shown], s=3, alpha=0.18, color="0.45", linewidths=0,)
        binned = np.array([np.nanmedian(deviation[bin_index == k]) if np.isfinite(deviation[bin_index == k]).any()
                           else np.nan for k in range(len(bin_columns))])
        ax.plot(centres, binned, color="black", lw=2.2, marker="o", ms=4, label=f"this run ({label}), median per bin",)
        for scope, curve in references.items():
            ax.plot(centres, curve, ls="--", lw=1.6 if scope == reference_scope else 1.0,
                    color=VIZ_SERIES[0] if scope == "timepoint" else VIZ_SERIES[1],
                    alpha=1.0 if scope == reference_scope else 0.6,
                    label=f"reference: {'same timepoint, all lines' if scope == 'timepoint' else 'same cell line, all timepoints'}"
                          + (" (used)" if scope == reference_scope else ""),)
        if label == "before":
            ax.fill_between(centres, run_curve, references[reference_scope], color="#d03b3b", alpha=0.18,
                            label="removed by the correction",)
        ax.axhline(0, color="0.6", lw=0.8,)
        ax.set_ylim(-1.5, 1.5)
        ax.set_xlabel(f"predicted {property_name.replace('_', ' ')} (more acidic / more phosphates →)")
        ax.set_title(f"{label} charge correction", fontsize=10,)
        ax.grid(alpha=0.25,)
    axes[0].set_ylabel("log2 deviation from the cell line's usual level")
    axes[0].legend(fontsize=7, loc="lower left",)
    figure.suptitle(column, weight="bold",)
    return figure


def charge_bias_table(long: pd.DataFrame,
                      property_name: str = "net_charge",
                      cell_lines: Sequence[str] = CELL_LINES,
                      timepoints: Sequence[str] = ALL_TIMEPOINTS,) -> pd.DataFrame:
    """
    Cell line x timepoint grid of the per-run property bias, averaged over the replicates.

    Args:
      long: Long bias table from `scan_artefacts`.
      property_name: Property to tabulate.
      cell_lines: Row order.
      timepoints: Column order.

    Returns:
      DataFrame (cell lines x timepoints) of the mean centred bias, log2.
    """
    table = long[long["property"] == property_name]
    return (table.pivot_table(index="cell_line", columns="timepoint", values="bias", aggfunc="mean",)
                 .reindex(index=list(cell_lines), columns=list(timepoints),))


def replicate_group_fold_changes(df: pd.DataFrame,
                                 cell_lines: Sequence[str] = CELL_LINES,
                                 timepoints: Sequence[str] = ALL_TIMEPOINTS,
                                 reference: str = "starve",) -> pd.DataFrame:
    """
    log2 fold change of every replicate-group mean against the same cell line's reference group.

    Same arithmetic as `log2:FC` in `run_diapasef_transformations` (mean of log2 over the observed
    replicates), without building the full transformed table.

    Args:
      df: DataFrame carrying the raw:abs columns (linear).
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      reference: Reference timepoint (default "starve").

    Returns:
      DataFrame aligned to df.index with one column "{cell_line}_{timepoint}" per non-reference group.
    """
    means, _ = replicate_group_stats(df, cell_lines, timepoints)
    return pd.DataFrame({f"{c}_{t}": means[f"{c}_{t}"] - means[f"{c}_{reference}"]
                         for c in cell_lines for t in timepoints if t != reference}, index=df.index)


def as_line_timepoint_grid(values: pd.Series,
                           cell_lines: Sequence[str] = CELL_LINES,
                           timepoints: Sequence[str] = ALL_TIMEPOINTS,) -> pd.DataFrame:
    """
    Reshape a Series indexed "{cell_line}_{timepoint}" into a cell line x timepoint grid.

    Args:
      values: Series indexed by group name, e.g. the column medians of
        `replicate_group_fold_changes`.
      cell_lines: Row order.
      timepoints: Column order; timepoints absent from the index are dropped.

    Returns:
      DataFrame (cell lines x timepoints).
    """
    parts = values.index.to_series().str.rsplit("_", n=1)
    grid = pd.DataFrame({"line": parts.str[0], "tp": parts.str[1], "value": values.to_numpy()})
    grid = grid.pivot(index="line", columns="tp", values="value")
    return grid.reindex(index=list(cell_lines), columns=[t for t in timepoints if t in grid.columns])


# ── 9. Two-tier charge correction (2026-11-25) ──────────────────────────────────────────
#
# Step A — per run, against its own replicate group (same cell line x timepoint): the run's
#   charge curve of (log2 run - group median per site) is subtracted. The three replicates share
#   the biology, so this removes only run-to-run (technical) charge differences, and it does not
#   use a site's level across the time course (which is dynamic).
# Step B — only for (cell line, timepoint) groups explicitly approved: a charge bias shared by all
#   replicates of the group, measured against the other lines at the same timepoint on "stable"
#   sites (flat across the time course in the other lines), is subtracted from all runs of the
#   group. Every other group-level pattern (biology, shared timepoint patterns) is left as it is.


def _charge_bins(properties: pd.DataFrame,
                 property_name: str = "net_charge",
                 n_bins: int = 12,) -> tuple:
    """
    Quantile bins over one peptide property, as in `fit_charge_curves`.

    Args:
      properties: Output of `peptide_properties`.
      property_name: Property to bin on.
      n_bins: Number of quantile bins (fewer when quantiles coincide).

    Returns:
      Tuple (bin index per site, number of bins).
    """
    values = properties[property_name].to_numpy(dtype=float)
    edges = np.unique(np.nanquantile(values[np.isfinite(values)], np.linspace(0, 1, n_bins + 1))).astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    return _joint_bin_index(values[:, None], [edges])


def _group_columns(log2_values: pd.DataFrame,
                   cell_line: str,
                   timepoint: str,
                   replicates: Sequence[int] = REPLICATES,
                   condition: str = "EGF",) -> list:
    """
    Replicate columns of one group that hold any data (excluded runs are left out).

    Args:
      log2_values: Per-run log2 matrix.
      cell_line: Cell-line prefix.
      timepoint: Timepoint label.
      replicates: Replicate numbers.
      condition: Treatment token.

    Returns:
      List of column names.
    """
    columns = [f"{cell_line}_raw:abs_{condition}_{timepoint}_r{r}" for r in replicates]
    return [c for c in columns if c in log2_values.columns and log2_values[c].notna().any()]


def _apply_log2_adjustment(df: pd.DataFrame,
                           adjustments: dict,) -> pd.DataFrame:
    """
    Subtract a per-site log2 adjustment from the given linear columns.

    Args:
      df: DataFrame with linear raw:abs columns. Never modified.
      adjustments: {column: 1-D array of log2 adjustments aligned to df.index}.

    Returns:
      Copy of df with I_new = I * 2^(-adjustment) on observed values; missing stay missing.
    """
    corrected = df.copy()
    for column, adjustment in adjustments.items():
        raw = df[column].to_numpy(dtype=float)
        observed = np.isfinite(raw) & (raw > 0)
        new = raw.copy()
        new[observed] = raw[observed] * np.power(2.0, -adjustment[observed])
        corrected[column] = new
    return corrected


def stable_site_masks(df: pd.DataFrame,
                      quantile: float = 0.25,
                      min_run_coverage: float = 0.90,
                      cell_lines: Sequence[str] = CELL_LINES,
                      timepoints: Sequence[str] = ALL_TIMEPOINTS,) -> dict:
    """
    Per cell line, the well-covered sites that barely move in the OTHER cell lines.

    A site's score is its median |log2 FC| (vs starve, stimulated timepoints only) over the other
    seven lines; the lowest `quantile` of well-covered sites are "stable". Biology should not move
    them in the line itself either, so a charge-linked shift on them is evidence for an artefact.
    The line itself is left out so its own (possibly biased) values do not decide the set.

    Args:
      df: DataFrame with linear raw:abs columns.
      quantile: Share of well-covered sites called stable.
      min_run_coverage: Coverage threshold for well-covered sites.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.

    Returns:
      Dict {cell line: boolean array aligned to df.index}.
    """
    fold_changes = replicate_group_fold_changes(df, cell_lines, timepoints)
    covered = well_covered_mask(log2_run_matrix(df, cell_lines, timepoints), min_run_coverage)
    masks = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for cell_line in cell_lines:
            columns = [c for c in fold_changes.columns
                       if c.rsplit("_", 1)[0] != cell_line and c.rsplit("_", 1)[1] != "full"]
            score = np.nanmedian(np.abs(fold_changes[columns].to_numpy(dtype=float)), axis=1)
            threshold = np.nanquantile(score[covered], quantile)
            masks[cell_line] = covered & (score <= threshold)
    return masks


def _cross_line_deviation(log2_values: pd.DataFrame,
                          cell_lines: Sequence[str] = CELL_LINES,
                          timepoints: Sequence[str] = ALL_TIMEPOINTS,
                          condition: str = "EGF",) -> tuple:
    """
    Each line's baseline per site and, per timepoint, the other lines' typical deviation from theirs.

    baseline_L = median over L's timepoints of its group means (used only on stable sites, where
    the time course is flat); d_L(t) = mean_L(t) - baseline_L; reference for line L at t = median of
    d_l(t) over the other lines l != L.

    Args:
      log2_values: Per-run log2 matrix.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      condition: Treatment token.

    Returns:
      Tuple (baseline dict {line: array}, reference dict {(line, timepoint): array}).
    """
    means, deviation, baseline = {}, {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for cell_line in cell_lines:
            for timepoint in timepoints:
                columns = _group_columns(log2_values, cell_line, timepoint, condition=condition)
                means[(cell_line, timepoint)] = np.nanmean(log2_values[columns].to_numpy(dtype=float), axis=1)
            baseline[cell_line] = np.nanmedian(np.column_stack([means[(cell_line, t)] for t in timepoints]), axis=1)
            for timepoint in timepoints:
                deviation[(cell_line, timepoint)] = means[(cell_line, timepoint)] - baseline[cell_line]
        reference = {(cell_line, timepoint): np.nanmedian(np.column_stack([deviation[(other, timepoint)]
                                                                           for other in cell_lines if other != cell_line]), axis=1)
                     for cell_line in cell_lines for timepoint in timepoints}
    return baseline, reference


def group_charge_bias(df: pd.DataFrame,
                      properties: pd.DataFrame,
                      stable_masks: dict,
                      property_name: str = "net_charge",
                      top_quantile: float = 0.90,
                      bottom_quantile: float = 0.50,
                      cell_lines: Sequence[str] = CELL_LINES,
                      timepoints: Sequence[str] = ALL_TIMEPOINTS,
                      condition: str = "EGF",) -> pd.DataFrame:
    """
    Charge bias of every run against the other lines at the same timepoint, on stable sites — the
    detector for step B (a bias shared by all replicates of one group).

    Per run: deviation = log2 run - its line's baseline - the other lines' deviation at that
    timepoint (`_cross_line_deviation`); bias = median deviation of the high-property peptides
    (top decile) minus that of the bottom half, on the line's stable sites.

    Args:
      df: DataFrame with linear raw:abs columns.
      properties: Output of `peptide_properties`.
      stable_masks: Output of `stable_site_masks`.
      property_name: Property defining "high" and "low".
      top_quantile: Quantile above which a peptide counts as high-property.
      bottom_quantile: Quantile below which a peptide counts as the reference group.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      condition: Treatment token.

    Returns:
      DataFrame with one row per (cell_line, timepoint): mean_bias, replicate_values, same_sign
      (all replicates share the sign of the mean) and n_runs.
    """
    log2_values = log2_run_matrix(df, cell_lines, timepoints, condition=condition)
    baseline, reference = _cross_line_deviation(log2_values, cell_lines, timepoints, condition)
    values = properties[property_name].to_numpy(dtype=float)
    rows = []
    for cell_line in cell_lines:
        stable = stable_masks[cell_line]
        high = stable & (values >= np.nanquantile(values[stable], top_quantile))
        low = stable & (values <= np.nanquantile(values[stable], bottom_quantile))
        for timepoint in timepoints:
            run_values = []
            for column in _group_columns(log2_values, cell_line, timepoint, condition=condition):
                deviation = (log2_values[column].to_numpy(dtype=float) - baseline[cell_line]
                             - reference[(cell_line, timepoint)])
                run_values.append(float(np.nanmedian(deviation[high]) - np.nanmedian(deviation[low])))
            mean_bias = float(np.mean(run_values)) if run_values else np.nan
            rows.append({"cell_line": cell_line, "timepoint": timepoint, "n_runs": len(run_values),
                         "mean_bias": mean_bias,
                         "same_sign": bool(run_values) and bool(np.all(np.sign(run_values) == np.sign(mean_bias))),
                         "replicate_values": np.round(run_values, 2).tolist(),})
    return pd.DataFrame(rows)


def correct_charge_two_tier(df: pd.DataFrame,
                            properties: pd.DataFrame,
                            approved_groups: Sequence[tuple] = (("WT", "5"),),
                            property_name: str = "net_charge",
                            n_bins: int = 12,
                            min_per_bin: int = 30,
                            min_run_coverage: float = 0.90,
                            stable_quantile: float = 0.25,
                            cell_lines: Sequence[str] = CELL_LINES,
                            timepoints: Sequence[str] = ALL_TIMEPOINTS,
                            condition: str = "EGF",) -> tuple:
    """
    Two-tier charge correction: A (every run vs its own replicate group) then B (approved groups
    only, vs the other lines at the same timepoint on stable sites). See the section comment.

    Step A, per run: deviation = log2 run - median of its replicate group per site, minus the
    run's median deviation (the loading part, corrected separately); its median per charge bin is
    subtracted. Estimated on well-covered sites, applied to all. A group with 2 runs is corrected
    towards their mean.

    Step B, per approved group (L, t), on the A-corrected values: per site, group mean - L's
    baseline - the other lines' deviation at t, on L's stable sites, minus its median; the median per
    charge bin is subtracted from every run of the group.

    Args:
      df: DataFrame with linear raw:abs columns (batch-corrected). Never modified.
      properties: Output of `peptide_properties`.
      approved_groups: (cell_line, timepoint) pairs for step B; () for step A only.
      property_name: Property the correction acts on.
      n_bins: Number of quantile bins.
      min_per_bin: Minimum sites for a bin to be estimated (sparser bins take the curve's median).
      min_run_coverage: Coverage threshold for the sites the curves are estimated on.
      stable_quantile: Share of well-covered sites called stable for step B.
      cell_lines: Cell-line prefixes.
      timepoints: Timepoint labels.
      condition: Treatment token.

    Returns:
      Tuple (corrected DataFrame, info). info holds 'curves_a' (DataFrame, run x bin, log2),
      'curves_b' ({(line, timepoint): array per bin}), 'bin_index', 'stable_masks' and 'report'
      (one row per run: step, median and max |adjustment| in log2).
    """
    bin_index, n_cells = _charge_bins(properties, property_name, n_bins)
    log2_values = log2_run_matrix(df, cell_lines, timepoints, condition=condition)
    covered = well_covered_mask(log2_values, min_run_coverage)

    # ── step A ──
    curves_a, adjustments = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for cell_line in cell_lines:
            for timepoint in timepoints:
                columns = _group_columns(log2_values, cell_line, timepoint, condition=condition)
                if len(columns) < 2:
                    continue
                block = log2_values[columns].to_numpy(dtype=float)
                group_median = np.nanmedian(block, axis=1)
                for position, column in enumerate(columns):
                    deviation = np.where(covered, block[:, position] - group_median, np.nan)
                    deviation = deviation - np.nanmedian(deviation)
                    curve = _binned_surface(bin_index, n_cells, deviation, min_per_bin)
                    curves_a[column] = curve
                    adjustments[column] = curve[bin_index]
    after_a = _apply_log2_adjustment(df, adjustments)

    # ── step B ──
    stable_masks = stable_site_masks(after_a, stable_quantile, min_run_coverage, cell_lines, timepoints)
    log2_after_a = log2_run_matrix(after_a, cell_lines, timepoints, condition=condition)
    baseline, reference = _cross_line_deviation(log2_after_a, cell_lines, timepoints, condition)
    curves_b, adjustments_b = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for cell_line, timepoint in approved_groups:
            columns = _group_columns(log2_after_a, cell_line, timepoint, condition=condition)
            group_mean = np.nanmean(log2_after_a[columns].to_numpy(dtype=float), axis=1)
            deviation = group_mean - baseline[cell_line] - reference[(cell_line, timepoint)]
            deviation = np.where(stable_masks[cell_line], deviation, np.nan)
            deviation = deviation - np.nanmedian(deviation)
            curve = _binned_surface(bin_index, n_cells, deviation, min_per_bin)
            curves_b[(cell_line, timepoint)] = curve
            for column in columns:
                adjustments_b[column] = curve[bin_index]
    corrected = _apply_log2_adjustment(after_a, adjustments_b)

    rows = []
    for column in log2_values.columns:
        observed = np.isfinite(log2_values[column].to_numpy(dtype=float))
        for step, table in (("A", adjustments), ("B", adjustments_b)):
            if column in table and observed.any():
                applied = np.abs(table[column][observed])
                rows.append({"column": column, "step": step,
                             "median_abs_correction_log2": float(np.median(applied)),
                             "max_abs_correction_log2": float(np.max(applied)),})
    info = {"curves_a": pd.DataFrame(curves_a).T,
            "curves_b": curves_b,
            "bin_index": bin_index,
            "stable_masks": stable_masks,
            "report": pd.DataFrame(rows),}
    return corrected, info

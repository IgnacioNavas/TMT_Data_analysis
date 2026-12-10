"""
Cluster-centroid transfer between cell lines.

The workflow this module supports is the one described in CLAUDE.md under
"Data analysis overview", option 2: cluster the temporal profiles of **one** reference cell
line (WT), then assign every other cell line's profile to its nearest reference centroid.
A site that lands in a different cluster in a mutant than in WT is a *switcher* — a candidate
for "this site's dynamics changed when the feedback was removed".

Three things make that statement fragile, and every function here exists to keep them visible:

1. **The label is a quantisation of a continuum.** `clustering_method_decision.md` measured an
   effective dimensionality of 2.85 on the TMT data and a structureless null reproducing ~75%
   of the silhouette at every k. A site sitting between two centroids switches for free.
   `assign_to_centroids` therefore returns the **assignment margin** alongside the label, and
   `switching_vs_margin` reports the switching rate as a function of it.

2. **A cell line's whole fold-change distribution can be offset.** On `hme1_diaPASEF` the WT
   `log2:FC` median is -0.5 to -1.0 log2 at *every* timepoint while the mutants sit near 0
   (see `notebooks/03_clustering/diaPASEF_WT_centroid_transfer.ipynb` section 5). That is a
   loading/normalisation offset, not biology, and left in place it makes every mutant site land
   in a different (less negative) WT cluster. `add_centered_fc_columns` removes it.

3. **Switching has a non-zero null.** Two biological replicates of the *same* genotype switch at
   some rate, and so do two halves of the *same* replicates. `replicate_split_profiles` builds
   the second null; the first is just two columns of the same table (BRAFS151A1 / BRAFS151A2).
   A mutant switching rate means nothing until it is read against them.

Nothing here writes to `Experiment/`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from src.column_spec import ColumnSpec


# ════════════════════════════════════════════════════════════════════════════
# Prior knowledge — EGF / EGFR signalling
# ════════════════════════════════════════════════════════════════════════════

EGFR_PATHWAY_GENES: Dict[str, List[str]] = {
    "Receptor & adaptors": ["EGFR", "ERBB2", "ERBB3", "ERBB4", "GRB2", "SHC1", "SHC3",
                            "GAB1", "GAB2", "PTPN11", "CBL", "CBLB", "SOS1", "SOS2",
                            "EPS8", "EPS15", "EPS15L1", "SHB", "CRK", "CRKL", "NCK1",
                            "NCK2", "PLCG1", "STAM", "STAM2", "HGS", "SH3KBP1",
                            "ERRFI1", "SPRY1", "SPRY2", "SPRY4", "SPRED1", "SPRED2"],
    "RAS-RAF-MEK-ERK": ["HRAS", "KRAS", "NRAS", "RAF1", "BRAF", "ARAF", "MAP2K1",
                        "MAP2K2", "MAPK1", "MAPK3", "SHOC2", "KSR1", "KSR2", "RASA1",
                        "RASA2", "NF1", "RASAL2", "IQGAP1", "PEBP1", "DUSP1", "DUSP4",
                        "DUSP5", "DUSP6", "PPP1CA", "PPP2R1A"],
    "ERK effectors & TFs": ["RPS6KA1", "RPS6KA2", "RPS6KA3", "RPS6KA4", "MKNK1", "MKNK2",
                            "ELK1", "ELK4", "ERF", "FOS", "FOSL1", "JUN", "JUNB", "JUND",
                            "MYC", "ETV3", "ETV6", "EIF4EBP1", "RPS6", "MAPKAPK2",
                            "CREB1", "ATF1", "ETS1", "ETS2", "SRF", "BAD"],
    "PI3K-AKT-mTOR": ["PIK3R1", "PIK3R2", "PIK3CA", "AKT1", "AKT2", "AKT1S1", "TSC1",
                      "TSC2", "MTOR", "RPTOR", "RICTOR", "GSK3A", "GSK3B", "RPS6KB1",
                      "IRS1", "IRS2", "FOXO1", "FOXO3", "PDPK1", "PTEN", "INPP5D"],
}

# The residues that were mutated to alanine, one per edited cell line. Used as positive
# controls: the edited site itself should behave differently in its own cell line.
EDITED_SITES: Dict[str, Tuple[str, str]] = {
    "EGFRT693A": ("EGFR", "T693"),
    "BRAFS151A1": ("BRAF", "S151"),
    "BRAFS151A2": ("BRAF", "S151"),
    "SOS1S1178A": ("SOS1", "S1178"),
    "SHOC2T71A": ("SHOC2", "T71"),
    "GAB1Y259A": ("GAB1", "Y259"),
    "RPS6KA3S375A": ("RPS6KA3", "S375"),
}


def residue_label(peptide_index: str,) -> str:
    """
    Pull the residue field out of a FragPipe `peptide_index`, for use as a plot label.

    `P15056_147_151_1_1_S151` -> `S151`. Keys of sites that were not localized end in the
    modification counts instead of a residue string (`Q9Y618_1595_1611_1_0`); those fall back to
    the peptide's start-end range so the label still identifies the row.

    Args:
        peptide_index: the `{protein}_{start}_{end}_{n_mods}_{n_sty}_{positions}` key.

    Returns:
        A short residue label such as "S151", "S565T569" or "1595-1611".
    """
    parts = str(peptide_index,).split("_",)
    if parts and parts[-1][:1] in ("S", "T", "Y",):
        return parts[-1]
    return f"{parts[1]}-{parts[2]}" if len(parts,) > 2 else str(peptide_index,)


def pathway_gene_lookup(pathway: Optional[Dict[str, List[str]]] = None,) -> Dict[str, str]:
    """
    Invert a {family: [gene, ...]} mapping into {gene: family}.

    Args:
        pathway: family -> gene-list mapping. Defaults to `EGFR_PATHWAY_GENES`.

    Returns:
        dict mapping every gene symbol to the name of the family it was listed under.
        A gene listed in two families keeps the first one.
    """
    pathway = EGFR_PATHWAY_GENES if pathway is None else pathway
    lookup: Dict[str, str] = {}
    for family, genes in pathway.items():
        for gene in genes:
            lookup.setdefault(gene, family,)
    return lookup


# ════════════════════════════════════════════════════════════════════════════
# Profile matrices and the per-cell-line offset
# ════════════════════════════════════════════════════════════════════════════

def ordered_profile_columns(df: pd.DataFrame,
                            cell_line: str,
                            data_type: str,
                            conditions: Sequence[str],
                            timepoint_order: Sequence[str],) -> List[str]:
    """
    Select one cell line's data columns with `ColumnSpec` and put them in a fixed time order.

    `ColumnSpec.select` returns columns in DataFrame order, which is only the biological time
    order by convention. Every cell line here must be reshaped into the *same* axis, so the
    order is imposed explicitly instead of trusted.

    Args:
        df: table carrying `{CellLine}_{DataType}_{Condition}_{TimePoint}` columns.
        cell_line: the cell-line field, matched exactly on the first underscore field.
        data_type: e.g. "log2:FC" or "log2:cFC".
        conditions: condition tokens, e.g. ["_EGF_"].
        timepoint_order: the timepoint labels, in the order they should appear.

    Returns:
        List of column names, `len(conditions) * len(timepoint_order)` long, ordered
        condition-major then timepoint.

    Raises:
        KeyError: if a requested (condition, timepoint) column is missing.
    """
    available = set(ColumnSpec.select(df,
                                      cell_lines=[cell_line],
                                      data_type=data_type,
                                      conditions=list(conditions,),
                                      exclude_replicate_cols=True,),)
    ordered: List[str] = []
    for condition in conditions:
        token = condition.strip("_",)
        for timepoint in timepoint_order:
            col = f"{cell_line}_{data_type}_{token}_{timepoint}"
            if col not in available:
                raise KeyError(f"missing column {col!r} for cell line {cell_line!r}",)
            ordered.append(col,)
    return ordered


def profile_matrices(df: pd.DataFrame,
                     cell_lines: Sequence[str],
                     data_type: str,
                     conditions: Sequence[str],
                     timepoint_order: Sequence[str],) -> Dict[str, np.ndarray]:
    """
    Build one (n_sites, n_features) profile matrix per cell line, all on the same axis.

    Args:
        df: table carrying the data columns; rows are sites, in the order they will be used.
        cell_lines: cell lines to extract.
        data_type: e.g. "log2:FC".
        conditions: condition tokens, e.g. ["_EGF_"].
        timepoint_order: the timepoint labels in plotting/clustering order.

    Returns:
        dict {cell_line: array of shape (len(df), len(conditions) * len(timepoint_order))}.
    """
    matrices: Dict[str, np.ndarray] = {}
    for cell_line in cell_lines:
        cols = ordered_profile_columns(df,
                                       cell_line=cell_line,
                                       data_type=data_type,
                                       conditions=conditions,
                                       timepoint_order=timepoint_order,)
        matrices[cell_line] = df[cols].to_numpy(dtype=float,)
    return matrices


def timepoint_offsets(df: pd.DataFrame,
                      cell_lines: Sequence[str],
                      data_type: str,
                      conditions: Sequence[str],
                      timepoint_order: Sequence[str],
                      statistic: str = "median",) -> pd.DataFrame:
    """
    Summarise each cell line's fold change across *all* sites, per timepoint.

    This is the diagnostic for problem 2 in the module docstring. Under the standard
    normalisation assumption — most sites do not move in the same direction at the same
    timepoint — every entry here should be near 0. A whole row sitting at -0.8 log2 is a
    loading/normalisation offset of that cell line's runs, and it is inherited by every one
    of its fold changes.

    Args:
        df: table carrying the data columns.
        cell_lines: cell lines to summarise.
        data_type: e.g. "log2:FC".
        conditions: condition tokens, e.g. ["_EGF_"].
        timepoint_order: timepoint labels in order.
        statistic: "median" (default) or "mean".

    Returns:
        DataFrame indexed by cell line, one column per (condition, timepoint) feature.
    """
    matrices = profile_matrices(df,
                                cell_lines=cell_lines,
                                data_type=data_type,
                                conditions=conditions,
                                timepoint_order=timepoint_order,)
    reducer = np.nanmedian if statistic == "median" else np.nanmean
    labels = [f"{c.strip('_')}_{t}" for c in conditions for t in timepoint_order]
    rows = {cl: reducer(X, axis=0,) for cl, X in matrices.items()}
    return pd.DataFrame(rows, index=labels,).T


def add_centered_fc_columns(df: pd.DataFrame,
                            cell_lines: Sequence[str],
                            conditions: Sequence[str],
                            timepoint_order: Sequence[str],
                            source_data_type: str = "log2:FC",
                            target_data_type: str = "log2:cFC",
                            statistic: str = "median",) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Write per-cell-line, per-timepoint median-centred fold changes as new data columns.

    For every cell line the across-site median (or mean) of each timepoint is subtracted from
    that timepoint, independently per cell line. This is exactly
    `noise_aware_clustering.center_timepoint_medians`, applied per cell line and written back
    into the table under a new `DataType` so that `ColumnSpec.select`, the clustering functions
    and the plotting functions all keep working unchanged.

    Within one cell line the operation is a constant translation, so it cannot change that
    cell line's own k-means partition. What it *does* change — and the reason it is needed here
    — is the comparison **between** cell lines: it puts every line's profile distribution on the
    same origin before any of them is matched to the reference centroids.

    ⚠ It cannot distinguish a loading difference from a genuine global change in
    phosphorylation. If a treatment really did dephosphorylate most of the proteome, this
    removes that signal. Report it as an assumption, not as a correction.

    Args:
        df: table carrying `{cell_line}_{source_data_type}_{condition}_{timepoint}` columns.
        cell_lines: cell lines to centre (each gets its own offsets).
        conditions: condition tokens, e.g. ["_EGF_"].
        timepoint_order: the timepoint labels to write, in order. `full` is normally left out:
            it is not a response and is not clustered.
        source_data_type: data type read, default "log2:FC".
        target_data_type: data type written, default "log2:cFC".
        statistic: "median" (default) or "mean" — the centre that is removed.

    Returns:
        (df_out, offsets) where `df_out` is a copy of `df` with the new columns appended and
        `offsets` is the DataFrame of subtracted values (cell lines x features), i.e. exactly
        what `timepoint_offsets` reports for the source data type.
    """
    offsets = timepoint_offsets(df,
                                cell_lines=cell_lines,
                                data_type=source_data_type,
                                conditions=conditions,
                                timepoint_order=timepoint_order,
                                statistic=statistic,)
    new_blocks: Dict[str, np.ndarray] = {}
    for cell_line in cell_lines:
        cols = ordered_profile_columns(df,
                                       cell_line=cell_line,
                                       data_type=source_data_type,
                                       conditions=conditions,
                                       timepoint_order=timepoint_order,)
        values = df[cols].to_numpy(dtype=float,) - offsets.loc[cell_line].to_numpy(dtype=float,)
        for i, condition in enumerate(conditions,):
            token = condition.strip("_",)
            for j, timepoint in enumerate(timepoint_order,):
                new_blocks[f"{cell_line}_{target_data_type}_{token}_{timepoint}"] = \
                    values[:, i * len(timepoint_order,) + j]
    df_out = pd.concat([df, pd.DataFrame(new_blocks, index=df.index,)], axis=1,)
    return df_out, offsets


# ════════════════════════════════════════════════════════════════════════════
# Centroid assignment
# ════════════════════════════════════════════════════════════════════════════

def flatten_centroids(centroids: np.ndarray,) -> np.ndarray:
    """
    Flatten tslearn cluster centres into a plain (k, n_features) matrix.

    `TimeSeriesKMeans.cluster_centers_` is (k, sz, d). The project's `reshape_df` hands tslearn
    a (n, dimensions, length) array, so `sz`/`d` are whichever way round that call put them —
    irrelevant for a Euclidean metric, but the flattened order must match the order the profile
    matrix was built in, which it does because both come from the same column list.

    Args:
        centroids: array of shape (k, sz, d) or already (k, n_features).

    Returns:
        (k, n_features) float array.
    """
    centroids = np.asarray(centroids, dtype=float,)
    if centroids.ndim == 2:
        return centroids
    return centroids.reshape(centroids.shape[0], -1,)


def assign_to_centroids(X: np.ndarray,
                        centroids: np.ndarray,) -> pd.DataFrame:
    """
    Assign every profile to its nearest centroid and record how close the decision was.

    Args:
        X: (n_sites, n_features) profile matrix.
        centroids: (k, n_features) or (k, sz, d) centroid matrix.

    Returns:
        DataFrame with one row per site and the columns:
          `label`      — index of the nearest centroid,
          `distance`   — Euclidean distance to it,
          `runner_up`  — index of the second nearest centroid,
          `margin`     — distance(runner-up) - distance(nearest). Small margin = the site sits
                         between two centroids and its label is a coin flip,
          `rel_margin` — margin / distance(nearest), the scale-free version.
    """
    X = np.asarray(X, dtype=float,)
    C = flatten_centroids(centroids,)
    distances = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2,)
    order = np.argsort(distances, axis=1,)
    rows = np.arange(len(X,),)
    nearest = order[:, 0]
    runner_up = order[:, 1]
    d_near = distances[rows, nearest]
    d_next = distances[rows, runner_up]
    return pd.DataFrame({"label": nearest,
                         "distance": d_near,
                         "runner_up": runner_up,
                         "margin": d_next - d_near,
                         "rel_margin": (d_next - d_near) / np.where(d_near > 0, d_near, np.nan,),},)


def order_clusters_by_amplitude(centroids: np.ndarray,
                                key: str = "mean",) -> Dict[int, int]:
    """
    Relabel clusters so that the label order is interpretable.

    k-means labels are arbitrary. Sorting them by the centroid's overall level turns a flow
    heatmap from an unreadable permutation into a picture: moving above the diagonal means
    moving to a *higher* (more up-regulated) cluster, below it to a lower one.

    Args:
        centroids: (k, n_features) or (k, sz, d) centroid matrix.
        key: "mean" — sort by the centroid's mean value across features (default);
             "peak" — sort by its signed value of largest absolute size.

    Returns:
        dict {old_label: new_label}, new labels 0..k-1 ascending in the chosen statistic.
    """
    C = flatten_centroids(centroids,)
    if key == "mean":
        stat = C.mean(axis=1,)
    elif key == "peak":
        stat = C[np.arange(len(C,),), np.argmax(np.abs(C,), axis=1,)]
    else:
        raise ValueError(f"key must be 'mean' or 'peak', got {key!r}",)
    return {int(old): int(new) for new, old in enumerate(np.argsort(stat,),)}


def relabel(labels: np.ndarray,
            mapping: Dict[int, int],) -> np.ndarray:
    """
    Apply an {old_label: new_label} mapping to a label vector.

    Args:
        labels: integer label array.
        mapping: dict produced by `order_clusters_by_amplitude`.

    Returns:
        Integer array of the same shape, with labels replaced.
    """
    labels = np.asarray(labels,)
    out = np.empty_like(labels,)
    for old, new in mapping.items():
        out[labels == old] = new
    return out


# ════════════════════════════════════════════════════════════════════════════
# Switching, and the nulls it has to be read against
# ════════════════════════════════════════════════════════════════════════════

def switching_rate(reference_labels: np.ndarray,
                   query_labels: np.ndarray,
                   subset: Optional[np.ndarray] = None,) -> float:
    """
    Fraction of sites whose cluster label differs between two label vectors.

    Args:
        reference_labels: labels of the reference cell line (or split).
        query_labels: labels of the cell line being compared.
        subset: optional boolean mask restricting the sites counted.

    Returns:
        Fraction in [0, 1]. NaN if the subset is empty.
    """
    a = np.asarray(reference_labels,)
    b = np.asarray(query_labels,)
    if subset is not None:
        a, b = a[subset], b[subset]
    if len(a,) == 0:
        return float("nan",)
    return float(np.mean(a != b,),)


def switching_table(labels: Dict[str, np.ndarray],
                    reference: str,
                    subsets: Optional[Dict[str, np.ndarray]] = None,
                    null_pairs: Optional[Dict[str, Tuple[str, str]]] = None,) -> pd.DataFrame:
    """
    Switching rate of every cell line against the reference, plus any null pairs.

    Args:
        labels: {cell_line: label array}, all on the same site order.
        reference: key in `labels` used as the reference (normally "WT").
        subsets: optional {name: boolean mask} — one extra column per named subset of sites,
            e.g. {"responsive": ffdr < 0.05}.
        null_pairs: optional {name: (key_a, key_b)} of comparisons that carry no genotype
            difference, e.g. {"NULL BRAF1 vs BRAF2": ("BRAFS151A1", "BRAFS151A2")}. They are
            appended as rows with `is_null = True`.

    Returns:
        DataFrame indexed by comparison name with columns `n_sites`, `switch_all`, one
        `switch_{subset}` per subset, and `is_null`.
    """
    subsets = {} if subsets is None else subsets
    null_pairs = {} if null_pairs is None else null_pairs
    n_sites = len(labels[reference],)

    records = []
    comparisons: List[Tuple[str, np.ndarray, np.ndarray, bool]] = []
    for cell_line, lab in labels.items():
        if cell_line == reference:
            continue
        comparisons.append((cell_line, labels[reference], lab, False,),)
    for name, (a, b,) in null_pairs.items():
        comparisons.append((name, labels[a], labels[b], True,),)

    for name, a, b, is_null in comparisons:
        row = {"comparison": name,
               "n_sites": n_sites,
               "switch_all": switching_rate(a, b,),
               "is_null": is_null,}
        for subset_name, mask in subsets.items():
            row[f"switch_{subset_name}"] = switching_rate(a, b, subset=mask,)
            row[f"n_{subset_name}"] = int(np.sum(mask,),)
        records.append(row,)
    return pd.DataFrame(records,).set_index("comparison",)


def switching_vs_margin(labels: Dict[str, np.ndarray],
                        margins: Dict[str, np.ndarray],
                        reference: str,
                        thresholds: Sequence[float],
                        null_pairs: Optional[Dict[str, Tuple[str, str]]] = None,) -> pd.DataFrame:
    """
    Switching rate restricted to sites whose labels are confidently assigned on *both* sides.

    A site that sits halfway between two centroids will switch for free, so the interesting
    question is whether switching survives when both the reference and the query assignment
    are unambiguous. If the curve of a mutant never separates from the null curve, the switches
    are label noise at every confidence level.

    Args:
        labels: {cell_line: label array}.
        margins: {cell_line: assignment-margin array} from `assign_to_centroids`.
        reference: key used as the reference.
        thresholds: margin cut-offs to scan; both sides must exceed the cut-off.
        null_pairs: as in `switching_table`.

    Returns:
        Long-format DataFrame with columns `comparison`, `threshold`, `n_sites`,
        `switch_rate`, `is_null`.
    """
    null_pairs = {} if null_pairs is None else null_pairs
    comparisons: List[Tuple[str, str, str, bool]] = []
    for cell_line in labels:
        if cell_line != reference:
            comparisons.append((cell_line, reference, cell_line, False,),)
    for name, (a, b,) in null_pairs.items():
        comparisons.append((name, a, b, True,),)

    records = []
    for name, key_a, key_b, is_null in comparisons:
        for threshold in thresholds:
            keep = (margins[key_a] >= threshold) & (margins[key_b] >= threshold)
            records.append({"comparison": name,
                            "threshold": threshold,
                            "n_sites": int(keep.sum(),),
                            "switch_rate": switching_rate(labels[key_a], labels[key_b],
                                                          subset=keep,),
                            "is_null": is_null,},)
    return pd.DataFrame(records,)


def cluster_flow_matrix(reference_labels: np.ndarray,
                        query_labels: np.ndarray,
                        n_clusters: int,
                        normalize: str = "row",) -> pd.DataFrame:
    """
    Cross-tabulate reference cluster against query cluster.

    Args:
        reference_labels: labels in the reference cell line (rows).
        query_labels: labels in the query cell line (columns).
        n_clusters: k, so empty clusters still get a row/column.
        normalize: "row" (each reference cluster sums to 1, default), "none" (raw counts)
            or "all" (whole matrix sums to 1).

    Returns:
        DataFrame (k x k), index "WT cluster", columns "query cluster".
    """
    matrix = np.zeros((n_clusters, n_clusters,), dtype=float,)
    np.add.at(matrix, (np.asarray(reference_labels,), np.asarray(query_labels,),), 1.0,)
    if normalize == "row":
        totals = matrix.sum(axis=1, keepdims=True,)
        matrix = np.divide(matrix, totals, out=np.zeros_like(matrix,), where=totals > 0,)
    elif normalize == "all":
        matrix = matrix / matrix.sum() if matrix.sum() else matrix
    elif normalize != "none":
        raise ValueError(f"normalize must be 'row', 'all' or 'none', got {normalize!r}",)
    return pd.DataFrame(matrix,
                        index=pd.Index(range(n_clusters,), name="reference cluster",),
                        columns=pd.Index(range(n_clusters,), name="query cluster",),)


def replicate_split_profiles(df: pd.DataFrame,
                             cell_line: str,
                             condition: str,
                             timepoint_order: Sequence[str],
                             replicates: Sequence[str],
                             baseline: str = "starve",
                             data_type: str = "raw:abs",
                             missing_value: float = 0.0,) -> np.ndarray:
    """
    Rebuild a `log2:FC` profile from a chosen subset of replicates.

    This is how the measurement-noise null is generated: compute the profile from replicates
    {r1, r2} and again from {r3}, assign both to the same centroids, and count how often the
    label changes. Nothing biological differs between the two halves, so whatever switching
    they produce is the floor for every mutant comparison.

    The arithmetic reproduces the pipeline exactly — mean of log2 intensities at the timepoint
    minus mean of log2 intensities at the baseline — which was verified against the stored
    `log2:FC` columns to 7e-15.

    Args:
        df: table carrying the replicate-level `{cell_line}_{data_type}_{cond}_{tp}_{rep}` columns.
        cell_line: cell line to rebuild.
        condition: condition token, e.g. "_EGF_".
        timepoint_order: timepoints of the profile, in order. `starve` may be included; it comes
            out identically 0.
        replicates: replicate suffixes to average, e.g. ["r1", "r2"].
        baseline: the timepoint the fold change is taken against, default "starve".
        data_type: the replicate-level data type, default "raw:abs" (linear intensities).
        missing_value: value that encodes "not detected" in the raw columns, default 0.0.
            Both this and NaN are treated as missing.

    Returns:
        (n_sites, len(timepoint_order)) array of log2 fold changes. Sites with no usable
        replicate at a timepoint carry NaN there.
    """
    token = condition.strip("_",)

    def _log2_mean(timepoint: str,) -> np.ndarray:
        cols = [f"{cell_line}_{data_type}_{token}_{timepoint}_{rep}" for rep in replicates]
        values = df[cols].to_numpy(dtype=float,)
        values = np.where(np.isclose(values, missing_value,), np.nan, values,)
        values = np.where(values > 0, values, np.nan,)
        with np.errstate(invalid="ignore", divide="ignore",):
            return np.nanmean(np.log2(values,), axis=1,)

    with np.errstate(invalid="ignore",):
        base = _log2_mean(baseline,)
        return np.column_stack([_log2_mean(t,) - base for t in timepoint_order],)


# ════════════════════════════════════════════════════════════════════════════
# Who switches — annotation and enrichment
# ════════════════════════════════════════════════════════════════════════════

def switch_annotation_table(df: pd.DataFrame,
                            labels: Dict[str, np.ndarray],
                            margins: Dict[str, np.ndarray],
                            reference: str,
                            site_cols: Sequence[str] = ("site", "protein_name",
                                                        "peptide_index",),) -> pd.DataFrame:
    """
    One row per site: its reference cluster, every cell line's cluster, and how many switched.

    Args:
        df: the clustered table (row order must match the label arrays).
        labels: {cell_line: label array}.
        margins: {cell_line: margin array}.
        reference: key used as the reference.
        site_cols: metadata columns copied into the output.

    Returns:
        DataFrame with the metadata columns, `cluster_{cell_line}` and `margin_{cell_line}`
        for every cell line, `switched_{cell_line}` booleans for the non-reference lines, and
        `n_switched` — in how many cell lines the site left its reference cluster.
    """
    out = df[[c for c in site_cols if c in df.columns]].copy()
    for cell_line, lab in labels.items():
        out[f"cluster_{cell_line}"] = lab
        out[f"margin_{cell_line}"] = margins[cell_line]
    switched_cols = []
    for cell_line, lab in labels.items():
        if cell_line == reference:
            continue
        col = f"switched_{cell_line}"
        out[col] = lab != labels[reference]
        switched_cols.append(col,)
    out["n_switched"] = out[switched_cols].sum(axis=1,)
    return out


def switch_enrichment(switched: np.ndarray,
                      group: np.ndarray,
                      group_name: str = "group",) -> Dict[str, float]:
    """
    Fisher's exact test for "do the sites in this group switch more often than the rest?".

    Args:
        switched: boolean array, True where the site changed cluster.
        group: boolean array, True where the site belongs to the group of interest
            (e.g. an EGFR-pathway protein).
        group_name: label carried through into the result.

    Returns:
        dict with `group`, `n_group`, `n_group_switched`, `frac_group`, `frac_background`,
        `odds_ratio`, `log2_enrichment` and `pvalue`. An empty group gives NaNs.
    """
    switched = np.asarray(switched, dtype=bool,)
    group = np.asarray(group, dtype=bool,)
    a = int(np.sum(switched & group,),)
    b = int(np.sum(~switched & group,),)
    c = int(np.sum(switched & ~group,),)
    d = int(np.sum(~switched & ~group,),)
    if (a + b) == 0 or (c + d) == 0:
        return {"group": group_name, "n_group": a + b, "n_group_switched": a,
                "frac_group": float("nan",), "frac_background": float("nan",),
                "odds_ratio": float("nan",), "log2_enrichment": float("nan",),
                "pvalue": float("nan",),}
    odds_ratio, pvalue = fisher_exact([[a, b], [c, d]],)
    frac_group = a / (a + b)
    frac_background = c / (c + d)
    with np.errstate(divide="ignore", invalid="ignore",):
        log2_enrichment = float(np.log2(frac_group / frac_background,),) \
            if frac_background > 0 else float("nan",)
    return {"group": group_name, "n_group": a + b, "n_group_switched": a,
            "frac_group": frac_group, "frac_background": frac_background,
            "odds_ratio": float(odds_ratio,), "log2_enrichment": log2_enrichment,
            "pvalue": float(pvalue,),}


def profile_distance(reference: np.ndarray,
                     query: np.ndarray,) -> np.ndarray:
    """
    Per-site Euclidean distance between two profile matrices.

    The continuous companion to the switching rate: it does not depend on where the cluster
    boundaries happen to fall, so a mutant can be "close to WT everywhere" while still
    switching labels on half the sites.

    Args:
        reference: (n_sites, n_features) reference profiles.
        query: (n_sites, n_features) profiles to compare.

    Returns:
        (n_sites,) array of distances; NaN where either profile is incomplete.
    """
    return np.linalg.norm(np.asarray(query, dtype=float,) - np.asarray(reference, dtype=float,),
                          axis=1,)

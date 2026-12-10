"""
QC functions for phosphoproteomics datasets.

Sections follow the priority order in notebooks/02_qc/General_QC.ipynb:
  1. Raw data / peptide detection quality
  2. Quantification quality (sample-level)
  3. Normalization QC
  4. Comparing datasets (Venn diagrams, overlap statistics)
  5. Differential statistics (limma results)
  6. Temporal-profile correlation between cell lines / datasets

All functions accept DataFrames that follow the project naming convention:
    {CellLine}_{DataType}:{subtype}_{Condition}_{Timepoint}_{Replicate}
e.g.  WT_raw:abs_EGF_full_r1,  WT_log2:FC_EGF_2,  WT_raw:cv_EGF_10

Column selection is handled by ColumnSpec from src/column_spec.py.
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from matplotlib_venn import venn2, venn3
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.column_spec import ColumnSpec

# Replicate-suffix pattern (e.g. _r1, _r2)
_REP_RE = re.compile(r"_r\d+$")


def _is_replicate_col(col: str) -> bool:
    return bool(_REP_RE.search(col))


##############################################################################
# Section 1: Raw Data / Peptide Detection Quality
##############################################################################

def missing_values_per_sample(df,
                              cell_lines=None,
                              conditions=None,
                              data_type="raw:abs",
                              missing_threshold=0.30,
                              figsize=None,
                              title="Missing values per sample",
                              ax=None,
                              ):
    """
    Bar chart of percentage missing (zero or NaN) values per replicate sample.

    A dashed red line marks `missing_threshold` (fraction, default 0.30 = 30 %).
    Samples above the threshold may need to be flagged or dropped.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_"].
        data_type: data-type string to select per-replicate columns, default "raw:abs".
        missing_threshold: fraction (0–1) drawn as a warning line.
        figsize: (width, height); auto-sized if None.
        title: figure title.
        ax: optional existing Axes; a new figure is created if None.

    Returns:
        fig, ax
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)] # Double checking the columns are from replicates
    if not cols:
        raise ValueError(
            f"No replicate columns found for cell_lines={cell_lines}, conditions={conditions}, data_type={data_type!r}"
        )

    pct_missing = (df[cols].apply(lambda s: (s.isna() | (s == 0)).sum()) / len(df) * 100) # Percentage missing values per column

    if figsize is None:
        figsize = (max(8, len(cols) * 0.5), 5)
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.bar(range(len(cols)), pct_missing.values, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.axhline(missing_threshold * 100, color="crimson", linestyle="--", linewidth=1.2, label=f"Threshold {missing_threshold * 100:.0f}%")
    ax.legend(fontsize=8)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([re.sub(r"_(?:raw|log2):[a-z]+_", "\n", c) for c in cols], rotation=90, fontsize=7 )
    ax.set_ylabel("% missing // zero values")
    ax.set_xlabel("Sample")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    if create_fig:
        fig.tight_layout()
    return fig, ax


def missingness_heatmap(df,
                        cell_lines,
                        condition="_EGF_",
                        data_type="raw:abs",
                        missing_value=0.0,
                        annotate=True,
                        cmap="Reds",
                        vmax=100.0,
                        figsize=None,
                        title="Missing values per run (% of sites)",
                        ax=None,
                        ):
    """
    Heatmap of the percentage of missing sites in every run: cell lines x (timepoint, replicate).

    Rows are the cell lines in the order given. Columns are grouped by timepoint in experimental
    order (full, starve, then the timepoints numerically) and, within a timepoint, by replicate;
    thin vertical lines separate the timepoints, whose labels are written above the columns.
    A value counts as missing when it is NaN or equal to `missing_value`. A run that does not
    exist for a cell line (e.g. MIX outside starve) is drawn grey; a run that exists but is
    empty (an excluded run) is 100% missing.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: exact cell-line fields to show, in row order (e.g. the 8 lines plus "MIX").
        condition: condition token, with or without underscores (default "_EGF_").
        data_type: data type of the per-replicate columns (default "raw:abs").
        missing_value: value treated as undetected (default 0.0); NaN is always missing.
        annotate: write the percentage in every cell (default True).
        cmap: matplotlib colormap name (default "Reds": white = complete, dark = missing).
            A diverging map such as "bwr" with vmax=100 gives blue = 0%, white = 50%, red = 100%.
            Annotation text is black or white depending on the luminance of each cell.
        vmax: upper end of the colour scale in % (default 100); lower it to see small
            differences between good runs.
        figsize: (width, height); auto-sized if None.
        title: figure title.
        ax: optional existing Axes.

    Returns:
        (fig, ax, table): table is a DataFrame of % missing, rows = cell lines, columns =
        MultiIndex (timepoint, replicate); NaN where the run does not exist.
    """
    condition = condition.strip("_",)
    cols = ColumnSpec.select(df,
                             cell_lines=list(cell_lines),
                             data_type=data_type,
                             conditions=[f"_{condition}_"],)
    runs = {}
    for col in cols:
        parts = col.split("_",)
        if len(parts,) == 5 and parts[0] in cell_lines and parts[2] == condition and _is_replicate_col(col):
            runs[(parts[0], parts[3], parts[4],)] = col
    if not runs:
        raise ValueError(f"No replicate columns for {cell_lines} / {condition} / {data_type!r}.")

    timepoints = _order_timepoints([tp for _, tp, _ in runs],)
    replicates = sorted({rep for _, _, rep in runs}, key=lambda r: int(r.lstrip("r",)),)
    columns = pd.MultiIndex.from_tuples([(tp, rep,) for tp in timepoints for rep in replicates
                                         if any((cl, tp, rep,) in runs for cl in cell_lines)],
                                        names=["timepoint", "replicate"],)
    table = pd.DataFrame(np.nan, index=list(cell_lines), columns=columns,)
    for (cl, tp, rep), col in runs.items():
        values = df[col]
        table.loc[cl, (tp, rep,)] = 100.0 * float((values.isna() | (values == missing_value)).mean())

    n_rows, n_cols = table.shape
    if figsize is None:
        figsize = (max(8, 0.42 * n_cols + 2), max(2.5, 0.45 * n_rows + 1.5))
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize,)
    else:
        fig = ax.get_figure()

    colormap = plt.get_cmap(cmap,).copy()
    colormap.set_bad("lightgrey",)
    image = ax.imshow(np.ma.masked_invalid(table.to_numpy(dtype=float,),), aspect="auto",
                      cmap=colormap, vmin=0, vmax=vmax, interpolation="nearest",)
    if annotate:
        for i in range(n_rows):
            for j in range(n_cols):
                value = table.iat[i, j]
                if np.isfinite(value):
                    # text colour from the luminance of the cell colour, so it stays readable
                    # with any colormap (dark at both ends of a diverging map such as "bwr")
                    red, green, blue, _ = colormap(image.norm(value,),)
                    dark = (0.299 * red + 0.587 * green + 0.114 * blue) < 0.5
                    ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if dark else "black",)

    ax.set_yticks(range(n_rows,))
    ax.set_yticklabels(table.index,)
    ax.set_xticks(range(n_cols,))
    ax.set_xticklabels([rep for _, rep in table.columns], fontsize=7,)
    tp_of_col = [tp for tp, _ in table.columns]
    group_starts = [j for j in range(n_cols) if j == 0 or tp_of_col[j] != tp_of_col[j - 1]]
    for j in group_starts[1:]:
        ax.axvline(j - 0.5, color="black", lw=1.2,)
    for k, start in enumerate(group_starts):
        end = group_starts[k + 1] if k + 1 < len(group_starts) else n_cols
        ax.text((start + end - 1) / 2, -0.75, tp_of_col[start], ha="center", va="bottom",
                fontsize=9, weight="bold",)
    ax.set_xlabel("replicate (grouped by timepoint)")
    ax.set_title(title, pad=22,)
    fig.colorbar(image, ax=ax, label="% sites missing", fraction=0.03, pad=0.01,)

    if create_fig:
        fig.tight_layout()
    return fig, ax, table


def peptide_count_per_sample(df,
                             cell_lines=None,
                             conditions=None,
                             data_type="raw:abs",
                             missing_value=0.0,
                             figsize=None,
                             title="Detected peptides per sample",
                             ax=None,
                             ):
    """
    Bar chart of detected (non-missing) peptides per replicate sample.

    Large drops in one replicate compared to the others suggest a technical
    problem (bad injection, failed enrichment, etc.).

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        data_type: default "raw:abs".
        missing_value: value treated as undetected (default 0.0); NaN is always missing.
        figsize: (width, height).
        title: figure title.
        ax: optional Axes.

    Returns:
        fig, ax
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError("No replicate columns found.")

    # A site is detected only if it is neither NaN nor the missing sentinel (default 0.0).
    # Handles both NaN-based and 0-based missing encodings, matching replicate_detection_map.
    counts = (df[cols].notna() & (df[cols] != missing_value)).sum()

    if figsize is None:
        figsize = (max(8, len(cols) * 0.5), 5)
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.bar(range(len(cols)), counts.values, color="teal", edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([re.sub(r"_(?:raw|log2):[a-z]+_", "\n", c) for c in cols], rotation=90, fontsize=7 )
    ax.set_ylabel("Number of detected peptides")
    ax.set_xlabel("Sample")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    if create_fig:
        fig.tight_layout()
    return fig, ax


def nreps_distribution(df,
                       nreps_col="n:reps",
                       figsize=(6, 4),
                       title="Replicate count distribution",
                       ax=None,
                       ):
    """
    Bar chart of the n:reps column — how many peptides were detected in 1, 2, 3… replicates.

    Peptides detected in only 1 replicate carry much less confidence.

    Args:
        df: DataFrame with an 'n:reps' column (or similar).
        nreps_col: name of the replicate-count column, default 'n:reps'.
        figsize: (width, height).
        title: figure title.
        ax: optional Axes.

    Returns:
        fig, ax
    """
    if nreps_col not in df.columns:
        raise ValueError(f"Column '{nreps_col}' not found in DataFrame.")

    counts = df[nreps_col].value_counts().sort_index()

    n_total = counts.sum()
    print(f"Replicate detection summary ({n_total} sites):")
    for n_rep, n_sites in counts.items():
        print(f"  {n_rep} replicate{'s' if n_rep > 1 else ' '}: {n_sites / n_total * 100:.1f}%")

    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.bar(counts.index.astype(str), counts.values, color="mediumpurple", edgecolor="white")
    ax.set_xlabel("Number of replicates detected")
    ax.set_ylabel("Number of peptides")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    if create_fig:
        fig.tight_layout()
    return fig, ax


def localization_completeness(df,
                              numphos_col="NumPhos",
                              localized_col="LocalizedNumPhos",
                              nreps_col="n:reps",
                              figsize=(12, 4.5),
                              title="Phosphosite localization completeness",
                              axes=None,
                              ):
    """
    How many phospho-peptides had *every* phosphorylation localized, and how that splits by
    replicate count.

    A peptide is fully localized when `NumPhos == LocalizedNumPhos`: the search engine both
    detected n phosphorylations and could assign all n to specific S/T/Y residues. Everything
    else is incomplete, in one of two ways — nothing at all was localized
    (`LocalizedNumPhos == 0`), or some but not all of the detected phosphorylations were
    (`0 < LocalizedNumPhos < NumPhos`), so the site-level identity of that row is partly
    ambiguous. This matters beyond identification quality: `src/kinase_prediction.py` only
    scores single-localized sites, so incompletely localized peptides silently drop out of
    every kinase-based analysis downstream.

    The report is deliberately two-level: the overall split (left panel) says how much of the
    dataset is usable at site level, and the per-replicate-count breakdown (right panel) says
    whether the fully localized peptides are also the well-replicated ones — the two failure
    modes compound, and a peptide that is both ambiguously localized and seen in one replicate
    of four carries almost no usable information.

    Args:
        df: DataFrame carrying the FragPipe-derived localization columns.
        numphos_col: column with the number of phosphorylations detected on the peptide.
        localized_col: column with the number that were confidently localized.
        nreps_col: column with the replicate detection count.
        figsize: (width, height) of the figure.
        title: figure suptitle.
        axes: optional array of two Axes to draw into; created if None.

    Returns:
        Tuple (localization_table, reps_table, fig, axes):
            localization_table: one row per localization category ('all localized',
                'some not localized', 'none localized'), with peptide counts and percentages
                of the dataset.
            reps_table: one row per replicate count, with the number of peptides, how many of
                them were fully localized, and that percentage.
            fig, axes: the figure and its two Axes.

    """
    for col in [numphos_col, localized_col, nreps_col,]:
        if col not in df.columns:
            raise ValueError(f"localization_completeness: column '{col}' not found. Available "
                             f"localization columns: "
                             f"{[c for c in df.columns if 'Phos' in c or 'reps' in c]}")

    n_phos = df[numphos_col]
    n_loc = df[localized_col]

    # Guard against a column pair that cannot mean what the check assumes.
    if (n_loc > n_phos).any():
        n_bad = int((n_loc > n_phos).sum())
        raise ValueError(f"localization_completeness: '{localized_col}' exceeds '{numphos_col}' "
                         f"in {n_bad} rows. More phosphorylations cannot be localized than were "
                         f"detected — check that the two columns were not swapped.")

    fully = (n_phos == n_loc)
    none_loc = (n_loc == 0) & ~fully
    partial = ~fully & ~none_loc

    n_total = len(df)
    n_fully = int(fully.sum())
    n_none = int(none_loc.sum())
    n_partial = int(partial.sum())
    n_incomplete = n_none + n_partial

    print(f"Localization completeness ({n_total} phospho-peptides):")
    print(f"  all phosphosites localized (NumPhos == LocalizedNumPhos) : "
          f"{n_fully} ({100 * n_fully / n_total:.1f}%)")
    print(f"  not all phosphosites localized                           : "
          f"{n_incomplete} ({100 * n_incomplete / n_total:.1f}%)")
    print(f"    no phosphosite localized (LocalizedNumPhos == 0)       : "
          f"{n_none} ({100 * n_none / n_total:.1f}%)")
    print(f"    some phosphorylations could not be localized           : "
          f"{n_partial} ({100 * n_partial / n_total:.1f}%)")

    # --- Table 1: the overall split, exactly as printed above ---
    localization_table = pd.DataFrame({"n_peptides": [n_fully, n_partial, n_none,],},
                                      index=["all localized",
                                             "some not localized",
                                             "none localized",],)
    localization_table["pct_peptides"] = 100 * localization_table["n_peptides"] / n_total
    localization_table.index.name = "localization"

    # --- Table 2: fully localized peptides per replicate count ---
    reps_all = df[nreps_col].value_counts().sort_index()
    reps_fully = df.loc[fully, nreps_col].value_counts().sort_index()
    reps_index = sorted(set(reps_all.index) | set(reps_fully.index),)

    reps_table = pd.DataFrame({"n_peptides": reps_all.reindex(reps_index,).fillna(0,).astype(int,),
                               "n_fully_localized": reps_fully.reindex(reps_index,).fillna(0,).astype(int,),},
                              index=reps_index,)
    reps_table["pct_fully_localized"] = (100 * reps_table["n_fully_localized"]
                                         / reps_table["n_peptides"].replace(0, np.nan,))
    reps_table.index.name = nreps_col

    print(f"\nPeptides with all phosphosites localized, by number of replicates detected:")
    print(reps_table.round(1,).to_string())

    # --- Figure ---
    create_fig = axes is None
    if create_fig:
        fig, axes = plt.subplots(1, 2, figsize=figsize,)
    else:
        axes = np.atleast_1d(axes,)
        fig = axes[0].get_figure()

    # Left panel: one bar for the fully localized peptides, one for the incomplete ones,
    # the latter stacked so the two ways of being incomplete stay visible.
    axes[0].bar(0,
                n_fully,
                color="mediumseagreen",
                edgecolor="white",
                label="all phosphosites localized",)
    axes[0].bar(1,
                n_partial,
                color="lightcoral",
                edgecolor="white",
                label="some phosphorylations not localized",)
    axes[0].bar(1,
                n_none,
                bottom=n_partial,
                color="indianred",
                edgecolor="white",
                label="no phosphosite localized",)
    axes[0].text(0,
                 n_fully,
                 f"{n_fully}\n({100 * n_fully / n_total:.1f}%)",
                 ha="center",
                 va="bottom",
                 fontsize=8,)
    axes[0].text(1,
                 n_incomplete,
                 f"{n_incomplete}\n({100 * n_incomplete / n_total:.1f}%)",
                 ha="center",
                 va="bottom",
                 fontsize=8,)
    axes[0].set_xticks([0, 1,],)
    axes[0].set_xticklabels(["all localized", "not all localized",],)
    axes[0].set_xlim(-0.7, 1.7,)
    axes[0].set_ylim(0, n_total * 1.15,)
    axes[0].set_ylabel("Number of phospho-peptides")
    axes[0].set_title(f"Localization completeness\n({n_total} phospho-peptides)",
                      fontsize=10,)
    axes[0].legend(frameon=False, fontsize=8,)
    axes[0].grid(axis="y", alpha=0.3,)

    # Right panel: the same fully-localized count, split by how many replicates saw the
    # peptide. The faint bar behind is the group total, so the green bar can be read as a
    # fraction rather than only as a count.
    xr = np.arange(len(reps_table),)
    axes[1].bar(xr,
                reps_table["n_peptides"],
                color="lightgrey",
                edgecolor="white",
                label="all peptides",)
    axes[1].bar(xr,
                reps_table["n_fully_localized"],
                color="mediumseagreen",
                edgecolor="white",
                label="all phosphosites localized",)
    for xi, (_, row) in zip(xr, reps_table.iterrows(),):
        axes[1].text(xi,
                     row["n_peptides"],
                     f"{int(row['n_fully_localized'])}\n({row['pct_fully_localized']:.0f}%)",
                     ha="center",
                     va="bottom",
                     fontsize=8,)
    axes[1].set_xticks(xr,)
    axes[1].set_xticklabels(reps_table.index.astype(str,),)
    axes[1].set_ylim(0, reps_table["n_peptides"].max() * 1.2,)
    axes[1].set_xlabel(f"Number of replicates detected ({nreps_col})")
    axes[1].set_ylabel("Number of phospho-peptides")
    axes[1].set_title("Fully localized peptides per replicate count", fontsize=10,)
    axes[1].legend(frameon=False, fontsize=8,)
    axes[1].grid(axis="y", alpha=0.3,)

    if create_fig:
        fig.suptitle(title, weight="bold",)
        fig.tight_layout()
    return localization_table, reps_table, fig, axes


def impute_missing_replicates(
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:abs",
    method="mean",
    inplace=False,
):
    """
    Impute missing replicate values using the mean (or median) of the detected
    replicates for the same site at the same timepoint.

    For each site (row) and each timepoint group (all replicates of one
    CellLine × Condition × Timepoint combination), any zero or NaN value is
    replaced by the mean/median of the non-zero, non-NaN values in that same
    row within the group. Sites where every replicate in the group is missing
    remain NaN and should be removed before PCA with .dropna().

    This reproduces the imputation strategy from notebooks/02_qc/PCA.ipynb
    adapted to the project naming convention.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_"].
        data_type: data-type string for per-replicate columns, default "raw:abs".
        method: "mean" (default) or "median" — statistic used to fill missing values.
        inplace: if True modify df in place; if False (default) return a copy.

    Returns:
        DataFrame with imputed replicate values.
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(
            f"No replicate columns found for cell_lines={cell_lines}, "
            f"conditions={conditions}, data_type={data_type!r}"
        )

    # Group replicate columns by their base name (strip _r\d+ suffix).
    # All columns sharing a base belong to the same timepoint group.
    groups = defaultdict(list)
    for col in cols:
        base = _REP_RE.sub("", col)   # e.g. WT_raw:abs_EGF_full
        groups[base].append(col)

    result = df if inplace else df.copy()

    for group_cols in groups.values():
        # Replace 0 with NaN so pandas statistics ignore them
        sub = result[group_cols].replace(0.0, np.nan)

        if method == "mean":
            fill_vals = sub.mean(axis=1)   # row-wise mean of detected replicates
        elif method == "median":
            fill_vals = sub.median(axis=1)
        else:
            raise ValueError(f"method must be 'mean' or 'median', got {method!r}")

        # Fill only the missing (0 or NaN) positions
        for col in group_cols:
            missing = result[col].isna() | (result[col] == 0.0)
            result.loc[missing, col] = fill_vals[missing]

    return result


def replicate_detection_map(
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:abs",
    missing_value=0.0,
    figsize=None,
    title="Replicate detection map",
    ax=None,
):
    """
    Binary heatmap showing which replicates each phosphosite was detected in.

    Rows are sites, columns are replicate samples. Green = detected, red = missing.
    Sites are sorted by their binary detection pattern so rows with the same
    combination of detected/missing replicates form visible horizontal bands.
    Row labels are omitted because individual rows are very thin.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_"].
        data_type: data-type string for per-replicate columns, default "raw:abs".
        missing_value: value treated as undetected (default 0.0); NaN is always missing.
        figsize: (width, height); auto-sized if None.
        title: figure title.
        ax: optional Axes.

    Returns:
        fig, ax
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(
            f"No replicate columns found for cell_lines={cell_lines}, "
            f"conditions={conditions}, data_type={data_type!r}"
        )

    # Binary presence matrix: 1 = detected, 0 = missing
    presence = df[cols].copy()
    presence = (presence.notna() & (presence != missing_value)).astype(int)

    # Sort rows by detection pattern (treat each row's binary vector as a key)
    # Convert each row to a tuple for stable sorting: patterns with more detections first,
    # then lexicographically so similar patterns cluster together
    pattern_keys = presence.apply(lambda row: tuple(row), axis=1)
    sorted_idx = pattern_keys.sort_values(ascending=False).index
    presence_sorted = presence.loc[sorted_idx]

    n_sites, n_cols = presence_sorted.shape
    if figsize is None:
        figsize = (max(4, n_cols * 0.5), min(10, max(4, n_sites * 0.004)))

    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Draw as image: map 0 → red, 1 → green
    cmap = plt.matplotlib.colors.ListedColormap(["#d62728", "#2ca02c"])  # red, green
    ax.imshow(presence_sorted.values, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")

    # Column labels (replicate names, shortened)
    short_cols = [re.sub(r"_(?:raw|log2):[a-z]+_", "_", c) for c in cols]
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(short_cols, rotation=45, ha="right", fontsize=8)

    ax.set_yticks([])
    ax.set_ylabel(f"{n_sites} sites")
    ax.set_title(title)

    # Colour legend
    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(color="#2ca02c", label="Detected"), Patch(color="#d62728", label="Missing")],
        loc="upper right", fontsize=8, framealpha=0.8,
    )

    if create_fig:
        fig.tight_layout()
    return fig, ax


##############################################################################
# Section 1b: Replicate coverage across timepoints
##############################################################################

def _parse_data_column(col,):
    """
    Split a project data-column name into its naming-convention fields.

    Args:
        col: column name, e.g. "WT_raw:abs_EGF_2_r1".

    Returns:
        Dict with keys cell_line, data_type, condition, timepoint, replicate, or  None if the name does not have the five replicate-level fields.

    """
    parts = col.split("_")
    if len(parts) < 5:
        return None
    return {"cell_line": parts[0],
            "data_type": parts[1],
            "condition": parts[2],
            "timepoint": parts[3],
            "replicate": parts[4],}


def _resolve_site_index(df,
                        site_col=None,
                        ):
    """
    Pick the index used to label sites in the coverage tables.

    The returned Index carries the source column in its `.name`, which is what lets
    filter_by_coverage match the coverage tables back onto the original DataFrame
    without the caller having to remember which key was used.

    Args:
        df: DataFrame following the project naming convention.
        site_col: column to use as the site key. If None, the first of the project
            keys 'site', 'site_index', 'peptide_index' present in df is used, then
            the raw FragPipe 'Index' as a fallback for tables that have not been
            renamed yet, and finally df.index if none of them exist.

    Returns:
        pandas Index of site keys, aligned with df's rows, named after the column
        it was taken from (None if df.index was used).

    """
    if site_col is not None:
        if site_col not in df.columns:
            raise ValueError(f"site_col={site_col!r} not found in DataFrame.")
        return pd.Index(df[site_col], name=site_col,)

    # Project keys first, raw FragPipe column names last: 'Index' is what the dia-quant output ships with before the preprocessing rename to 'peptide_index'.
    for candidate in ("site", "site_index", "peptide_index", "Index",):
        if candidate in df.columns:
            return pd.Index(df[candidate], name=candidate,)
    return df.index


def replicate_coverage_matrix(df,
                              cell_lines=None,
                              conditions=None,
                              data_type="raw:abs",
                              timepoints=None,
                              exclude_full=False,
                              exclude_starve=False,
                              missing_value=0.0,
                              site_col=None,
                              ):
    """
    Count, per site, in how many replicates it was detected at each
    cell line × condition × timepoint.

    This is the raw material for every other function in this section: the
    per-timepoint counts, before any minimum is taken across timepoints.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT", "EGFRT693A"]. If None,every cell line found among the `data_type` replicate columns is used.
        conditions: list of condition substrings, e.g. ["_EGF_"]. If None, every condition found among those columns is used.
        data_type: data-type string for per-replicate columns, default "raw:abs".
        timepoints: optional list of timepoint labels to restrict to, e.g. ["2", "5", "10"]. If None, all timepoints present are used.
        exclude_full: if True, drop the 'full' timepoint.
        exclude_starve: if True, drop the 'starve' timepoint.
        missing_value: value treated as undetected (default 0.0); NaN is always missing.
        site_col: column to use as site key (see _resolve_site_index).

    Returns:
        DataFrame with one row per site and a MultiIndex column (cell_line, condition, timepoint) holding the integer number of replicates in which that site was detected.

    """
    parsed = []
    for col in df.columns:
        if not _is_replicate_col(col,): #the column is not a replicate column (raw:abs)
            continue
        info = _parse_data_column(col,) # extrac Cell_, data_type, Condition, Timepoint and replicate informaiton from the column name
        if info is None or info["data_type"] != data_type:
            continue
        info["column"] = col
        parsed.append(info,)

    if not parsed:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}.")

    # Cell lines and conditions are matched on the exact parsed field rather than by substring, because ColumnSpec.matches uses startswith: a prefix such as "BRAFS151A" would otherwise also pull in BRAFS151A1 and BRAFS151A2.
    if cell_lines is None:
        cell_lines = list(dict.fromkeys(p["cell_line"] for p in parsed),)
    if conditions is None:
        conditions = list(dict.fromkeys(p["condition"] for p in parsed),)
    conditions = [c.strip("_",) for c in conditions]   # accept "_EGF_" or "EGF"

    drop_tps = set()
    if exclude_full:
        drop_tps.add("full",)
    if exclude_starve:
        drop_tps.add("starve",)

    parsed = [p for p in parsed
              if p["cell_line"] in cell_lines
              and p["condition"] in conditions
              and p["timepoint"] not in drop_tps
              and (timepoints is None or p["timepoint"] in timepoints)]
    if not parsed:
        raise ValueError(f"No replicate columns left after filtering on cell_lines={cell_lines}, conditions={conditions}, timepoints={timepoints}.")

    # Group the replicate columns of each cell line × condition × timepoint together
    groups = defaultdict(list,)
    for p in parsed:
        groups[(p["cell_line"], p["condition"], p["timepoint"],)].append(p["column"],)

    site_index = _resolve_site_index(df, site_col=site_col,)

    counts = {}
    for key, cols in groups.items(): # For each cell_line, condition, time_point cit counts individual detections and then sums it up to know in how many replicates it  is pressent
        detected = df[cols].notna() & (df[cols] != missing_value)
        counts[key] = detected.sum(axis=1,).to_numpy()

    # Order the columns: cell line and condition as requested, timepoints experimentally
    ordered_keys = []
    for cell in cell_lines:
        for cond in conditions:
            tps = _order_timepoints([k[2] for k in groups if k[0] == cell and k[1] == cond],)
            ordered_keys.extend([(cell, cond, tp,) for tp in tps],)

    matrix = pd.DataFrame({k: counts[k] for k in ordered_keys},
                          index=site_index,)
    matrix.columns = pd.MultiIndex.from_tuples(ordered_keys,
                                               names=["cell_line", "condition", "timepoint",],)
    return matrix


def replicate_coverage_depth(counts,
                             groups=None,
                             include_all=False,
                             all_label="ALL",
                             ):
    """
    Reduce a coverage matrix to one depth value per site per sample group.

    The depth of a site is the smallest per-timepoint replicate count over every (cell line × condition × timepoint) in the group.

    Args:
        counts: output of replicate_coverage_matrix.
        groups: how to group cell lines. None (default) gives one group per cell line; a dict maps a group name to a list of cell lines, e.g. {"WT+EGFR": ["WT", "EGFRT693A"]}
        include_all: if True, append a group containing every cell line in `counts`.
        all_label: name of that group, default "ALL".

    Returns:
        DataFrame with one row per site and one integer column per group.

    """
    cell_lines = list(dict.fromkeys(counts.columns.get_level_values("cell_line",),),)

    # Always create a grouping dictionary, if NO group is defined, each group is its individual cell line
    if groups is None:
        group_map = {cell: [cell] for cell in cell_lines}
    elif isinstance(groups, dict,):
        group_map = {name: ([members] if isinstance(members, str,) else list(members,))
                     for name, members in groups.items()}
    else:
        members = list(groups,)
        group_map = {"+".join(members,): members}

    if include_all:
        group_map[all_label] = cell_lines

    depth = {}
    for name, members in group_map.items():
        unknown = [m for m in members if m not in cell_lines]
        if unknown:
            raise ValueError(f"Group {name!r} refers to cell lines not present in the "
                             f"coverage matrix: {unknown}. Available: {cell_lines}")
        cols = [c for c in counts.columns if c[0] in members]
        depth[name] = counts[cols].min(axis=1,)

    return pd.DataFrame(depth, index=counts.index,)


def sites_with_coverage(depth, #I think this and the fucntion below shold be merged.
                        group,
                        min_reps=1,
                        combine="all",
                        ):
    """
    List the sites covered in at least `min_reps` replicates at every timepoint.

    The keys are whichever column _resolve_site_index picked when the coverage matrix
    was built ('site' by default on the current tables, 'peptide_index' or 'Index' on
    tables that have no composite site key). Read `depth.index.name` to see which one,
    or use filter_by_coverage to subset a DataFrame without handling the key at all.

    Several groups can be queried at once. `combine` then decides how the per-group
    results are joined, with the same "any"/"all" convention as filters.filter_by_ffdr:
        combine="any"  -> union: the site has a complete time course at >= min_reps in
                          AT LEAST ONE of the groups (e.g. "fully covered in some cell line").
        combine="all"  -> intersection: complete in EVERY group. With one group per cell
                          line this is the same as the "ALL" column of
                          replicate_coverage_depth(include_all=True).
    With a single group the two are identical.

    Args:
        depth: output of replicate_coverage_depth.
        group: column name of the group to query, e.g. "WT" or "WT + EGFRT693A", or a
            list of such names.
        min_reps: minimum coverage depth required, default 1.
        combine: "all" (default, intersection) or "any" (union); only matters when
            `group` is a list.

    Returns:
        pandas Index of the site keys meeting the requirement.

    """
    groups = [group] if isinstance(group, str,) else list(group,)
    missing = [g for g in groups if g not in depth.columns]
    if missing:
        raise ValueError(f"Group(s) {missing} not found. Available: {list(depth.columns,)}")
    if combine not in ("any", "all",):
        raise ValueError(f"combine must be 'any' or 'all', got {combine!r}.")

    passed = depth[groups] >= min_reps
    mask = passed.any(axis=1,) if combine == "any" else passed.all(axis=1,)
    return depth.index[mask.to_numpy()]


def filter_by_coverage(df,
                       depth,
                       group,
                       min_reps=1,
                       site_col=None,
                       combine="all",
                       ):
    """
    Subset a DataFrame to the sites covered in at least `min_reps` replicates at every timepoint.

    Does what sites_with_coverage + .isin() does, but resolves the key column itself from
    `depth.index.name`, so the filter cannot silently mismatch the key the coverage matrix
    was built on (e.g. filtering on 'peptide_index' a table indexed by 'site').

    Passing a list of groups with combine="any" keeps the union: sites with a complete
    time course in at least one of them (see sites_with_coverage).

    Args:
        df: the DataFrame the coverage matrix was computed from.
        depth: output of replicate_coverage_depth.
        group: column name of the group to query, e.g. "WT + EGFRT693A", or a list of
            such names.
        min_reps: minimum coverage depth required, default 1.
        site_col: override for the key column in df; by default the column the coverage
            index was taken from, or df.index when it has no name.
        combine: "all" (default, intersection) or "any" (union) across the groups in
            `group`; only matters when `group` is a list.

    Returns:
        Filtered copy-free view of df containing only the covered sites.

    """
    keys = sites_with_coverage(depth,
                               group=group,
                               min_reps=min_reps,
                               combine=combine,)

    key_col = site_col if site_col is not None else depth.index.name
    if key_col is None:
        return df.loc[df.index.isin(keys,)]
    if key_col not in df.columns:
        raise ValueError(f"Key column {key_col!r} not found in the DataFrame. Pass site_col= "
                         f"explicitly, or rebuild the coverage matrix from this DataFrame.")
    return df.loc[df[key_col].isin(keys,)]


def subset_by_coverage(df,
                       cell_lines,
                       min_reps=1,
                       conditions=None,
                       data_type="raw:abs",
                       timepoints=None,
                       exclude_full=False,
                       exclude_starve=False,
                       missing_value=0.0,
                       group_label=None,
                       verbose=True,
                       ):
    """
    Subset a DataFrame to the sites one set of cell lines measured deeply enough, in one call.

    Composition of the three steps that were previously written out by hand —
    replicate_coverage_matrix -> replicate_coverage_depth -> filter_by_coverage — for the
    common case of a single ad-hoc group: "give me the sites that these cell lines all
    detected in at least `min_reps` replicates at every timepoint". Building the coverage
    matrix from `df` itself also means the filter cannot be applied to a table other than
    the one it was computed on, which is the failure mode of carrying a `depth` table
    between notebook sections.

    Use the three functions separately when several groups are being compared (the coverage
    matrix is then computed once and reduced many times) or when the depth table itself is
    wanted for a plot; use this when the goal is just the filtered rows.

    Args:
        df: DataFrame following the project naming convention, carrying per-replicate columns.
        cell_lines: list of cell-line prefixes that must ALL cover a site, e.g. ["WT"] or
            ["WT", "EGFRT693A"]. Adding a cell line can only remove sites, never add them.
        min_reps: minimum number of replicates the site must be present in at *every*
            timepoint (its coverage depth), default 1.
        conditions: list of condition substrings, e.g. ["_EGF_"]; None auto-detects.
        data_type: data-type string of the per-replicate columns, default "raw:abs". This is
            the raw detection evidence, so it stays "raw:abs" even when the PCA or the
            clustering that follows runs on log2:abs.
        timepoints: optional list of timepoint labels to restrict the requirement to.
        exclude_full: if True, the 'full' timepoint does not constrain the depth.
        exclude_starve: if True, the 'starve' timepoint does not constrain the depth.
        missing_value: value treated as undetected (default 0.0); NaN is always missing.
        group_label: name of the group in the intermediate depth table; defaults to the
            cell lines joined with '+'.
        verbose: print how many sites were kept.

    Returns:
        Filtered DataFrame containing only the covered sites.

    """
    label = group_label if group_label is not None else "+".join(cell_lines,)

    counts = replicate_coverage_matrix(df,
                                       cell_lines=cell_lines,
                                       conditions=conditions,
                                       data_type=data_type,
                                       timepoints=timepoints,
                                       exclude_full=exclude_full,
                                       exclude_starve=exclude_starve,
                                       missing_value=missing_value,)
    depth = replicate_coverage_depth(counts,
                                     groups={label: cell_lines},)
    subset = filter_by_coverage(df,
                                depth,
                                group=label,
                                min_reps=min_reps,)

    if verbose:
        print(f"{label}: {len(subset)} of {len(df)} sites covered in >= {min_reps} "
              f"replicate(s) at every timepoint ({len(subset) / max(len(df), 1):.1%})")
    return subset


def add_nreps_columns(df,
                      cell_lines=None,
                      conditions=None,
                      data_type="raw:abs",
                      timepoints=None,
                      exclude_full=False,
                      exclude_starve=False,
                      missing_value=0.0,
                      add_combined=False,
                      combined_col="n:reps",
                      ):
    """
    Write the coverage depth onto the DataFrame as n:reps columns.

    Same number as replicate_coverage_depth — replicates the site is present in at
    *every* timepoint — but stored as a column per cell line × condition instead of a
    separate table. That matters for two reasons: the criterion survives a save to
    disk, so downstream notebooks can filter without recomputing the coverage matrix,
    and the column is then a normal replicate count, so the existing
    filters.filter_by_nreps(df, min_reps, nreps_col=...) applies unchanged.

    This is also the definition the project already documents for LFQ n:reps: a site
    detected in (r1, r3) at one timepoint and (r2, r3) at another has n:reps 2, and a
    site detected in one replicate at any single timepoint has n:reps 1.

    Output column names:
        {cell_line}_n:reps_{treatment}_all    ('all' in the timepoint field because the
                                               value spans the whole time course; keeps
                                               the column selectable with ColumnSpec)
        n:reps                                (only if add_combined=True — the minimum
                                               across every selected cell line, i.e. the
                                               depth at which a site is usable everywhere)

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes; None (default) auto-detects all of them.
        conditions: list of condition substrings, e.g. ["_EGF_"]; None auto-detects.
        data_type: data-type string for per-replicate columns, default "raw:abs".
        timepoints: optional list of timepoint labels to restrict the minimum to.
        exclude_full: if True, the 'full' timepoint does not constrain the count.
        exclude_starve: if True, the 'starve' timepoint does not constrain the count.
        missing_value: value treated as undetected (default 0.0); NaN is always missing.
        add_combined: if True, also write a single `combined_col` holding the minimum
            across all selected cell lines.
        combined_col: name of that column, default "n:reps".

    Returns:
        Copy of df with the new count columns appended.

    """
    counts = replicate_coverage_matrix(df,
                                       cell_lines=cell_lines,
                                       conditions=conditions,
                                       data_type=data_type,
                                       timepoints=timepoints,
                                       exclude_full=exclude_full,
                                       exclude_starve=exclude_starve,
                                       missing_value=missing_value,)

    # replicate_coverage_matrix keeps df's row order, so the values line up positionally.
    # Assigning .to_numpy() rather than the Series avoids reindexing on the site keys,
    # which need not be unique.
    new_cols = {}
    keys = list(dict.fromkeys((c[0], c[1],) for c in counts.columns),)
    for cell_line, condition in keys:
        cols = [c for c in counts.columns if c[0] == cell_line and c[1] == condition]
        new_cols[f"{cell_line}_n:reps_{condition}_all"] = counts[cols].min(axis=1,).to_numpy()

    if add_combined:
        new_cols[combined_col] = counts.min(axis=1,).to_numpy()

    return pd.concat([df.copy(), pd.DataFrame(new_cols, index=df.index,)], axis=1,)


def coverage_summary(depth,
                     max_depth=None,
                     print_summary=True,
                     ):
    """
    Count how many sites reach each coverage depth, per group.

    Args:
        depth: output of replicate_coverage_depth.
        max_depth: highest depth threshold to report. If None, the largest depth  observed in `depth` is used (i.e. the replicate count of the design).
        print_summary: if True, print the table as counts and percentages.

    Returns:
        DataFrame indexed by group with columns n_sites, 'n_min1', 'n_min2', …
        and the matching 'pct_min1', 'pct_min2', … percentages of all sites.

    """
    if max_depth is None:
        max_depth = int(depth.to_numpy().max(),) if len(depth,) else 0
    max_depth = max(int(max_depth,), 1,)

    n_sites = len(depth,)
    rows = {}
    for group in depth.columns:
        row = {"n_sites": n_sites}
        for k in range(1, max_depth + 1,):
            n_k = int((depth[group] >= k).sum(),)
            row[f"n_min{k}"] = n_k
            row[f"pct_min{k}"] = round(n_k / n_sites * 100, 1,) if n_sites else 0.0
        rows[group] = row

    table = pd.DataFrame(rows,).T
    int_cols = [c for c in table.columns if c.startswith("n_",)]
    table[int_cols] = table[int_cols].astype(int,)

    if print_summary:
        print(f"Replicate coverage per timepoint ({n_sites} sites total):")
        for group, row in table.iterrows():
            parts = [f"≥{k} rep{'s' if k > 1 else ' '}: {int(row[f'n_min{k}'],)} "
                     f"({row[f'pct_min{k}']:.1f}%)"
                     for k in range(1, max_depth + 1,)]
            print(f"  {group:<20} " + " | ".join(parts,))

    return table


def plot_replicate_coverage(depth,
                            max_depth=None,
                            figsize=None,
                            title="Sites covered in n replicates at every timepoint",
                            annotate=True,
                            as_percent=False,
                            ax=None,
                            ):
    """
    Grouped bar chart of coverage depth per sample group.

    One bar group per cell line (or cell-line combination), one bar per depth
    threshold: sites present in at least 1, 2, 3 … replicates at *every* timepoint.

    Args:
        depth: output of replicate_coverage_depth.
        max_depth: highest depth threshold to draw; defaults to the largest observed.
        figsize: (width, height); auto-sized if None.
        title: figure title.
        annotate: if True, write the count above each bar.
        as_percent: if True, plot percentages of all sites instead of counts.
        ax: optional Axes.

    Returns:
        summary_table, fig, ax — the table is the coverage_summary output used to draw.

    """
    table = coverage_summary(depth,
                             max_depth=max_depth,
                             print_summary=False,)
    depths = sorted(int(c.replace("n_min", "",),)
                    for c in table.columns if c.startswith("n_min",))

    groups = list(table.index,)
    x = np.arange(len(groups,),)
    width = 0.8 / len(depths,)
    colors = plt.cm.viridis(np.linspace(0.15, 0.8, len(depths,),),)

    if figsize is None:
        figsize = (max(7, len(groups,) * 1.4,), 5,)
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize,)
    else:
        fig = ax.get_figure()

    for i, k in enumerate(depths,):
        values = table[f"pct_min{k}"] if as_percent else table[f"n_min{k}"]
        offset = (i - (len(depths,) - 1) / 2) * width
        bars = ax.bar(x + offset,
                      values.to_numpy(),
                      width=width,
                      color=colors[i],
                      edgecolor="white",
                      label=f"≥ {k} replicate{'s' if k > 1 else ''}",)
        if annotate:
            for bar, value in zip(bars, values.to_numpy(),):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f"{value:.0f}" if not as_percent else f"{value:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=90,)

    ax.set_xticks(x,)
    ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=9,)
    ax.set_ylabel("% of sites" if as_percent else "Number of sites")
    ax.set_xlabel("Cell line / combination")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8,)
    ax.grid(axis="y", alpha=0.3,)
    if annotate:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15,)

    if create_fig:
        fig.tight_layout()
    return table, fig, ax


def coverage_per_timepoint(counts,
                           max_depth=None,
                           print_summary=False,
                           ):
    """
    Count sites reaching each replicate depth at each individual timepoint.

    Unlike replicate_coverage_depth this takes no minimum across timepoints, so it shows *which* timepoint limits the coverage of a cell line — the bottleneck behind the depth numbers.

    Args:
        counts: output of replicate_coverage_matrix.
        max_depth: highest depth threshold to report; defaults to the largest observed.
        print_summary: if True, print the table.

    Returns:
        Tidy DataFrame with columns cell_line, condition, timepoint, n_min1, n_min2, …

    """
    if max_depth is None:
        max_depth = int(counts.to_numpy().max(),) if counts.size else 0
    max_depth = max(int(max_depth,), 1,)

    rows = []
    for cell, cond, tp in counts.columns:
        col = counts[(cell, cond, tp,)]
        row = {"cell_line": cell, "condition": cond, "timepoint": tp}
        for k in range(1, max_depth + 1,):
            row[f"n_min{k}"] = int((col >= k).sum(),)
        rows.append(row,)

    table = pd.DataFrame(rows,)
    if print_summary:
        print(table.to_string(index=False,),)
    return table


def plot_coverage_per_timepoint(counts,
                                min_reps=1,
                                figsize=(10, 5),
                                title=None,
                                ax=None,
                                ):
    """
    Line plot of detected sites per timepoint, one line per cell line.

    Reads the per-timepoint counts (no minimum across timepoints), so a dip in one
    line identifies the timepoint that limits that cell line's coverage depth.

    Args:
        counts: output of replicate_coverage_matrix.
        min_reps: replicate depth required at the timepoint to count a site, default 1.
        figsize: (width, height).
        title: figure title; auto-generated from min_reps if None.
        ax: optional Axes.

    Returns:
        table, fig, ax — table is the plotted counts, timepoints × (cell_line, condition).

    """
    per_tp = coverage_per_timepoint(counts,
                                    max_depth=min_reps,
                                    print_summary=False,)
    col = f"n_min{min_reps}"
    if col not in per_tp.columns:
        raise ValueError(f"min_reps={min_reps} exceeds the replicate count of the design.")

    # pivot_table sorts its column index; reindex to keep the cell-line order the coverage matrix was built with, so every plot in this section is ordered alike.
    tp_order = _order_timepoints(per_tp["timepoint"],)
    key_order = list(dict.fromkeys((c[0], c[1],) for c in counts.columns),)
    table = (per_tp.pivot_table(index="timepoint",
                                columns=["cell_line", "condition",],
                                values=col,)
                   .reindex(index=tp_order,
                            columns=pd.MultiIndex.from_tuples(key_order,
                                                              names=["cell_line", "condition",],),))

    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize,)
    else:
        fig = ax.get_figure()

    x = np.arange(len(table,),)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(table.columns,), 1,),),)
    for i, key in enumerate(table.columns,):
        label = f"{key[0]} ({key[1]})" if len(set(table.columns.get_level_values(1,),),) > 1 else key[0]
        ax.plot(x,
                table[key].to_numpy(),
                marker="o",
                markersize=4,
                linewidth=1.5,
                color=colors[i],
                label=label,)

    ax.set_xticks(x,)
    ax.set_xticklabels(table.index, rotation=45, ha="right",)
    ax.set_xlabel("Timepoint")
    ax.set_ylabel(f"Sites detected in ≥ {min_reps} replicate{'s' if min_reps > 1 else ''}")
    ax.set_title(title or f"Detected sites per timepoint (≥ {min_reps} replicate {'s' if min_reps > 1 else ''})")
    ax.legend(frameon=False, fontsize=8, ncol=2,)
    ax.grid(axis="y", alpha=0.3,)

    if create_fig:
        fig.tight_layout()
    return table, fig, ax


##############################################################################
# Section 2: Quantification Quality (Sample-level)
##############################################################################

def intensity_distribution(df,
                           cell_lines=None,
                           conditions=None,
                           data_type="raw:abs",
                           log_transform=False,
                           bins=80,
                           figsize=(8, 5),
                           title="Intensity distribution per sample",
                           ax=None,
                           ):
    """
    Overlaid step histograms of intensity values — one outline per replicate sample.

    Each sample is drawn as a step (outline-only) histogram so all distributions
    are visible simultaneously. Samples with similar medians and shapes are
    well-normalised; outlier replicates stand out immediately.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        data_type: data-type string, e.g. "raw:abs" or "log2:abs".
        log_transform: if True apply log2(x+1) before plotting (useful for raw:abs).
        bins: number of histogram bins (default 80).
        figsize: (width, height).
        title: figure title.
        ax: optional Axes.

    Returns:
        fig, ax
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    values = df[cols].copy().replace(0, np.nan)
    if log_transform:
        values = np.log2(values + 1)

    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    palette = plt.cm.tab20.colors
    short_labels = [re.sub(r"_(?:raw|log2):[a-z]+_", "_", c) for c in cols]

    for i, (col, label) in enumerate(zip(cols, short_labels)):
        data = values[col].dropna().values
        ax.hist(data, bins=bins, histtype="step", linewidth=1.2,
                color=palette[i % len(palette)], label=label, density=True)

    ax.set_xlabel("log2 intensity" if (log_transform or "log2" in data_type) else "Intensity")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(fontsize=6, ncol=max(1, len(cols) // 20), loc="upper right")
    ax.grid(axis="both", alpha=0.3)

    if create_fig:
        fig.tight_layout()
    return fig, ax


def cv_distribution(
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:cv",
    cv_threshold=30.0,
    figsize=None,
    title="CV distribution per timepoint",
    ax=None,
):
    """
    Violin + inner box plots of CV (%) across all matching timepoint columns.

    CVs >20–30% in many peptides are a warning sign for poor replicate agreement.
    A dashed red line marks the `cv_threshold`.

    Args:
        df: DataFrame with CV columns (data_type e.g. "raw:cv").
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        data_type: data-type string for CV columns, default "raw:cv".
        cv_threshold: CV % warning level drawn as a dashed line.
        figsize: (width, height).
        title: figure title.
        ax: optional Axes.

    Returns:
        fig, ax
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    if not cols:
        raise ValueError(f"No CV columns found for data_type={data_type!r}")

    # Shift from a wide format to a long format so seaborn violinplot can work
    melted = (df[cols].replace(0, np.nan).melt(var_name="column", value_name="CV").dropna())

    # Extract condition_timepoint as label that will be used to group CV and see their distribution
    melted["label"] = melted["column"].apply(lambda c: "_".join(c.split("_")[2:]) ) # everything after CellLine_datatype

    if figsize is None:
        figsize = (max(8, len(cols) * 0.55), 5)
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    order = list(dict.fromkeys(melted["label"]))  # preserve column order, deduplicate
    palette = sns.color_palette("Set2", len(order))
    sns.violinplot(data=melted, x="label", y="CV", hue="label", ax=ax, palette=palette, order=order, inner="box", cut=0, legend=False)
    ax.axhline(cv_threshold, color="crimson", linestyle="--", linewidth=1.2, label=f"CV threshold {cv_threshold:.0f}%")
    ax.legend(fontsize=8)
    ax.set_xlabel("Condition / timepoint")
    ax.set_ylabel("CV (%)")
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    if create_fig:
        fig.tight_layout()
    return fig, ax


def sample_correlation_heatmap( # I dont see the use of this function at the moment
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:abs",
    method="pearson",
    figsize=None,
    title="Sample correlation heatmap",
    cmap="viridis",
    ax=None,
):
    """
    Pearson (or Spearman) correlation heatmap across replicate samples.

    Replicates from the same condition/timepoint should cluster together.
    If a replicate clusters with a different condition, something went wrong.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        data_type: default "raw:abs".
        method: "pearson" or "spearman".
        figsize: (width, height).
        title: figure title.
        cmap: colormap.
        ax: optional Axes.

    Returns:
        fig, ax
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type,
                             conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    mat = df[cols].replace(0, np.nan)
    corr = mat.corr(method=method)
    short_labels = [re.sub(r"_(?:raw|log2):[a-z]+_", "\n", c) for c in cols]

    if figsize is None:
        n = len(cols)
        figsize = (max(7, n * 0.5), max(6, n * 0.5))
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    sns.heatmap(
        corr, ax=ax, cmap=cmap, vmin=0, vmax=1,
        xticklabels=short_labels, yticklabels=short_labels,
        annot=(len(cols) <= 20), fmt=".2f", annot_kws={"size": 6},
        linewidths=0.3,
    )
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

    if create_fig:
        fig.tight_layout()
    return fig, ax


def pca_plot(df,
             cell_lines=None,
             conditions=None,
             data_type="log2:abs",
             color_by="condition",
             figsize=(7, 5),
             title="PCA of replicate samples",
             ax=None,
             ):
    """
    PCA scatter plot of replicate samples (samples are observations; peptides are features).

    PC1/PC2 should separate conditions or timepoints in a biologically meaningful way.
    Replicates from the same condition should group tightly; outlier replicates
    become immediately visible.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        data_type: data-type string for replicate columns, default "log2:abs".
        color_by: "condition" — colour by condition substring;
                  "cell_line" — colour by cell line prefix.
        figsize: (width, height).
        title: figure title.
        ax: optional Axes.

    Returns:
        fig, ax, pca_df  (DataFrame with PC1, PC2, sample, group columns)
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type, conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    # rows = peptides, columns = samples  →  transpose for PCA (samples × peptides)
    mat = df[cols].replace(0, np.nan).fillna(df[cols].replace(0, np.nan).median())
    X = mat.T.values

    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "sample": cols})

    if color_by == "condition":
        def _group(col):
            for cond in conditions:
                if cond in col:
                    return cond.strip("_")
            return "other"
    else:
        def _group(col):
            for cell in cell_lines:
                if col.startswith(cell):
                    return cell
            return "other"

    pca_df["group"] = pca_df["sample"].apply(_group)

    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    palette = sns.color_palette("tab10", pca_df["group"].nunique())
    for idx, (grp, sub) in enumerate(pca_df.groupby("group")):
        ax.scatter(sub["PC1"], sub["PC2"], label=grp, color=palette[idx],
                   s=65, edgecolors="black", linewidths=0.5)
        for _, row in sub.iterrows():
            short = re.sub(r"_(?:raw|log2):[a-z]+_", "_", row["sample"])
            ax.annotate(short, (row["PC1"], row["PC2"]), fontsize=6, alpha=0.75,
                        xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.axhline(0, color="grey", linewidth=0.5, zorder=0)
    ax.axvline(0, color="grey", linewidth=0.5, zorder=0)

    if create_fig:
        fig.tight_layout()
    return fig, ax, pca_df


def pca_plot_interactive(
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:abs",
    n_components=10,
    impute=True,
    impute_method="mean",
    color_by="condition",
    symbol_by="stimulation",
    figsize=(1000, 800),
    title="PCA of replicate samples",
    scale=True,
    drop_duplicate_columns=False,
    sample_info=None,
    color_discrete_map=None,
    min_observed=2,
    marker_size=12,
):
    """
    Interactive Plotly PCA scatter plot of replicate samples.

    Samples (replicates) are the observations; phosphosites are the features.
    Points are coloured according to `color_by` and shaped according to
    `symbol_by`. By default colour = condition×timepoint group and marker =
    stimulation type (EGF = diamond, INS = square, EGFnINS = cross,
    controls = circle). For the mutant datasets (only EGF stimulation, several
    cell lines) the useful combination is color_by="cell_line",
    symbol_by="timepoint": every point coloured by its cell line and shaped by
    its timepoint. With the default symbol_by="stimulation" the mutant samples
    would all share one marker (all EGF), hiding the timepoints.

    A separate bar chart of variance explained per PC is also returned.

    Based on the PCA analysis in notebooks/02_qc/PCA.ipynb, adapted to the
    project naming convention.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string for replicate columns, default "raw:abs".
        n_components: number of PCs to compute (default 10); only PC1/PC2 are plotted.
        impute: if True impute before PCA (default True). Sites still missing in any sample
            afterwards are dropped.
        impute_method: "mean" or "median" — passed to impute_missing_replicates(), which fills a
            missing replicate from the other replicates of the same timepoint group (sites missing
            in a whole group stay missing and are dropped; it also makes replicates look tighter
            than they are); "site_mean" — fills every missing value with the site's mean over all
            selected samples, so every site seen in >= 2 samples is kept and a missing value adds
            nothing to the site's variance (same scheme as tmt_batch_correction.sample_pca with
            sites="all").
        color_by: "condition" (default) — colour by condition×timepoint group;
                  "cell_line" — colour by cell-line prefix.
        symbol_by: what the marker shape encodes:
                   "stimulation" (default) — EGF/INS/EGFnINS/control marker;
                   "timepoint" — one marker per timepoint (full, starve, 2, ...);
                   "condition" — one marker per condition×timepoint group.
        figsize: (width, height) in pixels for the Plotly figure.
        title: figure title.
        scale: if True (default) every site is scaled to unit variance (StandardScaler), so all
            sites weigh the same; if False sites are only centred, so sites that vary more weigh
            more (same as tmt_batch_correction.sample_pca).
        drop_duplicate_columns: if True, a sample column identical to an earlier one is dropped
            (default False). In TMT tables full/starve are one physical channel stored once per
            condition; without this they enter the PCA three times. The first copy (e.g. EGF_full)
            is kept and labels the point.
        sample_info: optional DataFrame indexed by sample column name (e.g. a sample sheet with
            batch, injection_order). Its columns are added to pca_df and to the hover, and
            color_by / symbol_by may name any of them (e.g. color_by="batch").
        color_discrete_map: optional {level: colour} passed to plotly for the colour groups.
        min_observed: with impute_method="site_mean", minimum number of samples a site must be
            quantified in to be kept (default 2).
        marker_size: marker diameter in pixels (default 12).

    Samples whose column is entirely missing (e.g. an excluded run) are left out.

    Returns:
        fig_scatter: Plotly Figure — PC1 vs PC2 scatter.
        fig_variance: Plotly Figure — variance explained bar chart.
        pca_df: DataFrame with PC coordinates and sample metadata; .attrs["n_sites"] holds the
            number of sites used.
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    # --- Column selection ---
    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type,
                             conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    if drop_duplicate_columns:
        # identical columns (NaN == NaN counted as equal) are copies of one physical sample
        unique_cols = []
        for col in cols:
            if not any(df[col].equals(df[kept]) for kept in unique_cols):
                unique_cols.append(col)
        cols = unique_cols

    # --- Optional imputation ---
    if impute and impute_method in ("mean", "median"):
        df = impute_missing_replicates(df, cell_lines=cell_lines, conditions=conditions,
                                       data_type=data_type, method=impute_method)

    # --- Build (samples × sites) matrix ---
    mat = df[cols].replace(0, np.nan).T      # rows = samples, columns = sites
    mat = mat.loc[mat.notna().any(axis=1)]   # an all-missing sample (excluded run) would empty the matrix
    if impute and impute_method == "site_mean":
        mat = mat.loc[:, mat.notna().sum(axis=0) >= min_observed]
        mat = mat.fillna(mat.mean(axis=0))  # each site's missing samples -> its own mean
    elif impute and impute_method not in ("mean", "median"):
        raise ValueError(f"impute_method must be 'mean', 'median' or 'site_mean', got {impute_method!r}")
    mat = mat.dropna(axis=1)                 # drop sites still missing in any sample

    # --- (optional) scaling + PCA ---
    X_scaled = (StandardScaler().fit_transform(mat.values) if scale
                else mat.values - mat.values.mean(axis=0))
    n_comp = min(n_components, mat.shape[0], mat.shape[1])
    pca = PCA(n_components=n_comp, random_state=0)
    coords = pca.fit_transform(X_scaled)

    # --- Build metadata DataFrame ---
    pca_df = pd.DataFrame(
        coords,
        columns=[f"PC{i + 1}" for i in range(n_comp)],
    )
    pca_df["sample"] = mat.index.tolist()
    pca_df.attrs["n_sites"] = int(mat.shape[1])

    # Derive condition label: strip replicate suffix, drop CellLine + DataType prefix
    def _cond_label(col):
        base = _REP_RE.sub("", col)           # e.g. WT_raw:abs_EGF_full
        return "_".join(base.split("_")[2:])  # e.g. EGF_full

    def _timepoint_label(col):
        # Timepoint is the last token of the base name, e.g. WT_raw:abs_EGF_2 -> "2"
        base = _REP_RE.sub("", col)
        return base.split("_")[-1]

    # Derive marker from stimulation type in the condition label
    def _stimulation_symbol(label):
        if "EGFnINS" in label:
            return "cross"
        elif "EGF" in label:
            return "diamond"
        elif "INS" in label:
            return "square"
        return "circle"

    pca_df["condition"] = pca_df["sample"].apply(_cond_label)
    pca_df["timepoint"] = pca_df["sample"].apply(_timepoint_label)

    extra_cols = []
    if sample_info is not None:
        extra_cols = [c for c in sample_info.columns if c not in pca_df.columns]
        pca_df = pca_df.join(sample_info[extra_cols], on="sample")
        pca_df.attrs["n_sites"] = int(mat.shape[1])   # join() does not carry attrs over

    if color_by == "cell_line":
        def _cell_label(col):
            for cell in cell_lines:
                if col.startswith(cell):
                    return cell
            return "unknown"
        pca_df["color_group"] = pca_df["sample"].apply(_cell_label)
    elif color_by in extra_cols:
        pca_df["color_group"] = pca_df[color_by].astype(str)
    else:
        pca_df["color_group"] = pca_df["condition"]

    # Marker shape encodes whatever symbol_by selects
    if symbol_by == "timepoint":
        pca_df["symbol"] = pca_df["timepoint"]
    elif symbol_by == "condition":
        pca_df["symbol"] = pca_df["condition"]
    elif symbol_by in extra_cols:
        pca_df["symbol"] = pca_df[symbol_by].astype(str)
    else:  # "stimulation" (default)
        pca_df["symbol"] = pca_df["condition"].apply(_stimulation_symbol)

    # --- Scatter: PC1 vs PC2 ---
    var_pct = pca.explained_variance_ratio_ * 100
    fig_scatter = px.scatter(
        pca_df,
        x="PC1", y="PC2",
        color="color_group",
        symbol="symbol",
        hover_name="sample",
        hover_data={"condition": True, "timepoint": True,
                    "PC1": ":.2f", "PC2": ":.2f",
                    "color_group": False, "symbol": False,
                    **{c: True for c in extra_cols}},
        title=title,
        labels={
            "PC1": f"PC1 ({var_pct[0]:.1f}% var)",
            "PC2": f"PC2 ({var_pct[1]:.1f}% var)",
            "color_group": color_by,
            "symbol": symbol_by,
        },
        color_discrete_map=color_discrete_map,
        width=figsize[0], height=figsize[1],
    )
    fig_scatter.update_traces(marker=dict(size=marker_size, line=dict(width=1.2, color="DarkSlateGrey")))
    fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    # --- Variance explained bar chart ---
    var_df = pd.DataFrame({
        "Principal Component": [f"PC{i + 1}" for i in range(n_comp)],
        "Variance Explained (%)": var_pct,
    })
    fig_variance = px.bar(
        var_df,
        x="Principal Component",
        y="Variance Explained (%)",
        title="Variance explained per PC",
        text=var_df["Variance Explained (%)"].round(1).astype(str) + "%",
        color="Variance Explained (%)",
        color_continuous_scale="Blues",
        width=800, height=450,
    )
    fig_variance.update_traces(textposition="outside")
    fig_variance.update_layout(coloraxis_showscale=False)

    return fig_scatter, fig_variance, pca_df


def run_pca(log2_values,
            sites="complete",
            n_components=5,
            min_observed=2,
            ):
    """
    PCA of runs (samples) on a sites x runs log2 matrix, centred per site, not scaled.

    Same scheme as tmt_batch_correction.sample_pca, for any run layout (used for diaPASEF).
    Runs that are entirely missing (excluded runs) are dropped first.

    Args:
        log2_values: DataFrame, sites x runs, log2 intensities with NaN for missing.
        sites: "complete" (default) — only sites quantified in every run, no imputation;
            "all" — every site quantified in at least `min_observed` runs, each missing value
            set to the site's own mean (0 after centring), so it adds nothing to the site's
            variance. Runs with more missing values are pulled towards the origin in this mode.
        n_components: number of principal components.
        min_observed: minimum observed runs per site for sites="all".

    Returns:
        Dict with scores (DataFrame, runs x PC1..PCn), explained (variance ratios), centred
        (runs x sites array the PCA was run on), n_sites, missing_fraction (imputed share).
    """
    if sites not in ("complete", "all",):
        raise ValueError(f"sites must be 'complete' or 'all', got {sites!r}")
    values = log2_values.loc[:, log2_values.notna().any(axis=0)]
    matrix = values.to_numpy(dtype=float)
    n_obs = np.isfinite(matrix).sum(axis=1)
    keep = n_obs == matrix.shape[1] if sites == "complete" else n_obs >= min_observed
    kept = matrix[keep]
    site_mean = np.nanmean(kept, axis=1, keepdims=True)
    centred = np.nan_to_num(kept - site_mean, nan=0.0).T
    n_comp = min(n_components, centred.shape[0], centred.shape[1])
    pca = PCA(n_components=n_comp, random_state=0)
    coords = pca.fit_transform(centred)
    scores = pd.DataFrame(coords,
                          index=values.columns,
                          columns=[f"PC{i + 1}" for i in range(n_comp)],)
    return {"scores": scores,
            "explained": pca.explained_variance_ratio_,
            "centred": centred,
            "n_sites": int(keep.sum()),
            "missing_fraction": float(np.isnan(kept).mean()) if kept.size else 0.0,}


def pca_grouping_metrics(pca_result,
                         sample_info,
                         factors=("batch", "cell_line", "timepoint", "group",),
                         replicate_group="group",
                         n_pcs=5,
                         reference_runs=None,
                         ):
    """
    How much of the run-to-run variance each factor explains, and how tightly replicates group.

    Args:
        pca_result: dict returned by run_pca (or tmt_batch_correction.sample_pca).
        sample_info: DataFrame indexed by run column with one column per factor.
        factors: factor columns whose share of the total variance is reported (`var_<factor>`:
            between-level sum of squares / total sum of squares, on the full centred matrix, not
            only the leading PCs).
        replicate_group: column naming the replicate groups (runs that should coincide).
        n_pcs: leading PCs used for within_between and silhouette.
        reference_runs: optional run columns of a pooled technical reference (e.g. the diaPASEF
            MIX injections, same material once per batch). They are left out of every other
            metric and reported as `reference_spread`: mean distance between the reference runs
            / mean distance between the other runs, first n_pcs PCs. ~0 means the reference
            injections coincide (batch removed); it cannot reach 0 because of single-run noise.

    Returns:
        Dict with n_sites, imputed, var_<factor> for each factor, within_between (mean distance
        between replicates of one group / mean distance between runs of different groups; smaller
        is better), silhouette (by replicate group; larger is better), PC1, PC2 ratios and, if
        reference_runs is given, reference_spread.
    """
    from sklearn.metrics import silhouette_score

    all_scores = pca_result["scores"]
    reference_runs = [r for r in (reference_runs or []) if r in all_scores.index]
    is_reference = all_scores.index.isin(reference_runs)
    scores = all_scores.loc[~is_reference]
    info = sample_info.loc[scores.index]
    centred = pca_result["centred"][~is_reference]
    total = float((centred ** 2).sum())
    out = {"n_sites": pca_result["n_sites"],
           "imputed": pca_result.get("missing_fraction", 0.0),}
    for factor in factors:
        labels = info[factor].astype(str).to_numpy()
        between = 0.0
        for label in np.unique(labels):
            members = centred[labels == label]
            between += len(members) * float((members.mean(axis=0) ** 2).sum())
        out[f"var_{factor}"] = between / total

    n_pcs = min(n_pcs, scores.shape[1])
    coords = scores[[f"PC{i + 1}" for i in range(n_pcs)]].to_numpy()
    groups = info[replicate_group].astype(str).to_numpy()
    distance = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    same = groups[:, None] == groups[None, :]
    off_diagonal = ~np.eye(len(groups), dtype=bool)
    out["within_between"] = float(distance[same & off_diagonal].mean() / distance[~same].mean())
    if len(reference_runs) >= 2:
        ref_coords = all_scores.loc[reference_runs, [f"PC{i + 1}" for i in range(n_pcs)]].to_numpy()
        ref_distance = np.sqrt(((ref_coords[:, None, :] - ref_coords[None, :, :]) ** 2).sum(axis=2))
        ref_off = ~np.eye(len(reference_runs), dtype=bool)
        out["reference_spread"] = float(ref_distance[ref_off].mean() / distance[off_diagonal].mean())
    out["silhouette"] = float(silhouette_score(coords, groups,))
    out["PC1"] = float(pca_result["explained"][0])
    out["PC2"] = float(pca_result["explained"][1])
    return out


def plot_pca_stages(results,
                    sample_info,
                    color_by=("batch", "cell_line", "timepoint",),
                    pcs=(1, 2,),
                    palettes=None,
                    panel_size=(4.2, 3.8,),
                    title=None,
                    save_path=None,
                    highlight=None,
                    highlight_label="batch",
                    point_size=16,
                    ):
    """
    Grid of run PCAs: one column per processing stage, one row per colouring factor.

    Reading down a column shows what one stage's PCA is organised by; reading along a row shows
    how one factor (e.g. batch) loses or gains structure through the corrections.

    Args:
        results: dict {stage name: dict returned by run_pca}, in display order.
        sample_info: DataFrame indexed by run column holding the color_by columns.
        color_by: factors to colour by, one row each.
        pcs: the two principal components to draw (1-based).
        palettes: optional dict {factor: {level: colour}}. Defaults: cell_line ->
            CELL_LINE_COLORS, timepoint -> viridis in experimental order, others -> tab10.
        panel_size: (width, height) of one panel in inches.
        title: optional figure title.
        save_path: optional path to save the figure.
        highlight: optional run columns (e.g. the MIX references) drawn in every panel as large
            black-edged stars instead of coloured dots, annotated with their `highlight_label`
            column (default the batch). They are left out of the colour legends.
        highlight_label: sample_info column written next to each highlighted run.
        point_size: marker area of the run dots (matplotlib `s`, points²; default 16). Doubling the
            diameter means 4x this value.

    Returns:
        The matplotlib Figure.
    """
    highlight = [r for r in (highlight or [])]
    palettes = dict(palettes or {})
    for factor in color_by:
        if factor in palettes:
            continue
        levels = list(dict.fromkeys(sample_info.drop(index=highlight, errors="ignore")[factor].astype(str)))
        if factor == "cell_line":
            palettes[factor] = {level: CELL_LINE_COLORS.get(level, "grey") for level in levels}
        elif factor == "timepoint":
            ordered = _order_timepoints(levels)
            cmap = plt.cm.viridis
            palettes[factor] = {level: cmap(i / max(len(ordered) - 1, 1)) for i, level in enumerate(ordered)}
        else:
            cmap = plt.cm.tab10
            palettes[factor] = {level: cmap(i % 10) for i, level in enumerate(sorted(levels))}

    x_name, y_name = f"PC{pcs[0]}", f"PC{pcs[1]}"
    n_rows, n_cols = len(color_by), len(results)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(panel_size[0] * n_cols + 1.6, panel_size[1] * n_rows),
                             squeeze=False,)
    for col, (stage, result) in enumerate(results.items()):
        scores = result["scores"]
        info = sample_info.loc[scores.index]
        marked = scores.index.isin(highlight)
        for row, factor in enumerate(color_by):
            ax = axes[row, col]
            labels = info[factor].astype(str)
            for level, colour in palettes[factor].items():
                members = (labels == level) & ~marked
                if members.any():
                    ax.scatter(scores.loc[members, x_name], scores.loc[members, y_name],
                               color=colour, s=point_size, edgecolor="white", linewidth=0.3, label=level,)
            if marked.any():
                ax.scatter(scores.loc[marked, x_name], scores.loc[marked, y_name], marker="*", s=180,
                           color="white", edgecolor="black", linewidth=1.2, zorder=5, label="MIX reference",)
                for run in scores.index[marked]:
                    ax.annotate(str(sample_info.loc[run, highlight_label]),
                                (scores.loc[run, x_name], scores.loc[run, y_name]),
                                xytext=(5, 4), textcoords="offset points", fontsize=8, weight="bold", zorder=6,)
            ax.set_xlabel(f"{x_name} ({result['explained'][pcs[0] - 1]:.1%})", fontsize=8)
            ax.set_ylabel(f"{y_name} ({result['explained'][pcs[1] - 1]:.1%})", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
            if row == 0:
                imputed = result.get("missing_fraction", 0.0)
                ax.set_title(f"{stage}\n{result['n_sites']} sites"
                             + (f", {imputed:.0%} imputed" if imputed > 0 else ""), fontsize=9)
            if col == n_cols - 1:
                ax.legend(title=factor, fontsize=7, title_fontsize=8, loc="center left",
                          bbox_to_anchor=(1.02, 0.5), frameon=False, markerscale=1.4,)
    if title:
        fig.suptitle(title, weight="bold",)
    fig.tight_layout()
    _save_figure(fig,
                 save_path,)
    return fig


def pca_centroid_plot_interactive(df,
                                  cell_lines=None,
                                  conditions=None,
                                  data_type="raw:abs",
                                  n_components=10,
                                  impute=True,
                                  impute_method="mean",
                                  centroid_space="pca",
                                  centroid_stat="mean",
                                  color_by="condition",
                                  symbol_by="stimulation",
                                  error_bars="sd",
                                  show_replicates=False,
                                  figsize=(1000, 800),
                                  title="PCA of condition centroids",
                                  ):
    """
    Interactive Plotly PCA showing one point per condition group instead of one per replicate.

    Companion to pca_plot_interactive(): same column selection, imputation and PCA, but each
    (cell_line, condition, timepoint) group is drawn as a single centroid summarising its 3-4
    replicates. Use it when the replicate-level plot is too crowded to read the biological
    trajectory, and pca_plot_interactive() when the question is whether the replicates agree.

    `centroid_space` chooses WHERE the averaging happens, and the two answers are not the same
    plot:

      "pca"  (default) - fit the PCA on all replicates, then average their PC coordinates.
                         The embedding is identical to pca_plot_interactive(), so the axes and
                         the % variance are directly comparable and the two figures can be read
                         side by side. Replicate spread survives as the error bars.
      "data"           - average the replicate intensities per group first, then fit the PCA on
                         the group-level matrix. This is a DIFFERENT embedding: fewer, less
                         noisy observations, so the loadings, the axes and the % variance all
                         change and are NOT comparable to the replicate-level figure. It keeps
                         more sites, because a site missing in one replicate still has a group
                         mean, whereas the replicate-level PCA drops it.

    Averaging replicates suppresses within-group noise, which makes group separation look
    cleaner than it is: a centroid plot cannot tell you whether groups are separated relative
    to replicate scatter. That is what the error bars are for - read them before believing the
    separation, or go back to pca_plot_interactive().

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string for replicate columns, default "raw:abs".
        n_components: number of PCs to compute (default 10); only PC1/PC2 are plotted.
        impute: if True run impute_missing_replicates() before PCA (default True).
        impute_method: "mean" or "median", passed to impute_missing_replicates().
        centroid_space: "pca" (default) - average PC coordinates of the replicates;
                        "data" - average intensities first, then run PCA on the group matrix.
        centroid_stat: "mean" (default) or "median" - statistic used for the centroid.
        color_by: "condition" (default) - colour by condition x timepoint group;
                  "cell_line" - colour by cell-line prefix.
        symbol_by: what the marker shape encodes: "stimulation" (default), "timepoint"
                   or "condition"; same meaning as in pca_plot_interactive().
        error_bars: replicate spread drawn on each centroid, in PC units:
                    "sd" (default) - standard deviation across replicates;
                    "sem" - standard error of the mean (sd / sqrt(n));
                    None - no bars. Ignored when centroid_space="data", where the
                    replicates are averaged before the PCA and no spread exists.
        show_replicates: if True also draw the individual replicates as small faint points
                         behind the centroids. Only available when centroid_space="pca".
        figsize: (width, height) in pixels for the Plotly figure.
        title: figure title.

    Returns:
        fig_scatter: Plotly Figure - PC1 vs PC2 scatter of the centroids.
        fig_variance: Plotly Figure - variance explained bar chart.
        centroid_df: DataFrame - one row per group, with PC coordinates, the per-PC spread
                     ("PC1_sd"/"PC1_sem", ...), n_reps, and the group metadata columns.
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    if centroid_space not in ("pca", "data"):
        raise ValueError(f"centroid_space must be 'pca' or 'data', got {centroid_space!r}")
    if centroid_stat not in ("mean", "median"):
        raise ValueError(f"centroid_stat must be 'mean' or 'median', got {centroid_stat!r}")
    if error_bars not in ("sd", "sem", None):
        raise ValueError(f"error_bars must be 'sd', 'sem' or None, got {error_bars!r}")

    # --- Column selection (identical to pca_plot_interactive) ---
    cols = ColumnSpec.select(df,
                             cell_lines=cell_lines,
                             data_type=data_type,
                             conditions=conditions,)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    # --- Optional imputation ---
    if impute:
        df = impute_missing_replicates(df,
                                       cell_lines=cell_lines,
                                       conditions=conditions,
                                       data_type=data_type,
                                       method=impute_method,)

    # --- Group key: everything except the replicate suffix and the DataType field ---
    # Keeps the cell-line prefix so several cell lines give distinct groups
    # (WT_EGF_full vs BRAFS151A_EGF_full), matching pca_distance_heatmap().
    def _group_label(col):
        parts = _REP_RE.sub("", col).split("_")
        return "_".join([parts[0]] + parts[2:])

    groups = {}
    for col in cols:
        groups.setdefault(_group_label(col), []).append(col)
    group_order = list(groups)

    rep_df = None

    if centroid_space == "pca":
        # ---------------------------------------------------------------------------
        # Fit the PCA on the replicates, then average the coordinates.
        # ---------------------------------------------------------------------------
        mat = df[cols].replace(0, np.nan).T      # rows = samples, columns = sites
        mat = mat.dropna(axis=1)                 # drop sites missing in any sample

        X_scaled = StandardScaler().fit_transform(mat.values)
        n_comp = min(n_components, mat.shape[0], mat.shape[1])
        pca = PCA(n_components=n_comp, random_state=0)
        coords = pca.fit_transform(X_scaled)

        pc_cols = [f"PC{i + 1}" for i in range(n_comp)]
        rep_df = pd.DataFrame(coords, columns=pc_cols)
        rep_df["sample"] = mat.index.tolist()
        rep_df["group"] = rep_df["sample"].apply(_group_label)

        grouped = rep_df.groupby("group", sort=False)[pc_cols]
        centroid_df = grouped.median() if centroid_stat == "median" else grouped.mean()
        spread = rep_df.groupby("group", sort=False)[pc_cols].std(ddof=1)
        n_reps = rep_df.groupby("group", sort=False).size()

        if error_bars == "sem":
            spread = spread.div(np.sqrt(n_reps), axis=0)
        # A single-replicate group has an undefined spread; draw it as zero rather than
        # dropping the point, so the group stays visible and its n_reps=1 shows in the hover.
        spread = spread.fillna(0.0)

        keep = [g for g in group_order if g in centroid_df.index]
        centroid_df = centroid_df.reindex(keep)
        spread = spread.reindex(keep)
        n_reps = n_reps.reindex(keep)
    else:
        # ---------------------------------------------------------------------------
        # Average the intensities first, then fit the PCA on the group-level matrix.
        # ---------------------------------------------------------------------------
        vals = df[cols].replace(0, np.nan)
        agg = {}
        for grp, grp_cols in groups.items():
            sub = vals[grp_cols]
            agg[grp] = sub.median(axis=1) if centroid_stat == "median" else sub.mean(axis=1)
        # rows = sites, columns = groups  ->  transpose to (groups x sites)
        mat = pd.DataFrame(agg)[group_order].T
        mat = mat.dropna(axis=1)                 # drop sites missing in any GROUP

        X_scaled = StandardScaler().fit_transform(mat.values)
        n_comp = min(n_components, mat.shape[0], mat.shape[1])
        pca = PCA(n_components=n_comp, random_state=0)
        coords = pca.fit_transform(X_scaled)

        pc_cols = [f"PC{i + 1}" for i in range(n_comp)]
        centroid_df = pd.DataFrame(coords, columns=pc_cols, index=mat.index)
        spread = pd.DataFrame(0.0, index=centroid_df.index, columns=pc_cols)
        n_reps = pd.Series({g: len(c) for g, c in groups.items()}).reindex(centroid_df.index)

        # The replicates were averaged away before the PCA, so neither the spread nor the
        # individual points exist in this embedding.
        error_bars = None
        show_replicates = False

    # --- Metadata columns, derived from the group label ---
    centroid_df.index.name = "group"
    centroid_df = centroid_df.reset_index()
    centroid_df["n_reps"] = centroid_df["group"].map(n_reps).astype(int)

    suffix = "sem" if error_bars == "sem" else "sd"
    for pc in pc_cols:
        centroid_df[f"{pc}_{suffix}"] = centroid_df["group"].map(spread[pc])

    # group = "{cell_line}_{condition}_{timepoint}"; the condition label drops the cell line
    centroid_df["cell_line"] = centroid_df["group"].apply(lambda g: g.split("_")[0])
    centroid_df["condition"] = centroid_df["group"].apply(lambda g: "_".join(g.split("_")[1:]))
    centroid_df["timepoint"] = centroid_df["group"].apply(lambda g: g.split("_")[-1])

    def _stimulation_symbol(label):
        if "EGFnINS" in label:
            return "cross"
        elif "EGF" in label:
            return "diamond"
        elif "INS" in label:
            return "square"
        return "circle"

    if color_by == "cell_line":
        centroid_df["color_group"] = centroid_df["cell_line"]
    else:
        centroid_df["color_group"] = centroid_df["condition"]

    if symbol_by == "timepoint":
        centroid_df["symbol"] = centroid_df["timepoint"]
    elif symbol_by == "condition":
        centroid_df["symbol"] = centroid_df["condition"]
    else:
        centroid_df["symbol"] = centroid_df["condition"].apply(_stimulation_symbol)

    # --- Scatter: PC1 vs PC2 ---
    var_pct = pca.explained_variance_ratio_ * 100
    err_x = f"PC1_{suffix}" if error_bars is not None else None
    err_y = f"PC2_{suffix}" if error_bars is not None else None

    fig_scatter = px.scatter(centroid_df,
                             x="PC1",
                             y="PC2",
                             color="color_group",
                             symbol="symbol",
                             error_x=err_x,
                             error_y=err_y,
                             hover_name="group",
                             hover_data={"condition": True,
                                         "timepoint": True,
                                         "n_reps": True,
                                         "PC1": ":.2f",
                                         "PC2": ":.2f",
                                         "color_group": False,
                                         "symbol": False,},
                             title=title,
                             labels={"PC1": f"PC1 ({var_pct[0]:.1f}% var)",
                                     "PC2": f"PC2 ({var_pct[1]:.1f}% var)",
                                     "color_group": color_by,
                                     "symbol": symbol_by,},
                             width=figsize[0],
                             height=figsize[1],)
    fig_scatter.update_traces(marker=dict(size=14,
                                          line=dict(width=1.2, color="DarkSlateGrey")))

    # --- Optional faint replicate cloud behind the centroids ---
    if show_replicates and rep_df is not None:
        fig_scatter.add_trace(go.Scatter(x=rep_df["PC1"],
                                         y=rep_df["PC2"],
                                         mode="markers",
                                         name="replicates",
                                         text=rep_df["sample"],
                                         hoverinfo="text",
                                         marker=dict(size=5,
                                                     color="lightgrey",
                                                     line=dict(width=0)),))
        # keep the faint cloud underneath the centroids
        fig_scatter.data = fig_scatter.data[-1:] + fig_scatter.data[:-1]

    fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    # --- Variance explained bar chart ---
    var_df = pd.DataFrame({"Principal Component": pc_cols,
                           "Variance Explained (%)": var_pct,})
    fig_variance = px.bar(var_df,
                          x="Principal Component",
                          y="Variance Explained (%)",
                          title="Variance explained per PC",
                          text=var_df["Variance Explained (%)"].round(1).astype(str) + "%",
                          color="Variance Explained (%)",
                          color_continuous_scale="Blues",
                          width=800,
                          height=450,)
    fig_variance.update_traces(textposition="outside")
    fig_variance.update_layout(coloraxis_showscale=False)

    return fig_scatter, fig_variance, centroid_df


def umap_plot_interactive(
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:abs",
    impute=True,
    impute_method="mean",
    n_neighbors=15,
    min_dist=0.1,
    random_state=42,
    color_by="condition",
    symbol_by="stimulation",
    figsize=(1000, 800),
    title="UMAP of replicate samples",
):
    """
    Interactive Plotly UMAP scatter plot of replicate samples.

    Samples (replicates) are the observations; phosphosites are the features.
    This is the UMAP equivalent of pca_plot_interactive(): the same matrix is
    embedded with UMAP instead of PCA.

    Points are coloured according to `color_by` and shaped according to
    `symbol_by`. By default colour = condition×timepoint group and marker =
    stimulation type (EGF = diamond, INS = square, EGFnINS = cross,
    controls = circle). For the mutant datasets (only EGF stimulation, several
    cell lines) the useful combination is color_by="cell_line",
    symbol_by="timepoint": every point coloured by its cell line and shaped by
    its timepoint. With the default symbol_by="stimulation" the mutant samples
    would all share one marker (all EGF), hiding the timepoints.

    NOTE — identical/duplicated samples do NOT co-locate in UMAP.
    UMAP is a stochastic, graph-based force-directed layout: every sample is a
    separate node, and negative sampling (repulsion) can push even byte-for-byte
    identical points apart, regardless of `random_state`. In this project the
    `full` and `starve` timepoints are duplicated across the EGF/INS/EGFnINS
    conditions (they are the same physical samples), so they will appear
    SEPARATED here even though their feature vectors are identical. This is an
    artifact of the algorithm, not a data or imputation problem. To check that
    replicates of a timepoint agree (i.e. that identical samples overlap), use
    pca_plot_interactive() instead — PCA is a deterministic linear projection
    that maps identical vectors to the exact same coordinate. Use UMAP only for
    exploring non-linear grouping structure, not for exact-overlap QC.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string for replicate columns (default "raw:abs").
        impute: if True run impute_missing_replicates() before UMAP (default True).
        impute_method: "mean" or "median", passed to impute_missing_replicates().
        n_neighbors: UMAP n_neighbors parameter — controls local vs global structure
                     (default 15; lower = more local detail).
        min_dist: UMAP min_dist parameter — controls point packing in the embedding
                  (default 0.1; lower = tighter clusters).
        random_state: random seed for reproducibility (default 42).
        color_by: "condition" (default) — colour by condition×timepoint group;
                  "cell_line" — colour by cell-line prefix.
        symbol_by: what the marker shape encodes:
                   "stimulation" (default) — EGF/INS/EGFnINS/control marker;
                   "timepoint" — one marker per timepoint (full, starve, 2, ...);
                   "condition" — one marker per condition×timepoint group.
        figsize: (width, height) in pixels for the Plotly figure (default (1000, 800)).
        title: figure title.

    Returns:
        fig_scatter: Plotly Figure — UMAP1 vs UMAP2 interactive scatter.
        umap_df: DataFrame with UMAP coordinates and sample metadata.
    """
    import umap as umap_lib

    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    # --- Column selection ---
    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type,
                             conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    # --- Optional imputation ---
    if impute:
        df = impute_missing_replicates(df, cell_lines=cell_lines, conditions=conditions,
                                       data_type=data_type, method=impute_method)

    # --- Build (samples × sites) matrix; drop sites still fully missing ---
    mat = df[cols].replace(0, np.nan).T      # rows = samples, columns = sites
    mat = mat.dropna(axis=1)

    # --- StandardScaler + UMAP ---
    X_scaled = StandardScaler().fit_transform(mat.values)
    reducer = umap_lib.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    coords = reducer.fit_transform(X_scaled)

    # --- Build metadata DataFrame ---
    umap_df = pd.DataFrame(coords, columns=["UMAP1", "UMAP2"])
    umap_df["sample"] = mat.index.tolist()

    def _cond_label(col):
        base = _REP_RE.sub("", col)
        return "_".join(base.split("_")[2:])

    def _timepoint_label(col):
        # Timepoint is the last token of the base name, e.g. WT_raw:abs_EGF_2 -> "2"
        base = _REP_RE.sub("", col)
        return base.split("_")[-1]

    def _stimulation_symbol(label):
        if "EGFnINS" in label:
            return "cross"
        elif "EGF" in label:
            return "diamond"
        elif "INS" in label:
            return "square"
        return "circle"

    umap_df["condition"] = umap_df["sample"].apply(_cond_label)
    umap_df["timepoint"] = umap_df["sample"].apply(_timepoint_label)

    if color_by == "cell_line":
        def _cell_label(col):
            for cell in cell_lines:
                if col.startswith(cell):
                    return cell
            return "unknown"
        umap_df["color_group"] = umap_df["sample"].apply(_cell_label)
    else:
        umap_df["color_group"] = umap_df["condition"]

    # Marker shape encodes whatever symbol_by selects
    if symbol_by == "timepoint":
        umap_df["symbol"] = umap_df["timepoint"]
    elif symbol_by == "condition":
        umap_df["symbol"] = umap_df["condition"]
    else:  # "stimulation" (default)
        umap_df["symbol"] = umap_df["condition"].apply(_stimulation_symbol)

    # --- Scatter: UMAP1 vs UMAP2 ---
    fig_scatter = px.scatter(
        umap_df,
        x="UMAP1", y="UMAP2",
        color="color_group",
        symbol="symbol",
        hover_name="sample",
        hover_data={"condition": True, "timepoint": True,
                    "UMAP1": ":.2f", "UMAP2": ":.2f",
                    "color_group": False, "symbol": False},
        title=title,
        labels={"color_group": color_by, "symbol": symbol_by},
        width=figsize[0], height=figsize[1],
    )
    fig_scatter.update_traces(marker=dict(size=12, line=dict(width=1.2, color="DarkSlateGrey")))
    fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    return fig_scatter, umap_df


def pca_distance_heatmap(
    df,
    cell_lines=None,
    conditions=None,
    data_type="raw:abs",
    impute=True,
    impute_method="mean",
    n_pca_components=3,
    centroid_stat="median",
    zmax=None,
    figsize=(600, 600),
    title="Distance between conditions (PCA centroid)",
):
    """
    Heatmap of pairwise Euclidean distances between condition centroids in PCA space.

    For each condition×timepoint group (e.g. EGF_2, INS_10), the median (or mean)
    of the replicate positions in 3D PCA space is computed as the centroid.
    The distance matrix between all centroids is displayed as a colour-scaled
    heatmap, ordered biologically (full → starve → stimulation timepoints per
    condition). Tight clustering of full/starve and increasing distance to
    stimulated timepoints is the expected result.

    Based on the "PLOT HEAT MAPS" blocks in notebooks/02_qc/PCA.ipynb,
    adapted to the project naming convention.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string for replicate columns, default "raw:abs".
        impute: if True run impute_missing_replicates() before PCA (default True).
        impute_method: "mean" or "median", passed to impute_missing_replicates().
        n_pca_components: number of PCs used to compute centroid distances (default 3).
        centroid_stat: "median" (default) or "mean" — statistic for centroid computation.
        zmax: colour scale ceiling; None auto-scales.
        figsize: (width, height) in pixels for the Plotly figure.
        title: figure title.

    Returns:
        fig: Plotly Figure — distance heatmap.
        dist_df: DataFrame — the ordered distance matrix.
        pca_df: DataFrame — raw PC coordinates with condition metadata.
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    # --- Column selection ---
    cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=data_type,
                             conditions=conditions)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}")

    # --- Optional imputation ---
    if impute:
        df = impute_missing_replicates(df, cell_lines=cell_lines, conditions=conditions,
                                       data_type=data_type, method=impute_method)

    # --- Build (samples × sites) matrix; drop sites still missing ---
    mat = df[cols].replace(0, np.nan).T
    mat = mat.dropna(axis=1)

    # --- StandardScaler + PCA ---
    X_scaled = StandardScaler().fit_transform(mat.values)
    n_comp = min(n_pca_components, mat.shape[0], mat.shape[1])
    pca = PCA(n_components=n_comp, random_state=0)
    coords = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(
        coords,
        columns=[f"PC{i + 1}" for i in range(n_comp)],
    )
    pca_df["sample"] = mat.index.tolist()

    # Condition label: strip replicate suffix and data-type field (index 1),
    # but keep the cell-line prefix (index 0) so that multiple cell lines
    # produce distinct labels (e.g. WT_EGF_full vs BRAFS151A_EGF_full).
    def _make_label(col):
        parts = _REP_RE.sub("", col).split("_")
        # parts[0] = cell_line, parts[1] = data_type:subtype, parts[2:] = condition+timepoint
        return "_".join([parts[0]] + parts[2:])

    pca_df["condition"] = pca_df["sample"].apply(_make_label)

    # --- Centroids per condition group ---
    pc_cols = [f"PC{i + 1}" for i in range(n_comp)]
    if centroid_stat == "median":
        centroids = pca_df.groupby("condition")[pc_cols].median()
    else:
        centroids = pca_df.groupby("condition")[pc_cols].mean()

    # --- Pairwise Euclidean distances ---
    dist_values = squareform(pdist(centroids.values, metric="euclidean"))
    dist_df_full = pd.DataFrame(dist_values, index=centroids.index, columns=centroids.index)

    # --- Biological order: preserve original column order, deduplicate ---
    seen = {}
    for col in cols:
        label = _make_label(col)
        seen[label] = None
    # Keep only labels that ended up in centroids (some may be dropped if all-NaN)
    custom_order = [lbl for lbl in seen if lbl in dist_df_full.index]

    dist_df = dist_df_full.loc[custom_order, custom_order]

    # --- Plot ---
    fig = px.imshow(
        dist_df,
        text_auto=".0f",
        zmin=0,
        zmax=zmax,
        color_continuous_scale="Blues",
        title=title,
        width=figsize[0],
        height=figsize[1],
    )
    fig.update_layout(
        xaxis_title="Condition",
        yaxis_title="Condition",
    )

    return fig, dist_df, pca_df


##############################################################################
# Section 3: Normalization QC
##############################################################################

def normalization_boxplots(
    df,
    cell_lines=None,
    conditions=None,
    raw_data_type="raw:abs",
    norm_data_type="log2:abs",
    bins=80,
    figsize=(12, 5),
    title="Before vs after normalization",
):
    """
    Side-by-side overlaid step histograms comparing intensity distributions before and after
    normalization. One outline histogram per sample; all samples overlaid on each panel.

    After normalization the histogram peaks should align across samples.
    Raw intensities are log2-transformed for visual comparison.

    Args:
        df: DataFrame containing both raw and normalized columns.
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        raw_data_type: data-type string for pre-normalization intensities (default "raw:abs").
        norm_data_type: data-type string for post-normalization intensities (default "log2:abs").
        bins: number of histogram bins (default 80).
        figsize: (width, height).
        title: suptitle.

    Returns:
        fig, (ax_raw, ax_norm)
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    def _get_rep_cols(dtype):
        c = ColumnSpec.select(df, cell_lines=cell_lines, data_type=dtype, conditions=conditions)
        return [x for x in c if _is_replicate_col(x)]

    raw_cols = _get_rep_cols(raw_data_type)
    norm_cols = _get_rep_cols(norm_data_type)

    fig, (ax_raw, ax_norm) = plt.subplots(1, 2, figsize=figsize)
    palette = plt.cm.tab20.colors

    def _draw(ax, cols, label, log_transform=False):
        if not cols:
            ax.set_title(f"No columns for {label}")
            return
        vals = df[cols].copy().replace(0, np.nan)
        if log_transform:
            vals = np.log2(vals + 1)
        short_labels = [re.sub(r"_(?:raw|log2):[a-z]+_", "_", c) for c in cols]
        for i, (col, slabel) in enumerate(zip(cols, short_labels)):
            data = vals[col].dropna().values
            ax.hist(data, bins=bins, histtype="step", linewidth=1.2,
                    color=palette[i % len(palette)], label=slabel, density=True)
        ax.set_xlabel("log2 intensity" if (log_transform or "log2" in label) else "Intensity")
        ax.set_ylabel("Density")
        ax.set_title(f"{label}{'  [log2-transformed]' if log_transform else ''}")
        ax.legend(fontsize=6, ncol=max(1, len(cols) // 20), loc="upper right")
        ax.grid(axis="both", alpha=0.3)

    _draw(ax_raw, raw_cols, raw_data_type, log_transform=("log2" not in raw_data_type))
    _draw(ax_norm, norm_cols, norm_data_type)

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig, (ax_raw, ax_norm)


def cv_before_after_normalization(
    df,
    cell_lines=None,
    conditions=None,
    raw_cv_type="raw:cv",
    norm_sd_type="log2:sd",
    cv_threshold=30.0,
    figsize=None,
    title="CV / SD before vs after normalization",
):
    """
    Violin plots comparing dispersion before (raw:cv) and after (log2:sd) normalization.

    Normalization should reduce inter-replicate variability without collapsing
    biologically meaningful differences between conditions/timepoints.

    Args:
        df: DataFrame with CV and SD columns.
        cell_lines: list of cell-line prefixes.
        conditions: list of condition substrings.
        raw_cv_type: data-type string for raw CV (default "raw:cv").
        norm_sd_type: data-type string for post-normalization SD (default "log2:sd").
        cv_threshold: reference line value.
        figsize: (width, height).
        title: suptitle.

    Returns:
        fig, (ax_before, ax_after)
    """
    if cell_lines is None:
        cell_lines = []
    if conditions is None:
        conditions = []

    raw_cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=raw_cv_type,
                                 conditions=conditions)
    norm_cols = ColumnSpec.select(df, cell_lines=cell_lines, data_type=norm_sd_type,
                                  conditions=conditions)

    n = max(len(raw_cols), len(norm_cols), 1)
    if figsize is None:
        figsize = (max(10, n * 0.55 * 2), 5)

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=figsize)

    def _draw(ax, cols, label, threshold):
        if not cols:
            ax.set_title(f"No columns for {label}")
            return
        melted = (
            df[cols].replace(0, np.nan)
            .melt(var_name="column", value_name="value")
            .dropna()
        )
        melted["tp"] = melted["column"].apply(lambda c: c.rsplit("_", 1)[-1])
        tp_order = list(dict.fromkeys(melted["tp"]))
        sns.violinplot(data=melted, x="tp", y="value", hue="tp", ax=ax, inner="box",
                       palette="Set2", cut=0, order=tp_order, legend=False)
        ax.axhline(threshold, color="crimson", linestyle="--", linewidth=1.2,
                   label=f"Threshold {threshold:.0f}")
        ax.legend(fontsize=8)
        ax.set_title(label)
        ax.set_xlabel("Timepoint")
        ax.set_ylabel("Value")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    _draw(ax_before, raw_cols, f"Before normalization ({raw_cv_type})", cv_threshold)
    _draw(ax_after, norm_cols, f"After normalization ({norm_sd_type})", cv_threshold)

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig, (ax_before, ax_after)


##############################################################################
# Section 4: Comparing datasets
##############################################################################

def venn_diagrams(
    data_frames: list,
    labels: list,
    colors: list,
    title: str,
    column_to_compare: str = "site",
):
    """
    Venn diagram of identifier overlap across 2 or 3 DataFrames.

    Args:
        data_frames: list of 2 or 3 DataFrames.
        labels: list of set labels matching data_frames.
        colors: list of colours matching data_frames.
        title: figure title.
        column_to_compare: column whose unique values define set membership (default "site").

    Returns:
        fig, ax
    """
    n = len(data_frames)
    if n not in (2, 3):
        raise ValueError("venn_diagrams supports exactly 2 or 3 DataFrames.")

    sets = [set(df[column_to_compare].dropna().tolist()) for df in data_frames]

    fig, ax = plt.subplots(figsize=(6, 4))
    if n == 2:
        venn2(subsets=[sets[0], sets[1]], set_labels=labels, set_colors=colors, ax=ax)
    else:
        venn3(subsets=[sets[0], sets[1], sets[2]], set_labels=labels, set_colors=colors, ax=ax)

    ax.set_title(title)
    fig.tight_layout()
    plt.show()
    return fig, ax


def overlap_summary(
    data_frames: list,
    labels: list,
    column_to_compare: str = "site",
) -> pd.DataFrame:
    """
    Pairwise overlap statistics between all dataset pairs.

    Args:
        data_frames: list of DataFrames.
        labels: list of names matching data_frames.
        column_to_compare: column whose unique values define set membership (default "site").

    Returns:
        DataFrame with columns:
            dataset_A, dataset_B, n_A, n_B, n_overlap,
            pct_A_in_B (% of A found in B),
            pct_B_in_A (% of B found in A)
    """
    sets = [set(df[column_to_compare].dropna().tolist()) for df in data_frames]
    rows = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            overlap = a & b
            rows.append({
                "dataset_A": labels[i],
                "dataset_B": labels[j],
                "n_A": len(a),
                "n_B": len(b),
                "n_overlap": len(overlap),
                "pct_A_in_B": round(len(overlap) / len(a) * 100, 1) if a else 0.0,
                "pct_B_in_A": round(len(overlap) / len(b) * 100, 1) if b else 0.0,
            })
    return pd.DataFrame(rows)


##############################################################################
# Section 5: Differential statistics (limma results)
##############################################################################

# Default colour per stimulation condition, so the same condition keeps the same
# colour across every plot in this section.
_CONDITION_COLORS = {"EGF": "tab:blue",
                     "INS": "tab:orange",
                     "EGFnINS": "tab:green",}


def _order_timepoints(labels,):
    """
    Sort timepoint labels into the experimental order used everywhere in the project.

    'full' and 'starve' are qualitative and come first (in that order); every remaining
    label that parses as a number is sorted numerically, so 90 lands after 15 instead of
    between 15 and 2 as a string sort would put it. Labels that are neither are appended
    alphabetically rather than dropped.

    Args:
        labels: iterable of timepoint labels, e.g. ["90", "2", "full", "10"].

    Returns:
        List of the unique labels in experimental order.

    """
    labels = list(dict.fromkeys(labels,))
    head = [t for t in ("full", "starve",) if t in labels]
    numeric = sorted([t for t in labels if t not in ("full", "starve",)
                      and str(t).replace(".", "", 1,).isdigit()],
                     key=float,)
    other = sorted([t for t in labels if t not in head and t not in numeric],)
    return head + numeric + other


def _limma_columns(df,
                   cell_line,
                   condition,
                   data_type,
                   exclude_full,
                   ):
    """
    Select the limma columns of one data type for one cell line × condition.

    Thin wrapper over `ColumnSpec.select` that also returns the timepoint label of each
    column, so callers never have to parse column names themselves.

    Args:
        df: DataFrame carrying the merged limma columns.
        cell_line: cell-line prefix, e.g. "WT".
        condition: condition token without underscores, e.g. "EGF".
        data_type: limma data type, e.g. "log2:limmaFC" or "log2:FDR".
        exclude_full: if True, drop the 'full' timepoint.

    Returns:
        Tuple (columns, timepoints): the matching column names and their timepoint labels,
        both ordered by `_order_timepoints`.

    """
    cols = ColumnSpec.select(df,
                             cell_lines=[cell_line],
                             data_type=data_type,
                             conditions=[f"_{condition}_"],
                             exclude_full=exclude_full,)
    if not cols:
        available = sorted({c.split("_")[1] for c in df.columns if "_" in c and ":" in c},)
        raise ValueError(f"No '{data_type}' columns found for {cell_line} / {condition}. "
                         f"Data types present in the DataFrame: {available}. "
                         f"Have the limma results been merged in "
                         f"(merge_limma_results in src/transformations.py)?")

    by_tp = {c.split("_")[3]: c for c in cols}
    timepoints = _order_timepoints(by_tp.keys(),)
    return [by_tp[t] for t in timepoints], timepoints


def _responsive_mask(df,
                     cell_line,
                     condition,
                     method="omnibus",
                     fdr_threshold=0.05,
                     min_fc=None,
                     fc_type="log2:limmaFC",
                     fdr_type="log2:FDR",
                     omnibus_type="log2:FFDR",
                     exclude_full=True,
                     ):
    """
    Flag the sites that limma calls responsive in one stimulation condition.

    Two definitions are available. Both ask "does this site respond to this stimulation",
    and differ only in how the timepoints are combined into one call — neither set contains
    the other.

    `method="omnibus"` reads the moderated *F*-test column
    `{cell_line}_{omnibus_type}_{condition}_omnibus`. Upstream, limma fits one linear model
    per site (`log2:abs ~ group + plex`) and tests that condition's timepoint contrasts
    *jointly* against starve — H0 is that the whole time course is flat. Being one test per
    site, BH runs over sites only and the FDR means what it says. It pools evidence across
    timepoints, so a consistent moderate change at several timepoints can pass while every
    individual *t*-test fails; the flip side is that a lone sharp spike is diluted across
    the contrasts and is *less* likely to pass than its own single-timepoint *t*-test. Note
    that `limma_for_pvalues.rmd` builds this F over the stimulation timepoints only, so
    `exclude_full` has no effect on this branch (it still applies to `min_fc`).

    `method="any_timepoint"` calls a site responsive if any single-timepoint moderated
    *t*-test passes. Each contrast is BH-corrected across sites separately, so the OR over
    timepoints has no joint error control: for m timepoints the union's false-positive rate
    lies between the nominal cutoff and ~1-(1-cutoff)^m — closer to the low end, since
    consecutive timepoints are strongly correlated, but not the nominal value. The count
    therefore grows with the size of the timepoint grid and is not comparable across
    datasets with different schedules. What it buys is sensitivity to single-timepoint
    transients. Use it as a diagnostic against the omnibus, not as the reported number.

    `min_fc` adds an effect-size requirement on top of significance: the largest |limmaFC|
    across the included timepoints must reach the threshold. Significance alone says the
    change is reproducible, not that it is large.

    Sites limma did not test (too few plexes) carry NaN and are never counted as
    responsive; they are reported separately through the `tested` mask so that percentages
    can be given against the tested set rather than against rows that never had a chance.

    Args:
        df: DataFrame carrying the merged limma columns.
        cell_line: cell-line prefix, e.g. "WT".
        condition: condition token without underscores, e.g. "EGF".
        method: "omnibus" or "any_timepoint" (see above).
        fdr_threshold: FDR cutoff applied to the chosen statistic.
        min_fc: optional minimum |log2 fold change| at the site's strongest timepoint.
        fc_type: data type of the limma fold-change columns.
        fdr_type: data type of the per-timepoint FDR columns.
        omnibus_type: data type of the omnibus F-test FDR columns.
        exclude_full: if True, ignore the 'full' timepoint everywhere in this call.

    Returns:
        Tuple (responsive, tested): two boolean Series aligned to `df.index`.

    """
    if method not in ("omnibus", "any_timepoint",):
        raise ValueError(f"_responsive_mask: method must be 'omnibus' or 'any_timepoint', "
                         f"got '{method}'.")

    if method == "omnibus":
        col = f"{cell_line}_{omnibus_type}_{condition}_omnibus"
        if col not in df.columns:
            omnibus_cols = [c for c in df.columns if "omnibus" in c]
            raise ValueError(f"Omnibus column '{col}' not found. Omnibus columns present: "
                             f"{omnibus_cols}. Use method='any_timepoint' to call "
                             f"responsiveness from the per-timepoint FDR columns instead.")
        tested = df[col].notna()
        responsive = df[col] < fdr_threshold
    else:
        fdr_cols, _ = _limma_columns(df, cell_line, condition, fdr_type, exclude_full,)
        tested = df[fdr_cols].notna().any(axis=1,)
        responsive = (df[fdr_cols] < fdr_threshold).any(axis=1,)

    if min_fc is not None:
        fc_cols, _ = _limma_columns(df, cell_line, condition, fc_type, exclude_full,)
        responsive = responsive & (df[fc_cols].abs().max(axis=1,) >= min_fc)

    return responsive.fillna(False,).astype(bool,), tested


def limma_hit_counts(df,
                     fdr_columns,
                     fc_tag="",
                     fdr=0.05,
                     min_abs_fc=1.0,
                     ):
    """
    Count tested and significant features for each limma contrast, one row per cell line.

    Works for any contrast family whose columns follow
    {cell_line}_log2:FDR{tag}_{condition}_{timepoint} with a matching
    {cell_line}_log2:limmaFC{tag}_{condition}_{timepoint}, e.g. timepoint vs starve (tag '') or
    mutant vs WT (tag 'vsWT', proteome limma). NaN = not tested, so `tested` counts non-missing FDRs.

    Args:
        df: table carrying the limma columns.
        fdr_columns: FDR columns to summarise, e.g. ['WT_log2:FDR_EGF_15', ...].
        fc_tag: tag between 'limmaFC' and the condition in the fold-change column ('' or 'vsWT').
        fdr: FDR threshold.
        min_abs_fc: |log2 FC| threshold for the stricter count.

    Returns:
        DataFrame indexed by cell line, with a (count, timepoint) column MultiIndex: tested,
        FDR<fdr, and FDR<fdr & |FC|>=min_abs_fc for every timepoint.

    """
    rows = {}
    for col in fdr_columns:
        cell_line, _, condition, timepoint = col.split("_")
        fc_col = f"{cell_line}_log2:limmaFC{fc_tag}_{condition}_{timepoint}"
        significant = df[col] < fdr
        rows[(cell_line, timepoint)] = {"tested": int(df[col].notna().sum()),
                                        f"FDR<{fdr:g}": int(significant.sum()),
                                        f"FDR<{fdr:g} & |FC|>={min_abs_fc:g}":
                                            int((significant & (df[fc_col].abs() >= min_abs_fc)).sum()),}
    table = pd.DataFrame(rows).T.unstack(level=1)
    timepoints = _order_timepoints(table.columns.get_level_values(1))
    cell_lines = list(dict.fromkeys(c.split("_")[0] for c in fdr_columns))
    return table.reindex(index=cell_lines,
                         columns=pd.MultiIndex.from_product([table.columns.levels[0], timepoints]),)


def limma_peak_timepoints(df,
                          cell_line="WT",
                          conditions=("EGF", "INS", "EGFnINS",),
                          fdr_threshold=0.05,
                          responsive="omnibus",
                          min_fc=None,
                          exclude_full=True,
                          split_direction=False,
                          fc_type="log2:limmaFC",
                          fdr_type="log2:FDR",
                          omnibus_type="log2:FFDR",
                          figsize=(9, 4.5),
                          title="Timepoint of peak response (limma)",
                          ax=None,
                          ):
    """
    When do the responsive sites peak? One bar per timepoint, per stimulation condition.

    For every site the peak is the timepoint with the largest **absolute** limma fold
    change, so a strong dephosphorylation counts as a peak exactly like a strong
    phosphorylation — the question is where the response is strongest, not in which
    direction it goes. `split_direction=True` then splits each bar into up- and
    down-regulated peaks, which is the cheap way to see whether a timepoint is dominated
    by one direction.

    Only sites limma calls responsive in that condition enter the count
    (`responsive=None` counts every tested site instead). This matters: a non-responding
    site still has a largest-|FC| timepoint, driven entirely by noise, and including those
    fills the plot with a flat background that hides the real timing distribution.

    The peak is read off the limma moderated fold changes rather than `log2:FC`, so it is
    the same quantity the p-values were computed on. Ties — exactly equal |FC| at two
    timepoints — go to the earlier timepoint; they are vanishingly rare on continuous data.

    Args:
        df: DataFrame carrying the merged limma columns.
        cell_line: cell-line prefix, e.g. "WT".
        conditions: condition token or list of tokens to plot, e.g. "EGF" or
            ("EGF", "INS", "EGFnINS"). Plotted as grouped bars in the given order.
        fdr_threshold: FDR cutoff defining responsiveness.
        responsive: "omnibus" (one moderated F-test per condition), "any_timepoint" (OR of
            the per-timepoint moderated t-tests), or None to use every site limma tested.
            See `_responsive_mask` for what separates the two — the omnibus is stricter on
            single-timepoint transients, which is exactly the population this plot is
            about, so it is worth checking the timing distribution under both.
        min_fc: optional minimum |log2 fold change| for a site to be counted.
        exclude_full: if True, the 'full' timepoint is excluded both from the peak search
            and from the plot — normally what you want, since 'full' is a separate
            culture condition and not a point on the stimulation time course.
        split_direction: if True, stack each bar into peaks with a positive vs negative
            fold change.
        fc_type: data type of the limma fold-change columns.
        fdr_type: data type of the per-timepoint FDR columns.
        omnibus_type: data type of the omnibus F-test FDR columns.
        figsize: (width, height) of the figure.
        title: figure title.
        ax: optional Axes to draw into; created if None.

    Returns:
        Tuple (peak_table, fig, ax):
            peak_table: timepoints (rows) × conditions (columns) counts of sites peaking
                there, with `{condition}_pct` columns giving the percentage within that
                condition's counted set, and `{condition}_up` / `{condition}_down`
                columns when `split_direction=True`.
            fig, ax: the figure and its Axes.

    """
    if isinstance(conditions, str,):
        conditions = [conditions]
    conditions = list(conditions,)

    counts = {}
    up_counts = {}
    down_counts = {}
    totals = {}
    all_timepoints = []

    for cond in conditions:
        fc_cols, timepoints = _limma_columns(df, cell_line, cond, fc_type, exclude_full,)
        all_timepoints.extend(timepoints,)

        if responsive is None:
            _, keep = _responsive_mask(df,
                                       cell_line,
                                       cond,
                                       method="any_timepoint",
                                       fdr_threshold=fdr_threshold,
                                       fdr_type=fdr_type,
                                       exclude_full=exclude_full,)
        else:
            keep, _ = _responsive_mask(df,
                                       cell_line,
                                       cond,
                                       method=responsive,
                                       fdr_threshold=fdr_threshold,
                                       min_fc=min_fc,
                                       fc_type=fc_type,
                                       fdr_type=fdr_type,
                                       omnibus_type=omnibus_type,
                                       exclude_full=exclude_full,)

        # Rows with no fold change at all have no peak to report.
        sub = df.loc[keep, fc_cols].dropna(how="all",)
        if sub.empty:
            counts[cond] = pd.Series(0, index=timepoints,)
            up_counts[cond] = pd.Series(0, index=timepoints,)
            down_counts[cond] = pd.Series(0, index=timepoints,)
            totals[cond] = 0
            continue

        peak_col = sub.abs().idxmax(axis=1,)
        peak_tp = peak_col.str.split("_",).str[3]
        peak_value = pd.Series([sub.at[i, c] for i, c in peak_col.items()],
                               index=peak_col.index,)

        counts[cond] = peak_tp.value_counts().reindex(timepoints,).fillna(0,).astype(int,)
        up_counts[cond] = (peak_tp[peak_value > 0].value_counts()
                           .reindex(timepoints,).fillna(0,).astype(int,))
        down_counts[cond] = (peak_tp[peak_value <= 0].value_counts()
                             .reindex(timepoints,).fillna(0,).astype(int,))
        totals[cond] = int(len(sub,))

    timepoints = _order_timepoints(all_timepoints,)
    peak_table = pd.DataFrame({c: counts[c].reindex(timepoints,).fillna(0,).astype(int,)
                               for c in conditions},
                              index=timepoints,)
    peak_table.index.name = "timepoint"
    for cond in conditions:
        peak_table[f"{cond}_pct"] = (100 * peak_table[cond] / max(totals[cond], 1,))
        if split_direction:
            peak_table[f"{cond}_up"] = up_counts[cond].reindex(timepoints,).fillna(0,).astype(int,)
            peak_table[f"{cond}_down"] = down_counts[cond].reindex(timepoints,).fillna(0,).astype(int,)

    label = ("all limma-tested sites" if responsive is None
             else f"sites responsive by {responsive} FDR < {fdr_threshold}"
                  + (f" and |log2FC| >= {min_fc}" if min_fc is not None else ""))
    print(f"Timepoint of peak |limma fold change| — {label}:")
    for cond in conditions:
        print(f"  {cond}: {totals[cond]} sites counted")
    print(peak_table.round(1,).to_string())

    # --- Figure ---
    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize,)
    else:
        fig = ax.get_figure()

    x = np.arange(len(timepoints),)
    width = 0.8 / len(conditions,)
    for i, cond in enumerate(conditions,):
        offset = (i - (len(conditions,) - 1) / 2) * width
        color = _CONDITION_COLORS.get(cond, f"C{i}",)
        if split_direction:
            ax.bar(x + offset,
                   peak_table[f"{cond}_up"],
                   width=width,
                   color=color,
                   edgecolor="white",
                   label=f"{cond} (up)",)
            ax.bar(x + offset,
                   peak_table[f"{cond}_down"],
                   width=width,
                   bottom=peak_table[f"{cond}_up"],
                   color=color,
                   alpha=0.45,
                   edgecolor="white",
                   hatch="//",
                   label=f"{cond} (down)",)
        else:
            ax.bar(x + offset,
                   peak_table[cond],
                   width=width,
                   color=color,
                   edgecolor="white",
                   label=f"{cond} (n={totals[cond]})",)
        for xi, (n, pct) in zip(x + offset,
                                zip(peak_table[cond], peak_table[f"{cond}_pct"],),):
            if n > 0:
                ax.text(xi,
                        n,
                        f"{pct:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=90 if len(conditions,) > 2 else 0,)

    ax.set_xticks(x,)
    ax.set_xticklabels(timepoints,)
    ax.set_xlabel("Timepoint of peak |limma log2 fold change| (min)")
    ax.set_ylabel("Number of sites")
    ax.set_ylim(0, peak_table[conditions].to_numpy().max() * 1.18 or 1,)
    ax.set_title(f"{title}\n{label}", fontsize=10,)
    ax.legend(frameon=False, fontsize=8,)
    ax.grid(axis="y", alpha=0.3,)

    if create_fig:
        fig.tight_layout()
    return peak_table, fig, ax


def limma_responsive_sites(df,
                           cell_line="WT",
                           conditions=("EGF", "INS", "EGFnINS",),
                           fdr_threshold=0.05,
                           method="omnibus",
                           min_fc=None,
                           exclude_full=True,
                           fc_type="log2:limmaFC",
                           fdr_type="log2:FDR",
                           omnibus_type="log2:FFDR",
                           figsize=(11, 4.5),
                           title="Responsive sites (limma)",
                           axes=None,
                           ):
    """
    How many sites respond to each stimulation, and how much of the dataset responds at all.

    The left panel counts the responsive sites per condition plus an 'any condition' bar;
    the right panel counts how many conditions each site responds in (0, 1, 2, 3), so the
    height of the '0' bar is the unresponsive remainder of the dataset and everything to
    its right is the responsive fraction, split by how specific the response is.

    Two denominators are reported and they are not interchangeable. Sites limma could not
    test — detected in too few plexes — carry NaN and can never be called responsive, so a
    percentage taken over all rows understates the response rate by however large that
    untested group is. Both are printed; the plot labels use the percentage of all sites
    and the panel titles state the tested count.

    Args:
        df: DataFrame carrying the merged limma columns.
        cell_line: cell-line prefix, e.g. "WT".
        conditions: condition token or list of tokens, e.g. ("EGF", "INS", "EGFnINS").
        fdr_threshold: FDR cutoff defining responsiveness.
        method: "omnibus" (one moderated F-test per condition, recommended) or
            "any_timepoint" (OR of the per-timepoint moderated t-tests). See
            `_responsive_mask` for what separates them — the choice changes the size of the
            responsive set and, for "any_timepoint", makes it depend on how many timepoints
            the experiment has.
        min_fc: optional minimum |log2 fold change| at the site's strongest timepoint.
        exclude_full: if True, the 'full' timepoint is ignored. This matters for
            method="any_timepoint" (where a 'full' FDR column exists and would count a
            culture-condition difference as a stimulation response) and for `min_fc`; the
            omnibus F was already fitted on the stimulation timepoints only.
        fc_type: data type of the limma fold-change columns.
        fdr_type: data type of the per-timepoint FDR columns.
        omnibus_type: data type of the omnibus F-test FDR columns.
        figsize: (width, height) of the figure.
        title: figure suptitle.
        axes: optional array of two Axes to draw into; created if None.

    Returns:
        Tuple (responsive_table, specificity_table, fig, axes):
            responsive_table: one row per condition plus an 'any condition' row, with the
                number of sites tested, the number responsive, and that number as a
                percentage of all sites and of the tested sites.
            specificity_table: one row per number of conditions a site responds in, with
                counts and percentages of all sites.
            fig, axes: the figure and its two Axes.

    """
    if isinstance(conditions, str,):
        conditions = [conditions]
    conditions = list(conditions,)

    n_total = len(df,)
    masks = {}
    tested = {}
    for cond in conditions:
        masks[cond], tested[cond] = _responsive_mask(df,
                                                     cell_line,
                                                     cond,
                                                     method=method,
                                                     fdr_threshold=fdr_threshold,
                                                     min_fc=min_fc,
                                                     fc_type=fc_type,
                                                     fdr_type=fdr_type,
                                                     omnibus_type=omnibus_type,
                                                     exclude_full=exclude_full,)

    mask_df = pd.DataFrame(masks,)
    tested_df = pd.DataFrame(tested,)
    any_responsive = mask_df.any(axis=1,)
    any_tested = tested_df.any(axis=1,)

    rows = []
    for cond in conditions:
        n_tested = int(tested[cond].sum(),)
        n_resp = int(masks[cond].sum(),)
        rows.append({"condition": cond,
                     "n_tested": n_tested,
                     "n_responsive": n_resp,
                     "pct_of_all": 100 * n_resp / max(n_total, 1,),
                     "pct_of_tested": 100 * n_resp / max(n_tested, 1,),})
    rows.append({"condition": "any condition",
                 "n_tested": int(any_tested.sum(),),
                 "n_responsive": int(any_responsive.sum(),),
                 "pct_of_all": 100 * int(any_responsive.sum(),) / max(n_total, 1,),
                 "pct_of_tested": 100 * int(any_responsive.sum(),)
                                  / max(int(any_tested.sum(),), 1,),})
    responsive_table = pd.DataFrame(rows,).set_index("condition",)

    n_cond_responsive = mask_df.sum(axis=1,)
    spec_counts = n_cond_responsive.value_counts().reindex(range(len(conditions,) + 1),
                                                           ).fillna(0,).astype(int,)
    specificity_table = pd.DataFrame({"n_sites": spec_counts,},)
    specificity_table["pct_of_all"] = 100 * specificity_table["n_sites"] / max(n_total, 1,)
    specificity_table.index.name = "n_conditions_responsive"

    label = (f"{method} FDR < {fdr_threshold}"
             + (f", |log2FC| >= {min_fc}" if min_fc is not None else ""))
    print(f"Responsive sites ({label}) — {n_total} sites in the dataset, "
          f"{int(any_tested.sum(),)} tested by limma:")
    print(responsive_table.round(1,).to_string())
    print(f"\nIn how many conditions is a site responsive:")
    print(specificity_table.round(1,).to_string())

    # --- Figure ---
    create_fig = axes is None
    if create_fig:
        fig, axes = plt.subplots(1, 2, figsize=figsize,)
    else:
        axes = np.atleast_1d(axes,)
        fig = axes[0].get_figure()

    bar_labels = conditions + ["any condition"]
    colors = [_CONDITION_COLORS.get(c, f"C{i}",) for i, c in enumerate(conditions,)] + ["dimgrey"]
    x = np.arange(len(bar_labels,),)
    axes[0].bar(x,
                responsive_table["n_responsive"],
                color=colors,
                edgecolor="white",)
    for xi, (_, row) in zip(x, responsive_table.iterrows(),):
        axes[0].text(xi,
                     row["n_responsive"],
                     f"{int(row['n_responsive'])}\n({row['pct_of_all']:.1f}%)",
                     ha="center",
                     va="bottom",
                     fontsize=8,)
    axes[0].set_xticks(x,)
    axes[0].set_xticklabels(bar_labels,)
    axes[0].set_ylabel("Number of responsive sites")
    axes[0].set_ylim(0, max(responsive_table["n_responsive"].max(), 1,) * 1.25,)
    axes[0].set_title(f"Responsive per condition\n({label}; % of all {n_total} sites)",
                      fontsize=10,)
    axes[0].grid(axis="y", alpha=0.3,)

    xs = np.arange(len(specificity_table,),)
    spec_colors = ["lightgrey"] + ["mediumseagreen"] * (len(specificity_table,) - 1)
    axes[1].bar(xs,
                specificity_table["n_sites"],
                color=spec_colors,
                edgecolor="white",)
    for xi, (_, row) in zip(xs, specificity_table.iterrows(),):
        axes[1].text(xi,
                     row["n_sites"],
                     f"{int(row['n_sites'])}\n({row['pct_of_all']:.1f}%)",
                     ha="center",
                     va="bottom",
                     fontsize=8,)
    axes[1].set_xticks(xs,)
    axes[1].set_xticklabels(specificity_table.index.astype(str,),)
    axes[1].set_xlabel("Number of conditions the site responds in")
    axes[1].set_ylabel("Number of sites")
    axes[1].set_ylim(0, max(specificity_table["n_sites"].max(), 1,) * 1.25,)
    axes[1].set_title(f"Response breadth\n({int(any_responsive.sum(),)} of {n_total} sites "
                      f"= {100 * int(any_responsive.sum(),) / max(n_total, 1,):.1f}% respond "
                      f"to something)",
                      fontsize=10,)
    axes[1].grid(axis="y", alpha=0.3,)

    if create_fig:
        fig.suptitle(title, weight="bold",)
        fig.tight_layout()
    return responsive_table, specificity_table, fig, axes


##############################################################################
# Section 6: Temporal-profile correlation (between cell lines / datasets)
##############################################################################
#
# Used by notebooks/02_qc/diaPASEF_profile_correlation.ipynb (mutant cell lines vs WT) and
# notebooks/02_qc/WT_datasets_profile_correlation.ipynb (hme1_1 vs hme1_2 vs hme1_diaPASEF).
#
# A "profile" here is a sites x timepoints matrix of one cell line (or one dataset), by default
# log2:FC against starve with `full` and `starve` left out: starve is identically 0 on the FC
# scale, so it would add a shared constant point to every vector, and full is not an EGF response.
#
# Three complementary summaries are provided, because they answer different questions:
#   global_profile_correlation      one r per pair, all sites x timepoints flattened. Carries
#                                   amplitude: dominated by the sites that move most.
#   per_site_profile_correlation    one r per site per pair: does this site have the same *shape*
#                                   in both? Amplitude-free. With 4-7 timepoints each r is noisy,
#                                   so read distributions / medians, never single sites.
#   per_timepoint_correlation       one r per timepoint per pair, across sites: at which moment do
#                                   the two agree or diverge? Invariant to a per-timepoint shift.

_SITE_INDEX_RE = re.compile(r"^(?P<protein>.+?)_(?P<start>\d+)_(?P<end>\d+)_(?P<n_phos>\d+)_(?P<n_loc>\d+)"
                            r"(?:_(?P<positions>[STY0-9]+))?$")
_UNIMOD_RE = re.compile(r"\(UniMod:\d+\)")


def parse_site_key(df,
                   site_col="site",
                   ):
    """
    Split the composite project `site` key into its parts.

    The key is `{protein}_{start}_{end}_{n_phos}_{n_localized}[_{positions}]~{modified_sequence}`
    in every current dataset (TMT and diaPASEF). The modified sequence is returned with the
    diaPASEF UniMod tags removed (e.g. 'C(UniMod:4)', '(UniMod:1)'), because FragPipe writes them
    for the DIA output but not for the TMT tables, and the same phosphopeptide would otherwise
    never match across platforms. Phospho residues stay lowercase.

    Args:
        df: DataFrame with a `site_col` column.
        site_col: name of the composite key column, default "site".

    Returns:
        DataFrame aligned with df (same index) with columns protein, start, end, n_phos,
        n_localized (integers, NaN if the key does not parse), positions (e.g. 'S166' or
        'S565T569', '' when nothing is localized) and modified_sequence (UniMod-free).

    """
    site = df[site_col].astype(str,)
    index_part = site.str.split("~", n=1,).str[0]
    seq_part = site.str.split("~", n=1,).str[1]

    parts = index_part.str.extract(_SITE_INDEX_RE,)
    for col in ("start", "end", "n_phos", "n_loc",):
        parts[col] = pd.to_numeric(parts[col], errors="coerce",)
    parts = parts.rename(columns={"n_loc": "n_localized"},)
    parts["positions"] = parts["positions"].fillna("",)
    parts["modified_sequence"] = seq_part.str.replace(_UNIMOD_RE, "", regex=True,)
    parts.index = df.index
    return parts


def fully_localized_mask(df,
                         site_col="site",
                         ):
    """
    Flag the sites whose phosphorylations are all confidently localized.

    Read from the site key itself (n_localized == n_phos > 0), so it works the same on TMT and
    diaPASEF tables, which carry different FragPipe localization columns.

    Args:
        df: DataFrame with a composite `site_col` key.
        site_col: name of the composite key column, default "site".

    Returns:
        Boolean Series aligned with df.

    """
    parts = parse_site_key(df,
                           site_col=site_col,)
    return (parts["n_phos"] > 0) & (parts["n_localized"] == parts["n_phos"])


def site_match_key(df,
                   key="peptide",
                   site_col="site",
                   protein_col="protein_Id",
                   ):
    """
    Build a key that identifies the same phospho-species across datasets.

    The raw `site` string is not a good cross-dataset key: it embeds peptide start/end positions,
    which move when the protein database version changes (hme1_1 and hme1_2 disagree for ~3% of
    shared peptides), and the diaPASEF sequences carry UniMod tags that TMT sequences do not.

    Args:
        df: DataFrame with the composite `site_col` key and a `protein_col` accession column.
        key: which identity to use:
            "peptide"     (default) protein accession + UniMod-free modified sequence, e.g.
                          'P16333~GSYNGQVGWFPSNYVTEEGDsPLGDHVGSLSEK'. Same phosphopeptide with the
                          same phospho positions; robust to database renumbering.
            "phosphosite" protein accession + localized phospho positions, e.g. 'P16333_S166'.
                          Pools different peptides (missed cleavages, oxidation) that carry the
                          same site, so it gives more matches but several rows per key.
                          Sites with nothing localized get NaN.
            "site"        the site key with UniMod tags stripped (position-sensitive).
        site_col: name of the composite key column, default "site".
        protein_col: name of the accession column, default "protein_Id".

    Returns:
        Series of keys aligned with df (NaN where no key can be built).

    """
    parts = parse_site_key(df,
                           site_col=site_col,)
    protein = df[protein_col].astype(str,)

    if key == "peptide":
        out = protein + "~" + parts["modified_sequence"]
    elif key == "phosphosite":
        out = (protein + "_" + parts["positions"]).where(parts["positions"] != "",)
    elif key == "site":
        out = df[site_col].astype(str,).str.replace(_UNIMOD_RE, "", regex=True,)
    else:
        raise ValueError(f"key must be 'peptide', 'phosphosite' or 'site', got {key!r}.")
    return out.rename(f"match_key_{key}",)


def deduplicate_by_key(df,
                       key,
                       profile_cols,
                       intensity_cols=None,
                       ):
    """
    Keep one row per match key.

    When several rows share a key (typical for key="phosphosite", rare for "peptide"), the row
    kept is the one with the fewest missing values in `profile_cols`; ties are broken by the
    highest median intensity in `intensity_cols` (if given), then by original order. The choice
    never looks at the values being correlated, so it cannot bias the correlation.

    Args:
        df: DataFrame to deduplicate.
        key: Series of match keys aligned with df (e.g. from site_match_key). Rows with a NaN
            key are dropped.
        profile_cols: columns whose completeness ranks the duplicates.
        intensity_cols: optional columns whose row median breaks ties (e.g. raw:mean columns).

    Returns:
        Tuple (deduplicated DataFrame indexed by the key, number of rows dropped as duplicates).

    """
    work = df.assign(_key=key.to_numpy(),
                     _n_missing=df[profile_cols].isna().sum(axis=1,).to_numpy(),
                     _intensity=(df[intensity_cols].median(axis=1,).to_numpy()
                                 if intensity_cols else 0.0),
                     _order=np.arange(len(df,),),)
    work = work[work["_key"].notna()]
    work = work.sort_values(["_n_missing", "_intensity", "_order",],
                            ascending=[True, False, True,],)
    n_before = len(work)
    work = work.drop_duplicates("_key", keep="first",).sort_values("_order",)
    n_dropped = n_before - len(work)
    work = work.set_index("_key",).drop(columns=["_n_missing", "_intensity", "_order",],)
    work.index.name = "match_key"
    return work, n_dropped


def profile_matrix(df,
                   cell_line,
                   condition="EGF",
                   data_type="log2:FC",
                   timepoints=None,
                   exclude_full=True,
                   exclude_starve=True,
                   center=None,
                   ):
    """
    Extract one cell line's temporal profile as a sites x timepoints matrix.

    Columns are selected with ColumnSpec.select and then checked on the exact cell-line and
    condition fields, because ColumnSpec matches the cell line as a prefix (a prefix 'BRAFS151A'
    would also pull in BRAFS151A1 and BRAFS151A2).

    Args:
        df: DataFrame following the project naming convention; its index is kept as the row index.
        cell_line: exact cell-line field, e.g. "WT" or "BRAFS151A1".
        condition: condition token, with or without underscores, e.g. "EGF".
        data_type: data type of the profile, default "log2:FC".
        timepoints: optional list of timepoint labels to keep (in any order; output is ordered
            experimentally). Labels absent from df raise an error.
        exclude_full: drop the 'full' timepoint (default True).
        exclude_starve: drop the 'starve' timepoint (default True; identically 0 for log2:FC).
        center: None (default) or "median". "median" subtracts each timepoint's median across
            the rows of df, removing a shift shared by all sites at that timepoint (for example an
            unnormalised loading offset). Computed on the rows passed in, so filter first.

    Returns:
        DataFrame (rows = df.index, columns = timepoint labels as strings, experimentally ordered).

    """
    condition = condition.strip("_",)
    cols = ColumnSpec.select(df,
                             cell_lines=[cell_line],
                             data_type=data_type,
                             conditions=[f"_{condition}_"],
                             exclude_replicate_cols=True,)
    by_tp = {}
    for col in cols:
        parts = col.split("_",)
        if len(parts,) == 4 and parts[0] == cell_line and parts[2] == condition:
            by_tp[parts[3]] = col

    drop = set()
    if exclude_full:
        drop.add("full",)
    if exclude_starve:
        drop.add("starve",)
    if timepoints is not None:
        missing = [str(t) for t in timepoints if str(t) not in by_tp]
        if missing:
            raise ValueError(f"{cell_line} / {condition} / {data_type}: timepoints {missing} not "
                             f"found. Available: {_order_timepoints(by_tp.keys(),)}")
        keep = [str(t) for t in timepoints]
    else:
        keep = list(by_tp.keys(),)
    keep = [t for t in _order_timepoints(keep,) if t not in drop]
    if not keep:
        raise ValueError(f"No {data_type} columns left for {cell_line} / {condition}.")

    matrix = df[[by_tp[t] for t in keep]].copy()
    matrix.columns = keep

    if center == "median":
        matrix = matrix - matrix.median(axis=0,)
    elif center is not None:
        raise ValueError(f"center must be None or 'median', got {center!r}.")
    return matrix


def common_timepoints(dfs,
                      cell_lines,
                      condition="EGF",
                      data_type="log2:FC",
                      exclude_full=True,
                      exclude_starve=True,
                      ):
    """
    Timepoints present in every dataset, for one condition.

    Args:
        dfs: dict {name: DataFrame}.
        cell_lines: dict {name: cell-line field} or a single cell-line string used for all.
        condition: condition token, default "EGF".
        data_type: data type to look for, default "log2:FC".
        exclude_full: leave 'full' out (default True).
        exclude_starve: leave 'starve' out (default True).

    Returns:
        List of shared timepoint labels in experimental order.

    """
    shared = None
    for name, df in dfs.items():
        cell = cell_lines if isinstance(cell_lines, str,) else cell_lines[name]
        tps = profile_matrix(df.head(1,),
                             cell_line=cell,
                             condition=condition,
                             data_type=data_type,
                             exclude_full=exclude_full,
                             exclude_starve=exclude_starve,).columns
        shared = set(tps,) if shared is None else shared & set(tps,)
    return _order_timepoints(shared,)


def align_profiles(profiles,
                   dropna=True,
                   ):
    """
    Restrict several profile matrices to their shared rows and timepoints.

    Args:
        profiles: dict {name: sites x timepoints DataFrame} (e.g. from profile_matrix), indexed by
            a common site key.
        dropna: drop every row that is missing in any profile at any shared timepoint (default
            True), so all pairs are compared on exactly the same values.

    Returns:
        Dict with the same keys, every matrix with identical index and columns.

    """
    names = list(profiles,)
    shared_rows = profiles[names[0]].index
    shared_cols = list(profiles[names[0]].columns,)
    for name in names[1:]:
        shared_rows = shared_rows.intersection(profiles[name].index, sort=False,)
        shared_cols = [c for c in shared_cols if c in profiles[name].columns]
    if not shared_cols:
        raise ValueError("The profiles share no timepoints.")

    aligned = {n: profiles[n].loc[shared_rows, shared_cols] for n in names}
    if dropna:
        complete = np.ones(len(shared_rows,), dtype=bool,)
        for mat in aligned.values():
            complete &= mat.notna().all(axis=1,).to_numpy()
        aligned = {n: m.loc[complete] for n, m in aligned.items()}
    return aligned


def _rowwise_correlation(a,
                         b,
                         method="uncentered",
                         min_timepoints=None,
                         ):
    """
    Correlation between matching rows of two equally shaped arrays.

    Args:
        a: 2-D array (sites x timepoints).
        b: 2-D array of the same shape.
        method: "pearson", "spearman" or "uncentered" (cosine similarity, i.e. Pearson without
            removing the row mean).
        min_timepoints: None (default) — rows are expected complete (a NaN gives NaN). An integer —
            each row is correlated over the columns finite in BOTH arrays, and rows with fewer
            such columns get NaN (added 2026-11-26 for the no-coverage-filter mode).

    Returns:
        1-D array with one coefficient per row; NaN where a row has zero variance (pearson /
        spearman), zero norm (uncentered) or too few shared columns.

    """
    a = np.asarray(a, dtype=float,)
    b = np.asarray(b, dtype=float,)
    if min_timepoints is not None:
        shared = np.isfinite(a) & np.isfinite(b)
        a = np.where(shared, a, np.nan)
        b = np.where(shared, b, np.nan)
        n_shared = shared.sum(axis=1,)
    if method == "spearman":
        a = pd.DataFrame(a,).rank(axis=1,).to_numpy()
        b = pd.DataFrame(b,).rank(axis=1,).to_numpy()
        method = "pearson"
    if method == "pearson":
        with np.errstate(invalid="ignore",):
            a = a - np.nanmean(a, axis=1, keepdims=True,)
            b = b - np.nanmean(b, axis=1, keepdims=True,)
    elif method != "uncentered":
        raise ValueError(f"method must be 'pearson', 'spearman' or 'uncentered', got {method!r}.")
    if min_timepoints is not None:
        a = np.nan_to_num(a, nan=0.0,)
        b = np.nan_to_num(b, nan=0.0,)
    num = (a * b).sum(axis=1,)
    den = np.sqrt((a ** 2).sum(axis=1,) * (b ** 2).sum(axis=1,))
    with np.errstate(invalid="ignore", divide="ignore",):
        r = num / den
    r[den == 0] = np.nan
    if min_timepoints is not None:
        r[n_shared < min_timepoints] = np.nan
    return r


def global_profile_correlation(profiles,
                               method="pearson",
                               complete_only=True,
                               ):
    """
    One correlation per pair of profiles, over every site x timepoint value.

    Each aligned matrix is flattened to a single vector and the vectors are correlated. Because the
    values are not standardised per site, the result is weighted by amplitude: sites with large
    fold changes dominate, and flat sites contribute little but their noise.

    Args:
        profiles: dict {name: sites x timepoints DataFrame}; aligned internally.
        method: "pearson" (default) or "spearman".
        complete_only: True (default) — only sites complete in every profile at every timepoint;
            False — every site x timepoint value observed in both profiles of a pair (pairwise
            complete), so different pairs use different values.

    Returns:
        Square DataFrame (names x names) of correlation coefficients. The number of sites used is
        stored in `.attrs["n_sites"]` (all aligned rows when complete_only=False), the timepoints
        in `.attrs["timepoints"]`.

    """
    aligned = align_profiles(profiles,
                             dropna=complete_only,)
    flat = pd.DataFrame({n: m.to_numpy().ravel() for n, m in aligned.items()},)
    matrix = flat.corr(method=method,)
    first = next(iter(aligned.values()),)
    matrix.attrs["n_sites"] = len(first,)
    matrix.attrs["timepoints"] = list(first.columns,)
    matrix.attrs["method"] = method
    return matrix


def per_site_profile_correlation(profiles,
                                 reference=None,
                                 method="uncentered",
                                 shuffle=False,
                                 seed=0,
                                 min_timepoints=None,
                                 ):
    """
    Correlation between the temporal profiles of the same site in two cell lines / datasets.

    Default method is the *uncentered* correlation (cosine similarity). log2:FC has a natural zero,
    the starve baseline, and the uncentered coefficient keeps it: a site that goes up in one cell
    line and down in the other scores negative. Pearson removes each profile's own mean first, so
    it compares only the shape among the stimulated timepoints — a site rising 2 -> 5 min in both
    scores +1 even if one profile sits entirely below baseline and the other above.

    Args:
        profiles: dict {name: sites x timepoints DataFrame}; aligned internally (complete rows only).
        reference: name of the reference profile (e.g. "WT"). If given, only pairs
            (reference, other) are computed; if None, every unordered pair.
        method: "uncentered" (default), "pearson" or "spearman".
        shuffle: if True, the rows of profile_b are randomly permuted before correlating, so each
            site is compared with a *different* site. This is the chance level: whatever r survives
            it comes from structure shared by all sites (a common per-timepoint shift, or the
            generic early-peak shape of the EGF response), not from site identity.
        seed: random seed for the permutation.
        min_timepoints: None (default) — only sites complete in every profile at every timepoint.
            An integer — no completeness requirement: each pair is correlated per site over the
            timepoints observed in both profiles, and sites with fewer than this many shared
            timepoints are dropped for that pair (so pairs can have different site counts).

    Returns:
        Long DataFrame with columns match_key, profile_a, profile_b, r (one row per site per pair;
        with min_timepoints, only sites with enough shared timepoints).

    """
    aligned = align_profiles(profiles,
                             dropna=min_timepoints is None,)
    names = list(aligned,)
    if reference is not None:
        if reference not in aligned:
            raise ValueError(f"reference={reference!r} not in profiles: {names}")
        pairs = [(reference, n,) for n in names if n != reference]
    else:
        pairs = [(names[i], names[j],) for i in range(len(names,)) for j in range(i + 1, len(names,))]

    rng = np.random.default_rng(seed,)
    frames = []
    for a, b in pairs:
        values_a = aligned[a].to_numpy()
        values_b = aligned[b].to_numpy()
        keys = aligned[a].index
        if min_timepoints is not None:
            # sites usable for this pair; the shuffle permutes within this set, so the random
            # layer covers the same sites as the real one
            usable = (np.isfinite(values_a) & np.isfinite(values_b)).sum(axis=1,) >= min_timepoints
            values_a, values_b, keys = values_a[usable], values_b[usable], keys[usable]
        if shuffle:
            values_b = values_b[rng.permutation(len(values_b,),)]
        r = _rowwise_correlation(values_a,
                                 values_b,
                                 method=method,
                                 min_timepoints=min_timepoints,)
        frame = pd.DataFrame({"match_key": keys,
                              "profile_a": a,
                              "profile_b": b,
                              "r": r,})
        if min_timepoints is not None:
            frame = frame[frame["r"].notna()]
        frames.append(frame,)
    out = pd.concat(frames, ignore_index=True,)
    out.attrs["method"] = method
    out.attrs["shuffled"] = shuffle
    return out


def summarise_per_site_correlation(per_site,
                                   stat="median",
                                   ):
    """
    Collapse per-site correlations into a square matrix.

    Args:
        per_site: output of per_site_profile_correlation.
        stat: "median" (default) or "mean" of the per-site coefficients.

    Returns:
        Square DataFrame (names x names), symmetric, diagonal 1. Pairs that were not computed
        (e.g. mutant vs mutant when a reference was given) are NaN.

    """
    agg = per_site.groupby(["profile_a", "profile_b",],)["r"].agg(stat,)
    names = list(dict.fromkeys(list(per_site["profile_a"],) + list(per_site["profile_b"],)),)
    matrix = pd.DataFrame(np.nan, index=names, columns=names,)
    for (a, b), value in agg.items():
        matrix.loc[a, b] = value
        matrix.loc[b, a] = value
    np.fill_diagonal(matrix.values, 1.0,)
    matrix.attrs["method"] = f"{stat} per-site {per_site.attrs.get('method', '')}".strip()
    return matrix


def plot_per_site_distributions(per_site,
                                null=None,
                                title="Per-site profile correlation",
                                figsize=(9, 5),
                                save_path=None,
                                ):
    """
    Violin plot of per-site correlations, one violin per pair, with an optional chance level.

    Args:
        per_site: output of per_site_profile_correlation.
        null: optional output of per_site_profile_correlation(..., shuffle=True) on the same
            profiles; its median per pair is drawn as a red bar, and the fraction of sites above
            the null 95th percentile is printed in the summary.
        title: figure title.
        figsize: figure size.
        save_path: optional path to save the figure.

    Returns:
        Tuple (fig, summary DataFrame with pair, n_sites, median_r, iqr_low, iqr_high and, if
        null is given, null_median_r, null_p95 and frac_above_null_p95).

    """
    labels = (per_site["profile_a"] + " vs " + per_site["profile_b"]).to_numpy()
    pairs = list(dict.fromkeys(labels,),)
    rows, data = [], []
    for pair in pairs:
        r = per_site.loc[labels == pair, "r"].dropna().to_numpy()
        data.append(r,)
        row = {"pair": pair,
               "n_sites": r.size,
               "median_r": np.median(r,),
               "iqr_low": np.percentile(r, 25,),
               "iqr_high": np.percentile(r, 75,),}
        if null is not None:
            null_labels = (null["profile_a"] + " vs " + null["profile_b"]).to_numpy()
            r0 = null.loc[null_labels == pair, "r"].dropna().to_numpy()
            row["null_median_r"] = np.median(r0,)
            row["null_p95"] = np.percentile(r0, 95,)
            row["frac_above_null_p95"] = float((r > row["null_p95"]).mean(),)
        rows.append(row,)
    summary = pd.DataFrame(rows,)

    fig, ax = plt.subplots(figsize=figsize,)
    colors = sns.color_palette("tab10", n_colors=len(pairs,),)
    parts = ax.violinplot(data, showmedians=False, showextrema=False,)
    for body, color in zip(parts["bodies"], colors,):
        body.set_facecolor(color,)
        body.set_alpha(0.6,)
    ax.boxplot(data, widths=0.12, showfliers=False, medianprops={"color": "black"},)
    if null is not None:
        for i, value in enumerate(summary["null_median_r"], start=1,):
            ax.hlines(value, i - 0.3, i + 0.3, color="red", lw=2,
                      label="shuffled-site median (chance)" if i == 1 else None,)
        ax.legend(fontsize=8, loc="lower left",)
    ax.axhline(0, color="grey", lw=0.8,)
    ax.set_xticks(np.arange(1, len(pairs,) + 1,),)
    ax.set_xticklabels(pairs, rotation=30, ha="right",)
    ax.set_ylabel(f"per-site {per_site.attrs.get('method', '')} r")
    ax.set_title(title, weight="bold",)
    ax.grid(axis="y", alpha=0.3,)
    fig.tight_layout()
    _save_figure(fig,
                 save_path,)
    plt.show()
    return fig, summary


# Standard diaPASEF cell-line colours (WT black, EGFR orange, BRAF1 light blue, SOS1 red,
# SHOC2 purple, BRAF2 blue, GAB1 green, RPS6KA3 yellow).
CELL_LINE_COLORS = {"WT": "black",
                    "EGFRT693A": "orange",
                    "BRAFS151A1": "lightblue",
                    "SOS1S1178A": "red",
                    "SHOC2T71A": "purple",
                    "BRAFS151A2": "blue",
                    "GAB1Y259A": "green",
                    "RPS6KA3S375A": "gold",}


def plot_per_site_correlation_histogram(per_site,
                                        null,
                                        cell_line_b,
                                        cell_line_a="WT",
                                        bins=40,
                                        color=None,
                                        ax=None,
                                        title=None,
                                        save_path=None,
                                        stat="count",
                                        ):
    """
    Two-layer histogram of per-site profile correlations between two cell lines: real pairs
    (the same site in both lines) against random pairs (each site of cell_line_a paired with a
    different, randomly chosen site of cell_line_b).

    The random layer is the chance level: it shows how much two profiles agree just because all
    sites share structure (a common per-timepoint shift, or the generic early-peak EGF shape).
    Only the part of the real distribution that sits to the right of the random one reflects
    site identity.

    Args:
        per_site: output of per_site_profile_correlation(profiles, ...) (shuffle=False) that
            contains the pair (cell_line_a, cell_line_b) in either order.
        null: output of per_site_profile_correlation(..., shuffle=True) on the same profiles; several
            seeds may be concatenated with pd.concat for a smoother random layer.
        cell_line_b: the cell line compared with cell_line_a, typically a mutant, e.g. "EGFRT693A".
        cell_line_a: the reference cell line (default "WT").
        bins: number of histogram bins, or an explicit array of bin edges (default 40, over the
            range of both layers).
        color: colour of the real-pairs layer; default CELL_LINE_COLORS[cell_line_b], else
            "tab:blue". The random layer is always grey.
        ax: optional matplotlib Axes to draw on (for small multiples); if None a new figure is made
            and shown.
        title: plot title; default "{cell_line_a} vs {cell_line_b}".
        save_path: optional path to save the figure (only used when ax is None).
        stat: y axis. "count" (default) — number of site pairs per bin. The random layer is
            divided by the number of pooled shuffles (n_random / n_real), so it shows the average
            count of ONE shuffle and both layers sum to the same number of pairs. "density" —
            each layer scaled to area 1.

    Returns:
        Tuple (fig, summary dict) with keys pair, method, n_real, n_random, median_real,
        median_random, random_p95 and frac_real_above_random_p95 (fraction of real pairs whose r
        exceeds the 95th percentile of the random pairs; 0.05 expected if there is no site-level
        agreement).

    """
    def _select(frame,
                ):
        """
        Pick the r values of the pair (cell_line_a, cell_line_b) in either orientation.

        Args:
            frame: long per-site correlation DataFrame.

        Returns:
            1-D array of finite r values.

        """
        mask = (((frame["profile_a"] == cell_line_a) & (frame["profile_b"] == cell_line_b))
                | ((frame["profile_a"] == cell_line_b) & (frame["profile_b"] == cell_line_a)))
        r = frame.loc[mask, "r"].to_numpy(dtype=float,)
        return r[np.isfinite(r,)]

    r_real = _select(per_site,)
    r_rand = _select(null,)
    if r_real.size == 0 or r_rand.size == 0:
        raise ValueError(f"Pair {cell_line_a} / {cell_line_b} not found in per_site "
                         f"({r_real.size} values) or null ({r_rand.size} values).")

    if color is None:
        color = CELL_LINE_COLORS.get(cell_line_b, "tab:blue",)
    if np.isscalar(bins,):
        lo = min(r_real.min(), r_rand.min(),)
        hi = max(r_real.max(), r_rand.max(),)
        bins = np.linspace(lo, hi, int(bins,) + 1,)

    random_p95 = float(np.percentile(r_rand, 95,),)
    summary = {"pair": f"{cell_line_a} vs {cell_line_b}",
               "method": per_site.attrs.get("method", "",),
               "n_real": int(r_real.size,),
               "n_random": int(r_rand.size,),
               "median_real": float(np.median(r_real,),),
               "median_random": float(np.median(r_rand,),),
               "random_p95": random_p95,
               "frac_real_above_random_p95": float((r_real > random_p95).mean(),),}

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 4.5),)
    else:
        fig = ax.figure

    if stat not in ("count", "density",):
        raise ValueError(f"stat must be 'count' or 'density', got {stat!r}")
    n_shuffles = r_rand.size / r_real.size
    # count: the pooled shuffles are weighted 1/n_shuffles, so the random layer is the average
    # count of one shuffle; density: both layers scaled to area 1
    rand_weights = np.full(r_rand.size, 1.0 / n_shuffles,) if stat == "count" else None
    ax.hist(r_rand, bins=bins, density=(stat == "density"), weights=rand_weights, color="grey", alpha=0.5,
            label=(f"random pairs (mean of {n_shuffles:.0f} shuffles, median {summary['median_random']:.2f})"
                   if stat == "count" else f"random pairs (n={r_rand.size}, median {summary['median_random']:.2f})"),)
    ax.hist(r_real, bins=bins, density=(stat == "density"), color=color, alpha=0.55, edgecolor=color,
            label=f"real pairs (n={r_real.size}, median {summary['median_real']:.2f})",)
    ax.axvline(summary["median_random"], color="dimgrey", ls="--", lw=1.2,)
    ax.axvline(summary["median_real"], color=color, ls="--", lw=1.2,)
    ax.axvline(0, color="grey", lw=0.6,)
    ax.set_xlabel(f"per-site {summary['method']} r".replace("  ", " ",),)
    ax.set_ylabel("site pairs per bin" if stat == "count" else "density")
    ax.set_title(title if title is not None else summary["pair"], weight="bold",)
    ax.text(0.02, 0.97,
            f"real > random p95: {summary['frac_real_above_random_p95']:.0%} (chance 5%)",
            transform=ax.transAxes, va="top", fontsize=8,)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.9),)
    ax.grid(alpha=0.3,)

    if own_fig:
        fig.tight_layout()
        _save_figure(fig,
                     save_path,)
        plt.show()
    return fig, summary


def per_timepoint_correlation(profiles,
                              reference=None,
                              method="pearson",
                              complete_only=True,
                              ):
    """
    Correlation across sites at each timepoint, per pair of profiles.

    Answers "at which timepoint do the two agree?". Invariant to a shift shared by all sites at a
    timepoint (Pearson / Spearman remove the mean of each column), so an unnormalised loading
    offset does not affect it.

    Args:
        profiles: dict {name: sites x timepoints DataFrame}; aligned internally (complete rows only).
        reference: name of the reference profile; if None every unordered pair is computed.
        method: "pearson" (default) or "spearman".
        complete_only: True (default) — only sites complete in every profile at every timepoint;
            False — at each timepoint, every site observed in both profiles of the pair.

    Returns:
        Long DataFrame with columns profile_a, profile_b, pair, timepoint, r, n_sites (sites
        actually used for that pair and timepoint).

    """
    aligned = align_profiles(profiles,
                             dropna=complete_only,)
    names = list(aligned,)
    if reference is not None:
        pairs = [(reference, n,) for n in names if n != reference]
    else:
        pairs = [(names[i], names[j],) for i in range(len(names,)) for j in range(i + 1, len(names,))]

    rows = []
    for a, b in pairs:
        for tp in aligned[a].columns:
            rows.append({"profile_a": a,
                         "profile_b": b,
                         "pair": f"{a} vs {b}",
                         "timepoint": tp,
                         "r": aligned[a][tp].corr(aligned[b][tp], method=method,),
                         "n_sites": int((aligned[a][tp].notna() & aligned[b][tp].notna()).sum()),},)
    return pd.DataFrame(rows,)


def _save_figure(fig,
                 save_path,
                 ):
    """
    Save a figure if a path is given, creating the parent directory.

    Args:
        fig: matplotlib Figure.
        save_path: output path, or None to skip.

    Returns:
        None

    """
    if save_path is None:
        return
    import os
    os.makedirs(os.path.dirname(os.path.abspath(save_path,),), exist_ok=True,)
    fig.savefig(save_path, dpi=200, bbox_inches="tight",)


def plot_correlation_heatmap(matrix,
                             title="Profile correlation",
                             cluster=True,
                             annot=True,
                             vmin=None,
                             vmax=1.0,
                             cmap="viridis",
                             figsize=(8, 7),
                             save_path=None,
                             ):
    """
    Heatmap of a square correlation matrix, optionally ordered by hierarchical clustering.

    With cluster=True the rows/columns are ordered by average-linkage clustering on the distance
    1 - r and the dendrogram is drawn, so cell lines / datasets with similar profiles sit together.

    Args:
        matrix: square DataFrame of correlations (e.g. global_profile_correlation). NaN cells are
            shown blank; clustering requires a complete matrix and is skipped otherwise.
        title: figure title; the number of sites (matrix.attrs["n_sites"]) is appended if present.
        cluster: order by hierarchical clustering and show the dendrogram (default True).
        annot: write the coefficient in each cell (default True).
        vmin: lower colour limit; default is the smallest off-diagonal value, rounded down to 0.05.
        vmax: upper colour limit, default 1.0.
        cmap: matplotlib colormap name.
        figsize: figure size.
        save_path: optional path to save the figure.

    Returns:
        matplotlib Figure.

    """
    values = matrix.to_numpy(dtype=float,)
    off_diag = values[~np.eye(len(matrix,), dtype=bool,)]
    if vmin is None:
        finite = off_diag[np.isfinite(off_diag,)]
        vmin = np.floor((finite.min() if finite.size else 0.0) * 20,) / 20

    n_sites = matrix.attrs.get("n_sites",)
    full_title = title if n_sites is None else f"{title}\n({n_sites} sites)"

    if cluster and np.isfinite(values,).all() and len(matrix,) > 2:
        grid = sns.clustermap(matrix,
                              method="average",
                              metric="euclidean",
                              row_linkage=_correlation_linkage(matrix,),
                              col_linkage=_correlation_linkage(matrix,),
                              annot=annot,
                              fmt=".2f",
                              vmin=vmin,
                              vmax=vmax,
                              cmap=cmap,
                              figsize=figsize,
                              cbar_kws={"label": "r"},
                              dendrogram_ratio=0.15,)
        grid.fig.suptitle(full_title, weight="bold", y=1.02,)
        fig = grid.fig
    else:
        fig, ax = plt.subplots(figsize=figsize,)
        sns.heatmap(matrix,
                    annot=annot,
                    fmt=".2f",
                    vmin=vmin,
                    vmax=vmax,
                    cmap=cmap,
                    square=True,
                    cbar_kws={"label": "r"},
                    ax=ax,)
        ax.set_title(full_title, weight="bold",)
        fig.tight_layout()
    _save_figure(fig,
                 save_path,)
    plt.show()
    return fig


def _correlation_linkage(matrix,):
    """
    Average-linkage tree on the correlation distance 1 - r.

    Args:
        matrix: square, complete correlation DataFrame.

    Returns:
        scipy linkage matrix.

    """
    from scipy.cluster.hierarchy import linkage
    dist = 1.0 - matrix.to_numpy(dtype=float,)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0,)
    condensed = squareform(np.clip(dist, 0.0, None,), checks=False,)
    return linkage(condensed, method="average",)


def plot_correlation_to_reference(global_matrix,
                                  reference,
                                  per_site=None,
                                  calibration=None,
                                  title=None,
                                  figsize=(13, 5),
                                  save_path=None,
                                  ):
    """
    How close each profile is to a reference: global r (bars) and per-site r (distributions).

    Profiles are sorted from most to least similar by the global correlation, and the same order is
    used in both panels.

    Args:
        global_matrix: output of global_profile_correlation.
        reference: name of the reference profile, e.g. "WT".
        per_site: optional output of per_site_profile_correlation (with reference=reference, or
            all pairs); draws the right-hand panel of per-site distributions.
        calibration: optional dict {label: (profile_a, profile_b)} of pairs whose global r is drawn
            as a dashed horizontal line on the left panel, e.g. {"BRAF duplicate":
            ("BRAFS151A1", "BRAFS151A2")} — what "same genotype" looks like.
        title: figure title.
        figsize: figure size.
        save_path: optional path to save the figure.

    Returns:
        Tuple (fig, summary DataFrame with profile, global_r and, if per_site is given,
        median_site_r, iqr_low, iqr_high, n_sites).

    """
    others = [n for n in global_matrix.columns if n != reference]
    summary = pd.DataFrame({"profile": others,
                            "global_r": [global_matrix.loc[reference, n] for n in others],},)

    site_r = {}
    if per_site is not None:
        for n in others:
            mask = (((per_site["profile_a"] == reference) & (per_site["profile_b"] == n))
                    | ((per_site["profile_a"] == n) & (per_site["profile_b"] == reference)))
            site_r[n] = per_site.loc[mask, "r"].dropna().to_numpy()
        summary["median_site_r"] = [np.median(site_r[n],) if site_r[n].size else np.nan for n in others]
        summary["iqr_low"] = [np.percentile(site_r[n], 25,) if site_r[n].size else np.nan for n in others]
        summary["iqr_high"] = [np.percentile(site_r[n], 75,) if site_r[n].size else np.nan for n in others]
        summary["n_sites"] = [site_r[n].size for n in others]
    summary = summary.sort_values("global_r", ascending=False,).reset_index(drop=True,)
    order = list(summary["profile"],)

    n_panels = 2 if per_site is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=figsize if n_panels == 2 else (figsize[0] / 2, figsize[1]),)
    axes = np.atleast_1d(axes,)
    colors = sns.color_palette("tab10", n_colors=len(order,),)

    ax = axes[0]
    ax.bar(order, summary["global_r"], color=colors, edgecolor="white",)
    for i, v in enumerate(summary["global_r"],):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8,)
    if calibration:
        for j, (label, (a, b)) in enumerate(calibration.items(),):
            value = global_matrix.loc[a, b]
            ax.axhline(value, ls="--", color=["black", "grey", "darkred"][j % 3], lw=1,
                       label=f"{label}: {value:.2f}",)
        ax.legend(fontsize=8, loc="lower left",)
    ax.set_ylabel(f"global {global_matrix.attrs.get('method', 'pearson')} r vs {reference}")
    ax.set_ylim(min(0.0, summary["global_r"].min() - 0.05,), 1.0,)
    ax.set_title(f"All sites x timepoints flattened\n({global_matrix.attrs.get('n_sites', '?')} sites)",
                 fontsize=10,)
    ax.tick_params(axis="x", rotation=45,)
    ax.grid(axis="y", alpha=0.3,)

    if per_site is not None:
        ax = axes[1]
        data = [site_r[n] for n in order]
        parts = ax.violinplot(data, showmedians=True, showextrema=False,)
        for body, color in zip(parts["bodies"], colors,):
            body.set_facecolor(color,)
            body.set_alpha(0.6,)
        ax.boxplot(data, widths=0.12, showfliers=False, medianprops={"color": "black"},)
        ax.axhline(0, color="grey", lw=0.8,)
        ax.set_xticks(np.arange(1, len(order,) + 1,),)
        ax.set_xticklabels(order, rotation=45, ha="right",)
        ax.set_ylabel(f"per-site {per_site.attrs.get('method', '')} r vs {reference}")
        ax.set_title("Per-site profile correlation (shape, amplitude-free)", fontsize=10,)
        ax.grid(axis="y", alpha=0.3,)

    fig.suptitle(title or f"Temporal-profile similarity to {reference}", weight="bold",)
    fig.tight_layout()
    _save_figure(fig,
                 save_path,)
    plt.show()
    return fig, summary


def plot_per_timepoint_correlation(per_tp,
                                   title="Correlation across sites, per timepoint",
                                   figsize=(8, 5),
                                   save_path=None,
                                   ):
    """
    Line plot of per-timepoint correlations, one line per pair.

    Args:
        per_tp: output of per_timepoint_correlation.
        title: figure title.
        figsize: figure size.
        save_path: optional path to save the figure.

    Returns:
        matplotlib Figure.

    """
    order = _order_timepoints(per_tp["timepoint"].unique(),)
    fig, ax = plt.subplots(figsize=figsize,)
    for pair, sub in per_tp.groupby("pair", sort=False,):
        sub = sub.set_index("timepoint",).reindex(order,)
        ax.plot(order, sub["r"], marker="o", label=pair,)
    ax.set_xlabel("Timepoint (min, categorical axis)")
    ax.set_ylabel("r across sites")
    ax.set_title(f"{title}\n({int(per_tp['n_sites'].iloc[0])} sites)", weight="bold",)
    ax.grid(alpha=0.3,)
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left",)
    fig.tight_layout()
    _save_figure(fig,
                 save_path,)
    plt.show()
    return fig


def plot_profile_scatter_grid(profiles,
                              pairs,
                              by_timepoint=True,
                              gridsize=45,
                              lim=None,
                              panel_size=2.8,
                              title="Profile values, pairwise",
                              save_path=None,
                              ):
    """
    Density scatter (hexbin) of one profile against another, with r annotated.

    Args:
        profiles: dict {name: sites x timepoints DataFrame}; aligned internally (complete rows only).
        pairs: list of (x_name, y_name) tuples, one row of panels per pair.
        by_timepoint: if True (default) one panel per timepoint plus a final "all" panel; if False
            only the flattened "all" panel per pair (one row of panels, one per pair).
        gridsize: hexbin grid size.
        lim: symmetric axis limit; default is the 99.5th percentile of |values|.
        panel_size: size of each panel in inches.
        title: figure title.
        save_path: optional path to save the figure.

    Returns:
        matplotlib Figure.

    """
    aligned = align_profiles(profiles,)
    tps = list(next(iter(aligned.values()),).columns,)
    if lim is None:
        all_vals = np.concatenate([m.to_numpy().ravel() for m in aligned.values()],)
        lim = float(np.nanpercentile(np.abs(all_vals,), 99.5,))

    if by_timepoint:
        n_rows, n_cols = len(pairs,), len(tps,) + 1
    else:
        n_rows, n_cols = 1, len(pairs,)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(panel_size * n_cols, panel_size * n_rows),
                             squeeze=False,)

    def _panel(ax, x, y, label,):
        ax.hexbin(x, y, gridsize=gridsize, bins="log", cmap="Blues", mincnt=1,
                  extent=(-lim, lim, -lim, lim),)
        ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8, ls="--",)
        ax.axhline(0, color="lightgrey", lw=0.6,)
        ax.axvline(0, color="lightgrey", lw=0.6,)
        r = np.corrcoef(x, y,)[0, 1]
        ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.8, "lw": 0},)
        ax.set_xlim(-lim, lim,)
        ax.set_ylim(-lim, lim,)
        ax.set_title(label, fontsize=9,)

    for i, (a, b) in enumerate(pairs,):
        xa, yb = aligned[a], aligned[b]
        if by_timepoint:
            for j, tp in enumerate(tps,):
                _panel(axes[i, j], xa[tp].to_numpy(), yb[tp].to_numpy(), f"{tp} min",)
            _panel(axes[i, -1], xa.to_numpy().ravel(), yb.to_numpy().ravel(), "all timepoints",)
            axes[i, 0].set_ylabel(f"{b}", fontsize=9,)
            for j in range(n_cols,):
                axes[i, j].set_xlabel(f"{a}", fontsize=8,)
        else:
            ax = axes[0, i]
            _panel(ax, xa.to_numpy().ravel(), yb.to_numpy().ravel(), f"{b} vs {a}",)
            ax.set_xlabel(a, fontsize=9,)
            ax.set_ylabel(b, fontsize=9,)

    n_sites = len(next(iter(aligned.values()),),)
    fig.suptitle(f"{title} ({n_sites} sites; dashed = identity)", weight="bold",)
    fig.tight_layout()
    _save_figure(fig,
                 save_path,)
    plt.show()
    return fig


##############################################################################
# Section 7: Within-protein peak-timing heterogeneity
##############################################################################
#
# Used by notebooks/02_qc/Protein_peak_heterogeneity.ipynb.
#
# The question: on a protein carrying several phosphosites, do those sites reach their
# maximum response at the same timepoint, or at different ones? Sites that peak apart are
# evidence of site-specific rather than protein-wide regulation.
#
# Three things make the naive count misleading, so every function here exists to put a
# number next to one of them:
#
#   1. A row is a PEPTIDE FORM, not a residue. The `site` key is
#      `{protein}_{start}_{end}_{n_phos}_{n_localized}[_{positions}]~{sequence}`, so the same
#      residue appears several times (missed cleavages, oxidation, a localized and a
#      non-localized form). Counting rows counts the same residue twice and inflates the
#      answer. `responsive_site_table` collapses to one row per residue via
#      `site_match_key(key="phosphosite")`.
#   2. The peak is an ARGMAX OF NOISY VALUES. `peak_agreement_within_site` measures the
#      technical floor directly: residues measured by more than one peptide form must have
#      one true peak, so how often those forms disagree is the disagreement rate expected
#      from measurement error alone. On hme1_2 / EGF it is ~38%.
#   3. More sites make disagreement nearly certain. With t timepoints and n sites, "all
#      peak together" gets unlikely fast, so the raw percentage tracks the site-count
#      distribution. `peak_heterogeneity_null` permutes the peak labels across sites while
#      holding each protein's site count fixed, which is the rate expected with no
#      within-protein coordination at all. Report observed AGAINST the null, never alone.
#
# Everything is read from the composite `site` key and the standard column scheme, so the
# same code runs on the TMT tables (hme1_1 / hme1_2 / hek_1) and on hme1_diaPASEF.


def _peak_from_columns(values,
                       timepoints,
                       ):
    """
    Return, per row, the timepoint at which |value| is largest.

    Ranked on the absolute value, so a downregulated site peaks at its deepest point. Ties
    go to the earliest timepoint, matching `add_peak_timepoints` in src/transformations.py.
    Rows that are NaN everywhere get NaN rather than a spurious argmax.

    Args:
        values: DataFrame of numeric columns, one per timepoint, already ordered.
        timepoints: timepoint labels in the same order as the columns of `values`.

    Returns:
        Series of timepoint labels (object dtype, NaN where the row is entirely missing),
        aligned with `values.index`.

    """
    array = np.abs(values.to_numpy(dtype=float,),)
    all_missing = np.isnan(array,).all(axis=1,)
    filled = np.where(np.isnan(array,), -np.inf, array,)
    index = filled.argmax(axis=1,)
    labels = np.asarray(list(timepoints,), dtype=object,)[index]
    return pd.Series(np.where(all_missing, None, labels,),
                     index=values.index,
                     dtype=object,)


def peak_timepoints_per_site(df,
                             cell_line,
                             condition="EGF",
                             data_type="log2:FC",
                             exclude_full=True,
                             exclude_starve=True,
                             ):
    """
    Label every row with the timepoint at which its response peaks.

    Reads the `{cell_line}_{data_type}_{condition}_{timepoint}` columns through ColumnSpec,
    orders them with `_order_timepoints`, and takes the argmax of the absolute value. On the
    `log2:FC` scale `starve` is identically 0 and `full` is not a response to the
    stimulation, so both are excluded by default.

    Args:
        df: DataFrame following the project naming convention.
        cell_line: cell-line prefix, e.g. "WT" or "EGFRT693A".
        condition: condition token without underscores, e.g. "EGF".
        data_type: data type to rank, default "log2:FC". "log2:limmaFC" also works.
        exclude_full: if True, drop the 'full' timepoint before ranking.
        exclude_starve: if True, drop the 'starve' timepoint before ranking.

    Returns:
        Tuple (peaks, timepoints): a Series of timepoint labels aligned with df, and the
        ordered list of timepoint labels that were ranked.

    """
    columns = ColumnSpec.select(df,
                                cell_lines=[cell_line],
                                data_type=data_type,
                                conditions=[f"_{condition}_"],
                                exclude_full=exclude_full,
                                exclude_replicate_cols=True,)
    if not columns:
        raise ValueError(f"No '{data_type}' columns found for cell line '{cell_line}' and "
                         f"condition '{condition}'. Check the cell-line prefix and that the "
                         f"condition token is spelled as in the column names.")

    by_timepoint = {c.split("_",)[3]: c for c in columns}
    if exclude_starve:
        by_timepoint.pop("starve", None,)
    timepoints = _order_timepoints(by_timepoint.keys(),)
    if len(timepoints) < 2:
        raise ValueError(f"Only {len(timepoints)} timepoint(s) left after exclusions "
                         f"({timepoints}); a peak is not defined.")

    ordered_columns = [by_timepoint[t] for t in timepoints]
    return _peak_from_columns(df[ordered_columns], timepoints,), timepoints


def responsive_site_table(df,
                          cell_line,
                          condition="EGF",
                          fdr_threshold=0.05,
                          ffdr_cell_line=None,
                          localization="single",
                          data_type="log2:FC",
                          site_col="site",
                          protein_col="protein_Id",
                          protein_name_col="protein_name",
                          exclude_full=True,
                          exclude_starve=True,
                          verbose=True,
                          ):
    """
    Build the one-row-per-residue table of limma-responsive phosphosites with their peaks.

    The filtering chain, in order:
      1. localization  — see the `localization` argument. Without this a row is a peptide
                         form, not a residue, and the same residue is counted twice.
      2. limma omnibus F — `{ffdr_cell_line}_log2:FFDR_{condition}_omnibus < fdr_threshold`
                         via `_responsive_mask(method="omnibus")`. Sites limma never tested
                         carry NaN and are dropped, never treated as non-significant.
      3. peak          — argmax |data_type| over the stimulation timepoints.
      4. deduplication — one row per residue key (`protein_Id` + localized positions). Where
                         several peptide forms report the same residue the most complete
                         profile is kept, via `deduplicate_by_key`.

    Args:
        df: DataFrame with the composite `site` key, limma omnibus columns and FC columns.
        cell_line: cell-line prefix whose fold changes define the peak, e.g. "WT".
        condition: condition token without underscores, e.g. "EGF".
        fdr_threshold: omnibus FFDR cutoff, default 0.05.
        ffdr_cell_line: cell line whose omnibus column defines significance. Defaults to
            `cell_line`. Set it to "ANYLINEC" (or "ANYLINE") on the corrected diaPASEF table
            to keep one common site set across all eight cell lines.
        localization: which rows are accepted as a residue:
            "single" (default) exactly one phosphorylation, confidently localized — one row
                     is one residue, the same rule src/kinase_prediction.py uses.
            "all_localized" every phosphorylation on the peptide localized; multiply
                     phosphorylated forms are kept as their own combined species
                     (e.g. 'P12345_S565T569').
            "any"    no localization filter — peptide forms, not residues. Inflates the
                     answer; provided only as a sensitivity check.
        data_type: data type whose argmax defines the peak, default "log2:FC".
        site_col: composite site-key column, default "site".
        protein_col: accession column, default "protein_Id".
        protein_name_col: gene/protein name column, default "protein_name".
        exclude_full: if True, drop the 'full' timepoint before ranking the peak.
        exclude_starve: if True, drop the 'starve' timepoint before ranking the peak.
        verbose: if True, print the row count surviving each step.

    Returns:
        Tuple (table, counts):
          table  DataFrame indexed by residue key with columns protein_Id, protein_name,
                 site, peak, ffdr — one row per residue.
          counts dict of the row count after each filtering step, plus the ordered
                 timepoint list under "timepoints".

    """
    if localization not in ("single", "all_localized", "any",):
        raise ValueError(f"localization must be 'single', 'all_localized' or 'any', "
                         f"got {localization!r}.")

    ffdr_cell_line = ffdr_cell_line or cell_line
    counts = {"rows": len(df,)}

    parts = parse_site_key(df,
                           site_col=site_col,)
    if localization == "single":
        keep = (parts["n_phos"] == 1) & (parts["n_localized"] == 1)
    elif localization == "all_localized":
        keep = (parts["n_phos"] > 0) & (parts["n_localized"] == parts["n_phos"])
    else:
        keep = pd.Series(True, index=df.index,)
    work = df.loc[keep.fillna(False,)].copy()
    counts["localized"] = len(work,)

    responsive, tested = _responsive_mask(work,
                                          cell_line=ffdr_cell_line,
                                          condition=condition,
                                          method="omnibus",
                                          fdr_threshold=fdr_threshold,
                                          exclude_full=exclude_full,)
    counts["limma_tested"] = int(tested.sum(),)
    work = work.loc[responsive]
    counts["responsive"] = len(work,)
    if work.empty:
        raise ValueError(f"No sites left after the FFDR filter for {ffdr_cell_line} / "
                         f"{condition} at FDR < {fdr_threshold}. Are the limma results "
                         f"merged into this table?")

    peaks, timepoints = peak_timepoints_per_site(work,
                                                 cell_line=cell_line,
                                                 condition=condition,
                                                 data_type=data_type,
                                                 exclude_full=exclude_full,
                                                 exclude_starve=exclude_starve,)
    work = work.assign(peak=peaks,)
    work = work.loc[work["peak"].notna()]
    counts["with_peak"] = len(work,)

    key = site_match_key(work,
                         key="phosphosite" if localization != "any" else "site",
                         site_col=site_col,
                         protein_col=protein_col,)
    profile_columns = ColumnSpec.select(work,
                                        cell_lines=[cell_line],
                                        data_type=data_type,
                                        conditions=[f"_{condition}_"],
                                        exclude_full=exclude_full,
                                        exclude_replicate_cols=True,)
    deduplicated, n_dropped = deduplicate_by_key(work,
                                                 key=key,
                                                 profile_cols=profile_columns,)
    counts["residues"] = len(deduplicated,)
    counts["duplicate_forms_dropped"] = int(n_dropped,)
    counts["timepoints"] = timepoints

    ffdr_column = f"{ffdr_cell_line}_log2:FFDR_{condition}_omnibus"
    table = pd.DataFrame({protein_col: deduplicated[protein_col].astype(str,),
                          protein_name_col: deduplicated[protein_name_col],
                          "site": deduplicated[site_col],
                          "peak": deduplicated["peak"],
                          "ffdr": deduplicated[ffdr_column],},
                         index=deduplicated.index,)
    counts["proteins"] = int(table[protein_col].nunique(),)

    if verbose:
        print(f"{cell_line} / {condition}  (significance from {ffdr_cell_line}, "
              f"FFDR < {fdr_threshold}, localization='{localization}')")
        print(f"  rows in table                  : {counts['rows']:>7}")
        print(f"  localized                      : {counts['localized']:>7}")
        print(f"  tested by limma                : {counts['limma_tested']:>7}")
        print(f"  responsive (FFDR < {fdr_threshold})      : {counts['responsive']:>7}")
        print(f"  with a defined peak            : {counts['with_peak']:>7}")
        print(f"  distinct residues (deduplicated): {counts['residues']:>6}  "
              f"({counts['duplicate_forms_dropped']} duplicate peptide forms dropped)")
        print(f"  proteins                       : {counts['proteins']:>7}")
        print(f"  timepoints ranked              : {timepoints}")
    return table, counts


def peak_agreement_within_site(df,
                               cell_line,
                               condition="EGF",
                               fdr_threshold=0.05,
                               ffdr_cell_line=None,
                               localization="single",
                               data_type="log2:FC",
                               min_peak_separation=1,
                               site_col="site",
                               protein_col="protein_Id",
                               exclude_full=True,
                               exclude_starve=True,
                               ):
    """
    Measure the technical floor: do two peptide forms of the SAME residue agree on the peak?

    A residue has one true peak timepoint, so whenever it is reported by more than one
    peptide form (missed cleavage, oxidation, a different charge state) the forms must
    agree. How often they do not is the peak-disagreement rate produced by measurement error
    alone, with no biology in it. Any within-protein heterogeneity below this level is not
    interpretable.

    Runs the same localization and FFDR filters as `responsive_site_table` but stops BEFORE
    deduplication, which is where the duplicate forms would otherwise be discarded.

    Args:
        df: DataFrame with the composite site key, limma omnibus and FC columns.
        cell_line: cell-line prefix whose fold changes define the peak.
        condition: condition token without underscores, e.g. "EGF".
        fdr_threshold: omnibus FFDR cutoff, default 0.05.
        ffdr_cell_line: cell line whose omnibus column defines significance (default
            `cell_line`).
        localization: localization rule, as in `responsive_site_table`.
        data_type: data type whose argmax defines the peak, default "log2:FC".
        min_peak_separation: how far apart two forms must place the peak to count as disagreeing,
            in positions on the timepoint grid. Must match the value used for the observed rate.
        site_col: composite site-key column, default "site".
        protein_col: accession column, default "protein_Id".
        exclude_full: if True, drop the 'full' timepoint before ranking.
        exclude_starve: if True, drop the 'starve' timepoint before ranking.

    Returns:
        Dict with n_residues_multi_form (residues seen as >1 peptide form),
        n_disagree, pct_disagree (the technical floor, NaN when nothing is duplicated) and
        median_forms.

    """
    ffdr_cell_line = ffdr_cell_line or cell_line

    parts = parse_site_key(df,
                           site_col=site_col,)
    if localization == "single":
        keep = (parts["n_phos"] == 1) & (parts["n_localized"] == 1)
    elif localization == "all_localized":
        keep = (parts["n_phos"] > 0) & (parts["n_localized"] == parts["n_phos"])
    else:
        keep = pd.Series(True, index=df.index,)
    work = df.loc[keep.fillna(False,)].copy()

    responsive, _ = _responsive_mask(work,
                                     cell_line=ffdr_cell_line,
                                     condition=condition,
                                     method="omnibus",
                                     fdr_threshold=fdr_threshold,
                                     exclude_full=exclude_full,)
    work = work.loc[responsive]

    peaks, timepoints = peak_timepoints_per_site(work,
                                                 cell_line=cell_line,
                                                 condition=condition,
                                                 data_type=data_type,
                                                 exclude_full=exclude_full,
                                                 exclude_starve=exclude_starve,)
    position = {t: i for i, t in enumerate(timepoints,)}
    work = work.assign(peak=peaks,)
    work = work.loc[work["peak"].notna()]
    work = work.assign(_position=work["peak"].map(position,),
                       _residue=site_match_key(work,
                                               key="phosphosite",
                                               site_col=site_col,
                                               protein_col=protein_col,).to_numpy(),)
    work = work.loc[work["_residue"].notna()]

    grouped = work.groupby("_residue",)["_position"].agg(n_forms="size",
                                                         span=lambda x: x.max() - x.min(),)
    multi = grouped.loc[grouped["n_forms"] > 1]
    disagree = multi["span"] >= min_peak_separation
    return {"n_residues_multi_form": int(len(multi,),),
            "n_disagree": int(disagree.sum(),),
            "pct_disagree": float(disagree.mean() * 100,) if len(multi,) else np.nan,
            "median_forms": float(multi["n_forms"].median(),) if len(multi,) else np.nan,}


def peak_heterogeneity_null(table,
                            protein_col="protein_Id",
                            min_sites=2,
                            min_peak_separation=1,
                            n_permutations=200,
                            random_state=0,
                            ):
    """
    Rate of within-protein peak disagreement expected with no coordination at all.

    Permutes the peak labels across all sites while holding each protein's site count fixed,
    so the null keeps the observed site-count distribution and the observed marginal
    distribution of peak timepoints, and removes only the association between them. The
    observed percentage is only interpretable against this: with 5 timepoints, a protein
    carrying 10 sites is essentially guaranteed to show more than one peak whatever the
    biology.

    Observed BELOW the null means sites on a protein are more synchronised than chance, not
    that they are independent.

    Args:
        table: per-site table with `protein_col` and a "peak_position" column (the index of the
            site's peak on the ordered timepoint grid), as built by `protein_peak_heterogeneity`.
        protein_col: accession column, default "protein_Id".
        min_sites: minimum significant sites for a protein to enter, default 2.
        min_peak_separation: required distance between the earliest and latest peak, in positions
            on the timepoint grid. Must be the same value the observed rate was computed with, or
            the two are not comparable.
        n_permutations: number of permutations, default 200.
        random_state: seed for reproducibility.

    Returns:
        Tuple (overall, by_size): the mean and SD of the null percentage across all qualifying
        proteins, and a DataFrame of the null percentage per site-count bin.

    """
    rng = np.random.default_rng(random_state,)
    proteins = table[protein_col].to_numpy()
    positions = table["peak_position"].to_numpy(dtype=float,)

    percentages = []
    per_size = []
    for _ in range(n_permutations,):
        shuffled = pd.DataFrame({"protein": proteins,
                                 "position": rng.permutation(positions,),},)
        grouped = shuffled.groupby("protein",)["position"].agg(n_sites="size",
                                                               span=lambda x: x.max() - x.min(),)
        grouped = grouped.loc[grouped["n_sites"] >= min_sites]
        heterogeneous = grouped["span"] >= min_peak_separation
        percentages.append(heterogeneous.mean() * 100,)
        per_size.append(grouped.assign(heterogeneous=heterogeneous,),)

    pooled = pd.concat(per_size,)
    pooled["bin"] = _site_count_bins(pooled["n_sites"],)
    by_size = (pooled.groupby("bin", observed=True,)["heterogeneous"].mean() * 100).round(1,)
    overall = {"null_pct_mean": float(np.mean(percentages,),),
               "null_pct_sd": float(np.std(percentages,),),
               "n_permutations": int(n_permutations,),}
    return overall, by_size.rename("null_pct",).to_frame()


def _site_count_bins(n_sites,):
    """
    Bin a per-protein significant-site count into the reporting groups.

    Args:
        n_sites: Series of per-protein site counts.

    Returns:
        Categorical Series with the bins 2, 3, 4-5, 6-10, >10.

    """
    return pd.cut(n_sites,
                  bins=[1, 2, 3, 5, 10, np.inf,],
                  labels=["2", "3", "4-5", "6-10", ">10",],)


def protein_peak_heterogeneity(df,
                               cell_line,
                               condition="EGF",
                               fdr_threshold=0.05,
                               ffdr_cell_line=None,
                               localization="single",
                               data_type="log2:FC",
                               min_sites=2,
                               min_peak_separation=1,
                               n_permutations=200,
                               random_state=0,
                               site_col="site",
                               protein_col="protein_Id",
                               protein_name_col="protein_name",
                               exclude_full=True,
                               exclude_starve=True,
                               verbose=True,
                               ):
    """
    Count the proteins whose significant phosphosites peak at different timepoints.

    The headline number is the share of proteins carrying at least `min_sites` responsive
    sites whose sites do not all peak at the same timepoint. It is reported next to two
    reference values without which it cannot be read: the permutation null
    (`peak_heterogeneity_null`) and the technical floor (`peak_agreement_within_site`).

    `min_peak_separation` gives a conservative variant. At 1 (default) any difference counts;
    at 2 the protein's earliest and latest peak must be at least two positions apart on the
    timepoint grid, which absorbs the one-timepoint jitter that dominates the technical floor.

    Args:
        df: DataFrame with the composite site key, limma omnibus columns and FC columns.
        cell_line: cell-line prefix whose fold changes define the peak, e.g. "WT".
        condition: condition token without underscores, e.g. "EGF".
        fdr_threshold: omnibus FFDR cutoff, default 0.05.
        ffdr_cell_line: cell line whose omnibus column defines significance (default
            `cell_line`; "ANYLINEC" on the corrected diaPASEF table).
        localization: localization rule, as in `responsive_site_table`.
        data_type: data type whose argmax defines the peak, default "log2:FC".
        min_sites: minimum responsive sites for a protein to enter the denominator, default 2.
        min_peak_separation: required distance between the earliest and latest peak, in
            positions on the timepoint grid, default 1 (any difference).
        n_permutations: permutations for the null, default 200. Set to 0 to skip it.
        random_state: seed for the null.
        site_col: composite site-key column, default "site".
        protein_col: accession column, default "protein_Id".
        protein_name_col: gene/protein name column, default "protein_name".
        exclude_full: if True, drop the 'full' timepoint before ranking the peak.
        exclude_starve: if True, drop the 'starve' timepoint before ranking the peak.
        verbose: if True, print the filtering chain and the result.

    Returns:
        Tuple (per_protein, summary):
          per_protein DataFrame, one row per protein with at least one responsive site:
                      protein_name, n_sites, n_distinct_peaks, peaks (';'-joined, in time
                      order), peak_span (grid positions between earliest and latest) and
                      heterogeneous (bool, NaN for proteins below `min_sites`).
          summary     dict with the counts, the percentages, the null and the technical
                      floor, plus the per-site table under "sites" and the per-site-count
                      breakdown under "by_size".

    """
    table, counts = responsive_site_table(df,
                                          cell_line=cell_line,
                                          condition=condition,
                                          fdr_threshold=fdr_threshold,
                                          ffdr_cell_line=ffdr_cell_line,
                                          localization=localization,
                                          data_type=data_type,
                                          site_col=site_col,
                                          protein_col=protein_col,
                                          protein_name_col=protein_name_col,
                                          exclude_full=exclude_full,
                                          exclude_starve=exclude_starve,
                                          verbose=verbose,)

    timepoints = counts["timepoints"]
    position = {t: i for i, t in enumerate(timepoints,)}
    table = table.assign(peak_position=table["peak"].map(position,),)

    grouped = table.groupby([protein_col, protein_name_col,], dropna=False,)
    per_protein = grouped.agg(n_sites=("peak", "size",),
                              n_distinct_peaks=("peak", "nunique",),
                              peak_span=("peak_position", lambda x: int(x.max() - x.min(),),),
                              peaks=("peak", lambda x: ";".join(sorted(set(x,),
                                                                      key=timepoints.index,),),),
                              ).reset_index()

    qualifies = per_protein["n_sites"] >= min_sites
    per_protein["heterogeneous"] = np.where(qualifies,
                                            per_protein["peak_span"] >= min_peak_separation,
                                            None,)

    multi = per_protein.loc[qualifies]
    n_heterogeneous = int((multi["peak_span"] >= min_peak_separation).sum(),)
    summary = {"cell_line": cell_line,
               "condition": condition,
               "ffdr_cell_line": ffdr_cell_line or cell_line,
               "fdr_threshold": fdr_threshold,
               "localization": localization,
               "min_sites": min_sites,
               "min_peak_separation": min_peak_separation,
               "timepoints": timepoints,
               "n_sites": int(len(table,),),
               "n_proteins_responsive": int(len(per_protein,),),
               "n_proteins_multi_site": int(len(multi,),),
               "n_proteins_heterogeneous": n_heterogeneous,
               "pct_of_multi_site": float(n_heterogeneous / len(multi,) * 100,) if len(multi,) else np.nan,
               "pct_of_all_responsive": float(n_heterogeneous / len(per_protein,) * 100,) if len(per_protein,) else np.nan,
               "counts": counts,
               "sites": table,}

    by_size = multi.assign(bin=_site_count_bins(multi["n_sites"],),)
    summary["by_size"] = (by_size.groupby("bin", observed=True,)
                          .agg(proteins=("heterogeneous", "size",),
                               observed_pct=("peak_span",
                                             lambda x: round(float((x >= min_peak_separation).mean() * 100,), 1,),),))

    if n_permutations:
        null_overall, null_by_size = peak_heterogeneity_null(table,
                                                             protein_col=protein_col,
                                                             min_sites=min_sites,
                                                             min_peak_separation=min_peak_separation,
                                                             n_permutations=n_permutations,
                                                             random_state=random_state,)
        summary.update(null_overall,)
        summary["by_size"] = summary["by_size"].join(null_by_size,)
        summary["by_size"]["excess_pts"] = (summary["by_size"]["observed_pct"]
                                            - summary["by_size"]["null_pct"]).round(1,)

    summary["technical_floor"] = peak_agreement_within_site(df,
                                                            cell_line=cell_line,
                                                            condition=condition,
                                                            fdr_threshold=fdr_threshold,
                                                            ffdr_cell_line=ffdr_cell_line,
                                                            localization=localization,
                                                            data_type=data_type,
                                                            min_peak_separation=min_peak_separation,
                                                            site_col=site_col,
                                                            protein_col=protein_col,
                                                            exclude_full=exclude_full,
                                                            exclude_starve=exclude_starve,)

    if verbose:
        print()
        print(f"  proteins with >= {min_sites} responsive sites : {summary['n_proteins_multi_site']:>6}")
        print(f"  ...sites peak at DIFFERENT timepoints  : {summary['n_proteins_heterogeneous']:>6}"
              f"  =  {summary['pct_of_multi_site']:.1f}%")
        print(f"  as a share of all responsive proteins   : {summary['pct_of_all_responsive']:.1f}%"
              f"  ({summary['n_proteins_heterogeneous']}/{summary['n_proteins_responsive']})")
        if n_permutations:
            print(f"  shuffled-peak null ({n_permutations}x)             : "
                  f"{summary['null_pct_mean']:.1f}% +/- {summary['null_pct_sd']:.1f}%")
        floor = summary["technical_floor"]
        if floor["n_residues_multi_form"]:
            print(f"  technical floor (same residue, {floor['n_residues_multi_form']} residues "
                  f"seen as >1 peptide form): {floor['pct_disagree']:.1f}% disagree")
    return per_protein, summary


def plot_peak_heterogeneity(per_protein,
                            summary,
                            figsize=(15, 4.2,),
                            save_path=None,
                            ):
    """
    Three-panel figure for one `protein_peak_heterogeneity` run.

    Left: how many responsive sites proteins carry, and how many of those proteins are
    heterogeneous. Middle: observed heterogeneity against the permutation null, per
    site-count bin — the null is the bar to beat, and observed sitting below it means the
    sites are more synchronised than chance. Right: the distribution of peak timepoints over
    all sites, which is what the null draws from.

    Args:
        per_protein: per-protein table from `protein_peak_heterogeneity`.
        summary: summary dict from the same call.
        figsize: figure size in inches.
        save_path: output file path, or None to skip saving.

    Returns:
        The matplotlib Figure.

    """
    fig, axes = plt.subplots(1, 3, figsize=figsize,)
    multi = per_protein.loc[per_protein["n_sites"] >= summary["min_sites"]]

    counts = per_protein["n_sites"].clip(upper=11,).value_counts().sort_index()
    labels = [str(int(i,),) if i < 11 else "11+" for i in counts.index]
    axes[0].bar(labels, counts.to_numpy(), color="lightgrey", label="all responsive proteins",)
    hetero = (multi.loc[multi["heterogeneous"] == True, "n_sites"]
              .clip(upper=11,).value_counts().reindex(counts.index,).fillna(0,))
    axes[0].bar(labels, hetero.to_numpy(), color="#2563eb", label="sites peak differently",)
    axes[0].set_xlabel("responsive sites on the protein",)
    axes[0].set_ylabel("proteins",)
    axes[0].set_yscale("log",)
    axes[0].set_title("Proteins by site count",)
    axes[0].legend(fontsize=8,)

    by_size = summary["by_size"]
    x = np.arange(len(by_size,),)
    axes[1].bar(x - 0.2, by_size["observed_pct"], width=0.4, color="#2563eb", label="observed",)
    if "null_pct" in by_size.columns:
        axes[1].bar(x + 0.2, by_size["null_pct"], width=0.4, color="lightgrey", label="shuffled null",)
    floor = summary["technical_floor"]
    if floor["n_residues_multi_form"]:
        axes[1].axhline(floor["pct_disagree"], color="crimson", ls="--", lw=1.2,
                        label=f"technical floor ({floor['pct_disagree']:.0f}%)",)
    axes[1].set_xticks(x,)
    axes[1].set_xticklabels(by_size.index.astype(str,),)
    axes[1].set_xlabel("responsive sites on the protein",)
    axes[1].set_ylabel("% of proteins with differing peaks",)
    axes[1].set_ylim(0, 105,)
    axes[1].set_title("Observed vs null",)
    axes[1].legend(fontsize=8,)

    peaks = summary["sites"]["peak"].value_counts().reindex(summary["timepoints"],).fillna(0,)
    axes[2].bar(peaks.index.astype(str,), peaks.to_numpy(), color="#16a34a",)
    axes[2].set_xlabel("peak timepoint (min)",)
    axes[2].set_ylabel("responsive sites",)
    axes[2].set_title("Where sites peak",)

    fig.suptitle(f"{summary['cell_line']} / {summary['condition']} — "
                 f"{summary['n_proteins_heterogeneous']}/{summary['n_proteins_multi_site']} "
                 f"({summary['pct_of_multi_site']:.1f}%) of multi-site proteins have sites "
                 f"peaking at different timepoints",
                 fontsize=11,)
    fig.tight_layout()
    _save_figure(fig,
                 save_path=save_path,)
    return fig


def compare_peak_heterogeneity(df,
                               cell_lines,
                               condition="EGF",
                               ffdr_cell_line=None,
                               **kwargs,
                               ):
    """
    Run `protein_peak_heterogeneity` over several cell lines and tabulate the result.

    Intended for hme1_diaPASEF, where the same sites are measured in eight cell lines. Pass
    `ffdr_cell_line="ANYLINEC"` to hold the site set fixed across the lines, so the
    comparison is about peak timing rather than about which line limma had power in.

    Args:
        df: DataFrame with the composite site key, limma omnibus columns and FC columns.
        cell_lines: iterable of cell-line prefixes to run.
        condition: condition token without underscores, e.g. "EGF".
        ffdr_cell_line: cell line whose omnibus column defines significance for every run.
            None (default) uses each line's own omnibus column, so the site sets differ.
        **kwargs: forwarded to `protein_peak_heterogeneity` (fdr_threshold, localization,
            min_sites, min_peak_separation, n_permutations, ...).

    Returns:
        Tuple (comparison, results): a DataFrame with one row per cell line, and a dict
        mapping each cell line to its (per_protein, summary) tuple.

    """
    kwargs.setdefault("verbose", False,)
    results = {}
    rows = []
    for cell_line in cell_lines:
        per_protein, summary = protein_peak_heterogeneity(df,
                                                          cell_line=cell_line,
                                                          condition=condition,
                                                          ffdr_cell_line=ffdr_cell_line,
                                                          **kwargs,)
        results[cell_line] = (per_protein, summary,)
        rows.append({"cell_line": cell_line,
                     "sites": summary["n_sites"],
                     "proteins_responsive": summary["n_proteins_responsive"],
                     "proteins_multi_site": summary["n_proteins_multi_site"],
                     "proteins_heterogeneous": summary["n_proteins_heterogeneous"],
                     "pct_of_multi_site": round(summary["pct_of_multi_site"], 1,),
                     "pct_of_all_responsive": round(summary["pct_of_all_responsive"], 1,),
                     "null_pct": round(summary.get("null_pct_mean", np.nan,), 1,),
                     "technical_floor_pct": round(summary["technical_floor"]["pct_disagree"], 1,)
                     if summary["technical_floor"]["n_residues_multi_form"] else np.nan,},)
    return pd.DataFrame(rows,).set_index("cell_line",), results


##############################################################################
# Section 8: Protein-level (proteome) QC — run depth, abundance-dependent bias,
# replicate correlation, technical axes in the PCA, expression of edited genes
##############################################################################

def _replicate_run_columns(df,
                           cell_lines=None,
                           conditions=None,
                           data_type="raw:abs",
                           ):
    """
    Select the per-run (replicate) columns of one data type, in table order.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes; None takes every cell line found in the columns.
        conditions: list of condition substrings, e.g. ["_EGF_"]; None takes every condition found.
        data_type: data type of the replicate columns, e.g. "raw:abs" or "log2:abs".

    Returns:
        List of column names ending in a replicate suffix (_r1, _r2, ...).

    """
    parsed = [_parse_data_column(c) for c in df.columns]
    found = [p for p in parsed if p is not None and p["data_type"] == data_type]
    if cell_lines is None:
        cell_lines = list(dict.fromkeys(p["cell_line"] for p in found))
    if conditions is None:
        conditions = [f"_{c}_" for c in dict.fromkeys(p["condition"] for p in found)]
    cols = ColumnSpec.select(df,
                             cell_lines=cell_lines,
                             data_type=data_type,
                             conditions=conditions,)
    cols = [c for c in cols if _is_replicate_col(c)]
    if not cols:
        raise ValueError(f"No replicate columns found for data_type={data_type!r}.")
    return cols


def _log2_run_values(df,
                     cols,
                     data_type,
                     ):
    """
    Return the selected run columns as log2 values, with zeros and negatives set to NaN.

    Args:
        df: DataFrame holding the columns.
        cols: run columns to take.
        data_type: their data type; values of a 'raw:' type are log2-transformed here, 'log2:'
            values are used as they are.

    Returns:
        DataFrame (proteins x runs) of log2 values; missing stays NaN.

    """
    values = df[cols].astype(float)
    if data_type.startswith("raw:"):
        values = np.log2(values.where(values > 0))
    return values.where(np.isfinite(values))


def _run_annotation(cols,):
    """
    Parse run column names into a table of naming-convention fields.

    Args:
        cols: run column names, e.g. ["WT_raw:abs_EGF_full_r1", ...].

    Returns:
        DataFrame indexed by column name with cell_line, condition, timepoint, replicate and
        group (cell_line_timepoint).

    """
    rows = [_parse_data_column(c) for c in cols]
    table = pd.DataFrame(rows, index=list(cols),)[["cell_line", "condition", "timepoint", "replicate"]]
    table["group"] = table["cell_line"] + "_" + table["timepoint"]
    return table


def run_depth_table(df,
                    cell_lines=None,
                    conditions=None,
                    data_type="raw:abs",
                    shallow_missing=600,
                    ):
    """
    One row per run with its detection depth and intensity level.

    In a label-free proteome every run is measured on its own, so a run that identified fewer
    proteins ("shallow") is also measured worse on the ones it did identify. This table is the
    run-level reference that the other functions of this section are read against.

    `median_log2_common` is taken over the proteins detected in every selected run, so it
    compares runs on the same proteins; `median_log2` (all detected proteins) rises artificially
    in a shallow run because the faint proteins are the ones it loses.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes; None takes all.
        conditions: list of condition substrings, e.g. ["_EGF_"]; None takes all.
        data_type: per-run data type, "raw:abs" (default) or "log2:abs".
        shallow_missing: a run with more missing proteins than this is flagged as shallow.

    Returns:
        DataFrame indexed by run column: cell_line, condition, timepoint, replicate, group,
        n_detected, n_missing, pct_missing, median_log2, median_log2_common, shallow.

    """
    cols = _replicate_run_columns(df,
                                  cell_lines=cell_lines,
                                  conditions=conditions,
                                  data_type=data_type,)
    values = _log2_run_values(df,
                              cols,
                              data_type,)
    common = values.notna().all(axis=1)
    table = _run_annotation(cols,)
    table["n_detected"] = values.notna().sum().astype(int)
    table["n_missing"] = values.isna().sum().astype(int)
    table["pct_missing"] = 100.0 * table["n_missing"] / len(values)
    table["median_log2"] = values.median()
    table["median_log2_common"] = values[common].median()
    table["shallow"] = table["n_missing"] > shallow_missing
    return table


def missingness_by_abundance(df,
                             cell_lines=None,
                             conditions=None,
                             data_type="raw:abs",
                             n_bins=5,
                             figsize=(11, 4),
                             title="Missing values by protein abundance",
                             ):
    """
    Test whether missing values depend on abundance (missing-not-at-random).

    Proteins are binned by their median log2 intensity over the runs that detected them. If
    values were missing at random, every bin would have the same missing fraction. In MS data
    the faint proteins are lost first, so a mean over detected runs overestimates them and any
    imputation must not treat the gaps as random.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes; None takes all.
        conditions: list of condition substrings; None takes all.
        data_type: per-run data type, "raw:abs" (default) or "log2:abs".
        n_bins: number of abundance quantile bins.
        figsize: (width, height) of the figure.
        title: figure title.

    Returns:
        Tuple (bin_table, run_table, fig):
            bin_table  one row per bin: abundance range, proteins, % missing (all runs).
            run_table  runs x bins of % missing, so a shallow run shows where it loses proteins.
            fig        left: % missing per bin; right: % missing per bin for every run.

    """
    cols = _replicate_run_columns(df,
                                  cell_lines=cell_lines,
                                  conditions=conditions,
                                  data_type=data_type,)
    values = _log2_run_values(df,
                              cols,
                              data_type,)
    abundance = values.median(axis=1)
    bins = pd.qcut(abundance, n_bins, labels=[f"Q{i + 1}" for i in range(n_bins)],)
    missing = values.isna()
    bin_table = pd.DataFrame({"abundance_min": abundance.groupby(bins, observed=True).min(),
                              "abundance_max": abundance.groupby(bins, observed=True).max(),
                              "proteins": abundance.groupby(bins, observed=True).size(),
                              "pct_missing": 100.0 * missing.groupby(bins, observed=True).mean().mean(axis=1),})
    run_table = 100.0 * missing.groupby(bins, observed=True).mean().T

    fig, axes = plt.subplots(1, 2, figsize=figsize,)
    axes[0].bar(bin_table.index.astype(str), bin_table["pct_missing"], color="steelblue",)
    axes[0].set_xlabel("abundance bin (Q1 = faintest)")
    axes[0].set_ylabel("% missing")
    axes[0].set_title("all runs")
    for _, row in run_table.iterrows():
        axes[1].plot(run_table.columns.astype(str), row.to_numpy(), color="0.5", alpha=0.35, lw=0.8,)
    axes[1].set_xlabel("abundance bin (Q1 = faintest)")
    axes[1].set_ylabel("% missing")
    axes[1].set_title("one line per run")
    fig.suptitle(title)
    fig.tight_layout()
    return bin_table, run_table, fig


def abundance_dependent_bias(df,
                             cell_lines=None,
                             conditions=None,
                             data_type="raw:abs",
                             n_bins=5,
                             min_detected_frac=1.0,
                             ):
    """
    Measure, per run, how its deviation from the consensus depends on protein abundance.

    For each protein the reference is its median log2 intensity over all selected runs. Each run's
    deviation from the reference is centred on the run's own median (that removes a plain
    loading offset, which a normalisation would fix), then summarised per abundance bin. A good
    run is flat. A run whose faint proteins read high and bright proteins read low is
    "compressed": its dynamic range is squeezed, so no single scaling factor can correct it, and
    fold changes computed with it are biased in an abundance-dependent way.

    `compression` = bias of the brightest bin minus bias of the faintest bin (negative =
    compressed). Estimated only on proteins detected in at least `min_detected_frac` of the runs;
    with the default 1.0 every run is judged on the same proteins, which limits (but does not
    remove) the contribution of left-censoring in shallow runs.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes; None takes all.
        conditions: list of condition substrings; None takes all.
        data_type: per-run data type, "raw:abs" (default) or "log2:abs".
        n_bins: number of abundance quantile bins.
        min_detected_frac: fraction of runs a protein must be detected in to be used.

    Returns:
        Tuple (bias_table, summary):
            bias_table  runs x bins of the median centred deviation (log2).
            summary     one row per run: loading_offset (median deviation, log2), compression,
                        iqr_deviation (spread of the centred deviation = noise), n_proteins.

    """
    cols = _replicate_run_columns(df,
                                  cell_lines=cell_lines,
                                  conditions=conditions,
                                  data_type=data_type,)
    values = _log2_run_values(df,
                              cols,
                              data_type,)
    keep = values.notna().mean(axis=1) >= min_detected_frac
    values = values[keep]
    if len(values) < 10 * n_bins:
        raise ValueError(f"abundance_dependent_bias: only {len(values)} proteins pass "
                         f"min_detected_frac={min_detected_frac}.")
    reference = values.median(axis=1)
    deviation = values.sub(reference, axis=0)
    loading = deviation.median()
    centred = deviation - loading
    bins = pd.qcut(reference, n_bins, labels=[f"Q{i + 1}" for i in range(n_bins)],)
    bias_table = centred.groupby(bins, observed=True).median().T
    summary = pd.DataFrame({"loading_offset": loading,
                            "compression": bias_table.iloc[:, -1] - bias_table.iloc[:, 0],
                            "iqr_deviation": centred.quantile(0.75) - centred.quantile(0.25),
                            "n_proteins": int(len(values)),})
    return bias_table, summary


def plot_abundance_bias(bias_table,
                        run_table,
                        highlight=None,
                        x_metric="n_missing",
                        y_metric="compression",
                        summary=None,
                        figsize=(13, 4.5),
                        title="Abundance-dependent bias per run",
                        ):
    """
    Plot the abundance-dependent bias of every run, with the flagged runs highlighted.

    Left: centred deviation per abundance bin, one line per run (grey), highlighted runs in
    colour. Right: one run metric against another (default: compression against the number of
    missing proteins), which shows whether the distortion follows run depth.

    Args:
        bias_table: first output of abundance_dependent_bias (runs x bins).
        run_table: run_depth_table output (provides x_metric when it is a depth column).
        highlight: list of run columns to colour and label; None highlights none.
        x_metric: column of run_table or summary for the x axis of the right panel.
        y_metric: column of summary or run_table for the y axis of the right panel.
        summary: second output of abundance_dependent_bias.
        figsize: (width, height) of the figure.
        title: figure title.

    Returns:
        matplotlib Figure.

    """
    highlight = list(highlight or [])
    metrics = run_table.join(summary, how="left",) if summary is not None else run_table
    fig, axes = plt.subplots(1, 2, figsize=figsize,)
    x_bins = bias_table.columns.astype(str)
    for run, row in bias_table.iterrows():
        if run in highlight:
            continue
        axes[0].plot(x_bins, row.to_numpy(), color="0.6", alpha=0.35, lw=0.8,)
    colours = plt.cm.tab10(np.linspace(0, 1, max(len(highlight), 1)))
    for colour, run in zip(colours, highlight):
        if run in bias_table.index:
            axes[0].plot(x_bins, bias_table.loc[run].to_numpy(), color=colour, lw=1.8,
                         label=re.sub(r"_(?:raw|log2):[a-z]+_", " ", run),)
    axes[0].axhline(0, color="black", lw=0.6, ls="--",)
    axes[0].set_xlabel("abundance bin (Q1 = faintest)")
    axes[0].set_ylabel("centred deviation from consensus (log2)")
    if highlight:
        axes[0].legend(fontsize=7, frameon=False,)

    axes[1].scatter(metrics[x_metric], metrics[y_metric], s=22, color="steelblue", alpha=0.8,)
    for run in highlight:
        if run in metrics.index:
            axes[1].annotate(re.sub(r"_(?:raw|log2):[a-z]+_", " ", run),
                             (metrics.at[run, x_metric], metrics.at[run, y_metric]),
                             fontsize=6, xytext=(3, 3), textcoords="offset points",)
    axes[1].axhline(0, color="black", lw=0.6, ls="--",)
    axes[1].set_xlabel(x_metric)
    axes[1].set_ylabel(y_metric)
    rho = metrics[[x_metric, y_metric]].corr(method="spearman").iloc[0, 1]
    axes[1].set_title(f"Spearman rho = {rho:.2f}")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def replicate_correlation_summary(df,
                                  cell_lines=None,
                                  conditions=None,
                                  data_type="raw:abs",
                                  method="pearson",
                                  center=True,
                                  ):
    """
    Per run: how well it correlates with its own replicates, its own cell line and everything else.

    Raw intensities of any two proteome runs correlate at ~0.99 because protein abundance spans
    orders of magnitude, so plain correlations cannot single out a bad run. With center=True each
    protein is first centred on its mean over the selected runs, and the correlation is computed
    on what is left: the run-to-run differences. Computed on proteins detected in every run.

    `nearest_cell_line` is the cell line whose runs (excluding the run itself) correlate best
    with the run on average. Clonal lines usually carry their own proteome signature, so a run
    whose nearest line is not its own is a candidate sample swap or label error — unless the
    two lines are expected to be alike (e.g. two clones of the same edit), or the run is shallow:
    shallow runs share the same technical distortion and tend to correlate with each other.

    Args:
        df: DataFrame following the project naming convention.
        cell_lines: list of cell-line prefixes; None takes all.
        conditions: list of condition substrings; None takes all.
        data_type: per-run data type, "raw:abs" (default) or "log2:abs".
        method: "pearson" or "spearman".
        center: centre every protein on its mean over the runs before correlating.

    Returns:
        Tuple (summary, corr):
            summary  one row per run: r_replicates (mean over the other replicates of the same
                     cell line x timepoint), r_cell_line (other runs of the same line, other
                     timepoints), r_other_lines, nearest_cell_line, own_line_is_nearest,
                     z_replicates (robust z of r_replicates over all runs; strongly negative =
                     the run disagrees with its replicates).
            corr     runs x runs correlation matrix.

    """
    cols = _replicate_run_columns(df,
                                  cell_lines=cell_lines,
                                  conditions=conditions,
                                  data_type=data_type,)
    values = _log2_run_values(df,
                              cols,
                              data_type,).dropna()
    if center:
        values = values.sub(values.mean(axis=1), axis=0)
    corr = values.corr(method=method)
    annotation = _run_annotation(cols,)
    rows = []
    for run in cols:
        others = annotation.drop(index=run)
        same_group = others.index[others["group"] == annotation.at[run, "group"]]
        same_line = others.index[(others["cell_line"] == annotation.at[run, "cell_line"])
                                 & (others["group"] != annotation.at[run, "group"])]
        other_lines = others.index[others["cell_line"] != annotation.at[run, "cell_line"]]
        by_line = corr.loc[run, others.index].groupby(others["cell_line"]).mean()
        rows.append({"run": run,
                     "r_replicates": corr.loc[run, same_group].mean() if len(same_group) else np.nan,
                     "r_cell_line": corr.loc[run, same_line].mean() if len(same_line) else np.nan,
                     "r_other_lines": corr.loc[run, other_lines].mean() if len(other_lines) else np.nan,
                     "nearest_cell_line": by_line.idxmax(),})
    summary = annotation.join(pd.DataFrame(rows).set_index("run"))
    summary["own_line_is_nearest"] = summary["nearest_cell_line"] == summary["cell_line"]
    centre = summary["r_replicates"].median()
    scale = 1.4826 * (summary["r_replicates"] - centre).abs().median()
    summary["z_replicates"] = (summary["r_replicates"] - centre) / scale if scale > 0 else np.nan
    summary.attrs["n_proteins"] = int(len(values))
    return summary, corr


def pc_run_association(pca_df,
                       run_table,
                       n_pcs=5,
                       numeric=("n_missing", "median_log2_common",),
                       categorical=("cell_line", "timepoint", "replicate",),
                       ):
    """
    Say what each principal component follows: run depth, intensity, cell line, timepoint or replicate.

    Numeric run properties are scored with the Spearman correlation to the PC scores; categorical
    ones with eta squared, the share of the PC's variance explained by the groups (0..1). A
    leading PC that follows n_missing more than cell line or timepoint is a technical axis.

    Args:
        pca_df: third output of pca_plot_interactive (columns 'sample' and PC1, PC2, ...).
        run_table: run_depth_table output; runs are matched on cell line, condition, timepoint and
            replicate, so its data type does not have to match the PCA's.
        n_pcs: number of leading PCs to score.
        numeric: run_table columns scored with Spearman's rho.
        categorical: run_table columns scored with eta squared.

    Returns:
        DataFrame, one row per PC with 'rho_<numeric>' and 'eta2_<categorical>' columns
        (explained variance is not included; take it from the PCA).

    """
    def _run_key(col):
        fields = _parse_data_column(col,)
        return None if fields is None else "|".join((fields["cell_line"], fields["condition"],
                                                     fields["timepoint"], fields["replicate"],))

    # match runs on their naming fields, so a log2:abs PCA can be read against a raw:abs run table
    scores = pca_df.set_index(pca_df["sample"].map(_run_key))
    pcs = [c for c in scores.columns if re.fullmatch(r"PC\d+", str(c))][:n_pcs]
    properties = run_table[list(numeric) + list(categorical)].copy()
    properties.index = properties.index.map(_run_key)
    merged = scores[pcs].join(properties, how="inner",)
    if merged.empty:
        raise ValueError("pc_run_association: no run of pca_df is in run_table.")
    rows = {}
    for pc in pcs:
        values = merged[pc].astype(float)
        row = {}
        for name in numeric:
            row[f"rho_{name}"] = values.corr(merged[name].astype(float), method="spearman",)
        total = float(((values - values.mean()) ** 2).sum())
        for name in categorical:
            group_mean = values.groupby(merged[name]).transform("mean")
            row[f"eta2_{name}"] = float(((group_mean - values.mean()) ** 2).sum()) / total if total > 0 else np.nan
        rows[pc] = row
    return pd.DataFrame(rows).T


def protein_level_by_line(df,
                          proteins,
                          reference_line="WT",
                          cell_lines=None,
                          conditions=None,
                          data_type="log2:abs",
                          key="protein_name",
                          ):
    """
    Mean abundance of selected proteins in every cell line, relative to a reference line.

    Used to check the edited genes of the mutant lines: each value is the mean log2 intensity
    of the protein over all runs of a line (every timepoint pooled; proteome changes within 90
    min are small) minus the same mean in the reference line. Read the diagonal (each edited
    protein in its own line) against the rest of its row: a knock-in that changes expression or
    stability, or a line that lost the protein, stands out there.

    Args:
        df: DataFrame following the project naming convention.
        proteins: protein names to report, e.g. ["EGFR", "BRAF"].
        reference_line: cell line the differences are taken against.
        cell_lines: list of cell-line prefixes; None takes all.
        conditions: list of condition substrings; None takes all.
        data_type: per-run data type, "log2:abs" (default) or "raw:abs".
        key: column holding the protein names.

    Returns:
        Tuple (delta, detected):
            delta     proteins x cell lines, mean log2 minus the reference line's mean.
            detected  proteins x cell lines, number of runs that detected the protein.

    """
    cols = _replicate_run_columns(df,
                                  cell_lines=cell_lines,
                                  conditions=conditions,
                                  data_type=data_type,)
    values = _log2_run_values(df,
                              cols,
                              data_type,)
    values.index = df[key].astype(str).to_numpy()
    present = [p for p in proteins if p in values.index]
    missing = [p for p in proteins if p not in values.index]
    if missing:
        print(f"protein_level_by_line: not in the table: {missing}")
    lines = _run_annotation(cols,)["cell_line"]
    sub = values.loc[present]
    means = sub.T.groupby(lines).mean().T
    detected = sub.notna().T.groupby(lines).sum().T
    order = list(dict.fromkeys(lines))
    delta = means[order].sub(means[reference_line], axis=0)
    return delta, detected[order]


def limma_contrast_depth(df,
                         run_table,
                         reference_line="WT",
                         control="starve",
                         condition="EGF",
                         fdr=0.05,
                         ):
    """
    One row per limma contrast with its number of hits and the depth of the runs behind it.

    In a label-free dataset whose runs differ in depth, a contrast can produce many "hits" only
    because one of its two groups is made of shallow, distorted runs. This table puts each
    contrast's hit count next to the quality of the runs it compares, so that can be checked
    directly. Two families are recognised, as written by limma_for_pvalues_proteomics.rmd:
      - timepoint vs control:  {line}_log2:FDR_{condition}_{tp}       compares {line}_{tp} with {line}_{control}
      - line vs reference:     {line}_log2:FDRvsWT_{condition}_{tp}   compares {line}_{tp} with {reference}_{tp}

    Args:
        df: table with the merged limma columns.
        run_table: run_depth_table output (one row per run with group, n_missing, shallow).
        reference_line: reference cell line of the vs-reference family.
        control: control timepoint of the vs-control family.
        condition: treatment field of the limma columns, e.g. "EGF".
        fdr: FDR threshold for the hit count.

    Returns:
        DataFrame, one row per contrast: family, cell_line, timepoint, contrast, n_tested,
        n_hits, runs (runs in the two groups), shallow_runs (of those, flagged shallow),
        mean_missing (mean missing proteins of those runs), max_missing.

    """
    pattern = re.compile(rf"^(?P<line>[^_]+)_log2:FDR(?P<tag>vs[A-Za-z0-9]+)?_{condition}_(?P<tp>[^_]+)$")
    rows = []
    for col in df.columns:
        match = pattern.match(col)
        if match is None or match["tp"] == "omnibus":
            continue
        line, tp, tag = match["line"], match["tp"], match["tag"]
        if tag:
            family, groups = "vs reference", [f"{line}_{tp}", f"{reference_line}_{tp}"]
        else:
            family, groups = "vs control", [f"{line}_{tp}", f"{line}_{control}"]
        runs = run_table[run_table["group"].isin(groups)]
        rows.append({"family": family,
                     "cell_line": line,
                     "timepoint": tp,
                     "contrast": f"{groups[0]} - {groups[1]}",
                     "n_tested": int(df[col].notna().sum()),
                     "n_hits": int((df[col] < fdr).sum()),
                     "runs": int(len(runs)),
                     "shallow_runs": int(runs["shallow"].sum()),
                     "mean_missing": float(runs["n_missing"].mean()),
                     "max_missing": int(runs["n_missing"].max()),})
    return pd.DataFrame(rows)


def plot_contrast_depth(table,
                        x="max_missing",
                        log_y=True,
                        figsize=(950, 550),
                        title="limma hits vs depth of the runs compared",
                        ):
    """
    Interactive scatter of limma hits per contrast against the depth of the runs it compares.

    One point per contrast, coloured by family; hover shows the contrast and its run counts, and
    clicking a legend entry hides or shows a family. If the hit count rises with the depth
    metric, the hits are driven by run quality rather than biology.

    Args:
        table: limma_contrast_depth output.
        x: column for the x axis, e.g. "max_missing", "mean_missing" or "shallow_runs".
        log_y: plot hits on a log axis (hits + 1).
        figsize: (width, height) in pixels.
        title: figure title.

    Returns:
        plotly Figure.

    """
    plot_table = table.assign(hits_plus_1=table["n_hits"] + 1)
    rho = table[[x, "n_hits"]].corr(method="spearman").iloc[0, 1]
    fig = px.scatter(plot_table,
                     x=x,
                     y="hits_plus_1" if log_y else "n_hits",
                     color="family",
                     symbol="timepoint",
                     hover_name="contrast",
                     hover_data={"n_hits": True, "n_tested": True, "shallow_runs": True,
                                 "mean_missing": ":.0f", "max_missing": True, "hits_plus_1": False,},
                     log_y=log_y,
                     title=f"{title}  (Spearman rho = {rho:.2f})",
                     width=figsize[0],
                     height=figsize[1],)
    fig.update_traces(marker=dict(size=11, line=dict(width=1, color="DarkSlateGrey")))
    fig.update_layout(plot_bgcolor="white",
                      yaxis_title="proteins at FDR < 0.05 (+1)" if log_y else "proteins at FDR < 0.05",)
    return fig


def pvalue_histograms(df,
                      pvalue_columns,
                      ncols=6,
                      bins=40,
                      panel_size=(2.6, 2.0),
                      title="limma p-value distributions",
                      ):
    """
    One p-value histogram per test, the standard calibration check for a differential analysis.

    A well-behaved test gives a flat histogram (the null proteins) with a peak at 0 (the true
    changes). A hump in the middle or a peak near 1 points at a model that does not fit
    (wrong variance, unmodelled structure); a large peak at 0 in a contrast where little should
    change points at a technical difference between the two groups. Untested proteins (NaN) are
    left out; the panel title gives the number tested.

    Args:
        df: table with the p-value columns.
        pvalue_columns: columns to plot, in panel order.
        ncols: panels per row.
        bins: histogram bins on [0, 1].
        panel_size: (width, height) of one panel in inches.
        title: figure title.

    Returns:
        matplotlib Figure.

    """
    nrows = int(np.ceil(len(pvalue_columns) / ncols))
    fig, axes = plt.subplots(nrows,
                             ncols,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             squeeze=False,
                             sharex=True,)
    for ax, col in zip(axes.ravel(), pvalue_columns):
        values = df[col].dropna()
        ax.hist(values, bins=bins, range=(0, 1), color="steelblue",)
        ax.axhline(len(values) / bins, color="black", lw=0.6, ls="--",)
        label = re.sub(r"_log2:[A-Za-z]+_EGF_", " ", col)
        ax.set_title(f"{label} (n={len(values)})", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(pvalue_columns):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def shared_error_pattern(df,
                         run_table,
                         cell_lines=None,
                         conditions=None,
                         data_type="raw:abs",
                         good_max_missing=250,
                         bad_min_missing=600,
                         ):
    """
    Test whether degraded runs carry a common error pattern, whatever sample was in the vial.

    For every run, its deviation from the mean of the good runs of the SAME cell line (the run
    itself excluded) is computed protein by protein, on the proteins detected in every run. Within
    90 min the proteome barely changes, so for a good run this deviation is mostly random noise.
    The deviations are then correlated between runs of DIFFERENT cell lines, so that real
    differences between lines cannot contribute:

      - good vs good ~ 0: random noise is not shared.
      - bad vs bad clearly > 0: degraded runs distort the same proteins in the same direction.
        This is a property of the acquisition, not of the sample.

    Why it matters: if a group contains two degraded runs, they agree with each other because they
    share this pattern. limma then sees two replicates that move together and calls the change
    significant, so the error looks like a reproducible difference in protein level.

    Args:
        df: DataFrame following the project naming convention.
        run_table: run_depth_table output for the same runs (gives n_missing per run).
        cell_lines: list of cell-line prefixes; None takes all.
        conditions: list of condition substrings; None takes all.
        data_type: per-run data type, "raw:abs" (default) or "log2:abs".
        good_max_missing: runs with at most this many missing proteins are "good", and only they
            form the reference of their cell line.
        bad_min_missing: runs with more missing proteins than this are "bad"; the rest are "mild".

    Returns:
        Tuple (pairs, per_run, corr):
            pairs    one row per tier pair (bad-bad, bad-mild, ...): n_pairs, mean_r, median_r,
                     over pairs of runs from different cell lines.
            per_run  one row per run: cell_line, n_missing, tier, n_reference_runs, r_with_bad
                     and r_with_good (mean correlation of its deviation with the bad / good runs
                     of the other cell lines). A high r_with_bad = the run carries the
                     degradation pattern.
            corr     runs x runs correlation matrix of the deviations.

    """
    cols = _replicate_run_columns(df,
                                  cell_lines=cell_lines,
                                  conditions=conditions,
                                  data_type=data_type,)
    values = _log2_run_values(df,
                              cols,
                              data_type,).dropna()
    missing = run_table["n_missing"].reindex(cols)
    if missing.isna().any():
        raise ValueError("shared_error_pattern: run_table does not cover every selected run.")
    annotation = _run_annotation(cols,)
    tier = pd.Series(np.where(missing <= good_max_missing, "good",
                              np.where(missing > bad_min_missing, "bad", "mild")),
                     index=cols,)

    deviations, n_reference = {}, {}
    for run in cols:
        reference = [r for r in cols
                     if r != run and annotation.at[r, "cell_line"] == annotation.at[run, "cell_line"]
                     and tier[r] == "good"]
        n_reference[run] = len(reference)
        if reference:
            deviations[run] = values[run] - values[reference].mean(axis=1)
    deviation = pd.DataFrame(deviations)
    corr = deviation.corr()

    line = annotation["cell_line"]
    order = ["bad", "mild", "good"]
    rows = []
    for i, tier_a in enumerate(order):
        for tier_b in order[i:]:
            vals = [corr.at[a, b] for a in corr.index for b in corr.columns
                    if a < b and line[a] != line[b]
                    and {tier[a], tier[b]} == {tier_a, tier_b}]
            if vals:
                rows.append({"pair": f"{tier_a} - {tier_b}",
                             "n_pairs": len(vals),
                             "mean_r": float(np.mean(vals)),
                             "median_r": float(np.median(vals)),})
    pairs = pd.DataFrame(rows).set_index("pair")

    per_run = pd.DataFrame({"cell_line": line,
                            "n_missing": missing,
                            "tier": tier,
                            "n_reference_runs": pd.Series(n_reference),})
    for label in ("bad", "good"):
        per_run[f"r_with_{label}"] = [
            corr.loc[run, [r for r in corr.columns if tier[r] == label and line[r] != line[run]]].mean()
            if run in corr.index else np.nan
            for run in cols]
    per_run.attrs["n_proteins"] = int(len(deviation))
    return pairs, per_run, corr


def plot_shared_error_heatmap(corr,
                              per_run,
                              figsize=(13, 11),
                              title="Correlation of run deviations (ordered: bad → mild → good, then by missing proteins)",
                              ):
    """
    Heatmap of the shared_error_pattern correlation matrix, runs ordered by quality.

    With the bad runs first, a block of positive correlation in the top-left corner is the shared
    degradation pattern. The good runs in the bottom-right should look like noise around 0. Pairs
    from the same cell line are not masked, so the diagonal blocks of each line also carry real
    line-specific structure; read the block pattern, not single cells.

    Args:
        corr: third output of shared_error_pattern.
        per_run: second output of shared_error_pattern.
        figsize: (width, height) of the figure.
        title: figure title.

    Returns:
        matplotlib Figure.

    """
    rank = {"bad": 0, "mild": 1, "good": 2}
    order = (per_run.loc[corr.index]
             .assign(rank=lambda t: t["tier"].map(rank))
             .sort_values(["rank", "n_missing"], ascending=[True, False])
             .index)
    matrix = corr.loc[order, order]
    labels = [f"{re.sub(r'_(?:raw|log2):[a-z]+_EGF_', ' ', run)} [{per_run.at[run, 'tier']}]" for run in order]
    fig, ax = plt.subplots(figsize=figsize,)
    sns.heatmap(matrix, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "correlation of deviations"},)
    boundaries = np.cumsum([int((per_run.loc[order, "tier"] == t).sum()) for t in ("bad", "mild")])
    for b in boundaries:
        ax.axhline(b, color="black", lw=1.2)
        ax.axvline(b, color="black", lw=1.2)
    ax.tick_params(labelsize=5)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig

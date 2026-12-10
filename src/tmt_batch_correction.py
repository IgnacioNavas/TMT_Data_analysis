"""
Plex and channel corrections for TMT experiments, plus the PCA helpers used to judge them.

Three effects are separated (see additional_info.md, section 7):

    plex difference            shared by all channels of one plex, per site      -> correct_plex_effect
    channel offset, random     one channel in one plex disagrees with the         -> correct_channel_consensus
                               replicates of the same sample in the other plexes     (mode="random" / "total")
    channel offset, shared     one channel moved the same way in every plex       -> correct_channel_consensus
                                                                                     (mode="total" only)

Unlike transformations.correct_channel_offsets (kept untouched), the channel correction here does not
anchor on the reference (starve) channel: every channel, starve included, is compared with the same
channel in the other plexes, and the replicates are moved to their MEDIAN, not their mean.

All corrections work in log2 on the raw (linear) intensities and write raw intensities back, so the
standard chain (run_all_transformations) is run on the corrected table afterwards. Zeros and NaN are
treated as missing and are never filled.
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.transformations import parse_columns, _sort_timepoints


def physical_channel_layout(df: pd.DataFrame,
                            cell_line: str = "WT",
                            data_type: str = "raw:abs",
                            conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                            shared_timepoints: tuple = ("full", "starve",),) -> pd.DataFrame:
    """
    Map every replicate column to the physical TMT channel it comes from.

    The control samples (full, starve) are one physical channel per plex, but the table stores them
    once per condition (EGF / INS / EGFnINS). Those copies are recognised here so that a plex is
    described by its real channels and every copy later receives the same correction factor. A
    shared timepoint whose copies are NOT identical is treated as separate channels, with a warning.

    Args:
        df: DataFrame with {cell_line}_{data_type}_{treatment}_{timepoint}_{replicate} columns.
        cell_line: cell line prefix, e.g. 'WT'.
        data_type: data type of the replicate columns, e.g. 'raw:abs' or 'log2:abs'.
        conditions: condition tokens with underscores, e.g. ['_EGF_', '_INS_'].
        shared_timepoints: timepoints that are one physical sample shared by all conditions.

    Returns:
        DataFrame with one row per column: column, condition, timepoint, plex (replicate label),
        channel (physical channel id, e.g. 'starve' or 'EGF_5') and primary (True for the one copy
        of each physical channel that is used for estimation).
    """
    groups = parse_columns(df,
                           cell_lines=[cell_line],
                           data_type=data_type,
                           conditions=conditions,
                           replicates=True,)[cell_line]
    records = []
    for condition, timepoints in groups.items():
        for timepoint, cols in timepoints.items():
            for col in cols:
                records.append({"column": col,
                                "condition": condition.strip('_'),
                                "timepoint": timepoint,
                                "plex": col.split('_')[-1],})
    if not records:
        raise ValueError(f"physical_channel_layout: no '{data_type}' replicate columns for '{cell_line}'.")
    layout = pd.DataFrame(records).drop_duplicates("column").reset_index(drop=True)

    layout["channel"] = layout["condition"] + "_" + layout["timepoint"]
    for timepoint in shared_timepoints:
        is_tp = layout["timepoint"] == timepoint
        identical = True
        for _, copies in layout[is_tp].groupby("plex"):
            first = df[copies["column"].iloc[0]]
            identical &= all(first.equals(df[c]) for c in copies["column"].iloc[1:])
        if identical:
            layout.loc[is_tp, "channel"] = timepoint
        elif is_tp.any():
            warnings.warn(f"physical_channel_layout: the '{timepoint}' copies differ between conditions — "
                          "treated as separate channels.")
    layout["primary"] = ~layout.duplicated(["channel", "plex"])
    return layout


def _channel_order(layout: pd.DataFrame,) -> list:
    """
    Order the physical channels: shared controls first, then condition by condition in time order.

    Args:
        layout: table returned by physical_channel_layout.

    Returns:
        List of channel ids.
    """
    primary = layout[layout["primary"]].drop_duplicates("channel")
    shared = primary[primary["channel"] == primary["timepoint"]]
    order = _sort_timepoints(shared["timepoint"].tolist())
    for condition in primary["condition"].drop_duplicates():
        sub = primary[(primary["condition"] == condition) & (primary["channel"] != primary["timepoint"])]
        by_timepoint = dict(zip(sub["timepoint"], sub["channel"]))
        order += [by_timepoint[tp] for tp in _sort_timepoints(list(by_timepoint))]
    return order


def log2_cube(df: pd.DataFrame,
              layout: pd.DataFrame,
              already_log2: bool = False,) -> tuple:
    """
    Arrange the physical channels as a sites x plexes x channels array of log2 intensities.

    Args:
        df: DataFrame holding the columns listed in layout.
        layout: table returned by physical_channel_layout.
        already_log2: True if the columns are log2 values; False (raw) takes log2 and turns
            zeros / negatives into NaN.

    Returns:
        Tuple (cube, plexes, channels): float array of shape (n_sites, n_plexes, n_channels) with
        NaN where a plex has no such channel or the value is missing, and the two axis labels.
    """
    plexes = sorted(layout["plex"].unique())
    channels = _channel_order(layout)
    cube = np.full((len(df), len(plexes), len(channels)), np.nan)
    for row in layout[layout["primary"]].itertuples():
        values = df[row.column].to_numpy(dtype=float)
        if not already_log2:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.where(values > 0, np.log2(values), np.nan)
        cube[:, plexes.index(row.plex), channels.index(row.channel)] = values
    return cube, plexes, channels


def correct_plex_effect(df: pd.DataFrame,
                        cell_line: str = "WT",
                        data_type: str = "raw:abs",
                        conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                        shared_timepoints: tuple = ("full", "starve",),) -> tuple:
    """
    Remove, site by site, the level difference between TMT plexes.

    In each plex a site has its own overall level (different PSMs, co-isolation, amount injected).
    Every plex holds every sample once, so the mean of the site over the physical channels of a
    plex plays the role of a bridge channel:

        level[s, r] = mean over channels of log2 x[s, r, k]
        corrected   = log2 x[s, r, k] - level[s, r] + mean over the site's plexes of level[s, r]

    It is one constant per site and plex, so every within-plex difference — every log2:FC — is
    unchanged. What changes is the per-replicate intensity (log2:abs), and with it the replicate
    SD / CV, PCA and heatmaps. A site seen in a single plex is left as it is.

    If a site misses some channels in a plex (rare: TMT missingness is plex-wise), the level is
    computed only from the channels present in every plex where the site was detected, so the
    plexes are compared on the same samples.

    Limma: keep the plex term in the design. With it the statistics are the same on corrected and
    uncorrected values; dropping it on corrected data would overstate the degrees of freedom.

    Args:
        df: DataFrame with raw (linear) replicate columns.
        cell_line: cell line prefix, e.g. 'WT'.
        data_type: raw intensity data type; must start with 'raw:'.
        conditions: condition tokens with underscores.
        shared_timepoints: timepoints that are one physical sample shared by all conditions.

    Returns:
        Tuple (corrected_df, plex_shift):
            corrected_df  copy of df with the selected raw columns divided by 2**shift. Derived
                          columns already present are NOT recomputed (re-run the transformations).
            plex_shift    DataFrame (index of df, one column per plex) with the log2 amount removed
                          from that site in that plex; 0 where nothing was changed.
    """
    if not data_type.startswith("raw:"):
        raise ValueError(f"correct_plex_effect: expects a raw (linear) data_type, got '{data_type}'.")
    layout = physical_channel_layout(df,
                                     cell_line=cell_line,
                                     data_type=data_type,
                                     conditions=conditions,
                                     shared_timepoints=shared_timepoints,)
    cube, plexes, _ = log2_cube(df,
                                layout,)
    observed = ~np.isnan(cube)
    detected = observed.any(axis=2)                                    # site seen in this plex at all
    usable = (observed | ~detected[:, :, None]).all(axis=1)            # channel present in all its plexes
    masked = np.where(usable[:, None, :], cube, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)       # all-NaN rows: site absent
        level = np.nanmean(masked, axis=2)
        target = np.nanmean(level, axis=1)
    shift = np.nan_to_num(level - target[:, None], nan=0.0)

    result = df.copy()
    for row in layout.itertuples():
        factor = 2.0 ** shift[:, plexes.index(row.plex)]
        result[row.column] = result[row.column].astype(float) / factor
    plex_shift = pd.DataFrame(shift,
                              index=df.index,
                              columns=plexes,)
    return result, plex_shift


def channel_median_matrix(df: pd.DataFrame,
                          layout: pd.DataFrame,
                          min_common_sites: int = 200,) -> tuple:
    """
    Median level of every physical channel in every plex, measured site by site on the same sites.

    Only sites quantified in every channel of every plex ("common" sites) are used. Each site is
    first centred on its own mean over all samples, and the median of those centred values is taken
    per sample: a paired estimate (every site is compared with itself in the other samples), which
    is more precise than comparing plain column medians. Differences between entries are what
    matter; the overall level is close to 0.

    Args:
        df: DataFrame with raw (linear) replicate columns.
        layout: table returned by physical_channel_layout for those columns.
        min_common_sites: smallest number of common sites accepted.

    Returns:
        Tuple (matrix, n_common): DataFrame plexes x channels of site-centred medians (log2), and the
        number of sites used.
    """
    cube, plexes, channels = log2_cube(df,
                                       layout,)
    common = ~np.isnan(cube).any(axis=(1, 2))
    n_common = int(common.sum())
    if n_common < min_common_sites:
        raise ValueError(f"channel_median_matrix: only {n_common} sites are quantified in every channel "
                         f"(min_common_sites={min_common_sites}).")
    centred = cube[common] - cube[common].mean(axis=(1, 2), keepdims=True)
    matrix = pd.DataFrame(np.median(centred, axis=0),
                          index=plexes,
                          columns=channels,)
    return matrix, n_common


def median_polish(matrix: pd.DataFrame,
                  max_iter: int = 100,
                  tol: float = 1e-10,) -> tuple:
    """
    Tukey median polish of a plexes x channels matrix: matrix = plex level + channel level + residual.

    The channel level is the median over plexes, so when three plexes agree and one is off, the
    three set it, and with two against two it is the midpoint. The plex level is the median over
    channels, so a single bad channel (the reference channel included) does not define the level
    of its plex: its error ends up in its own residual.

    Args:
        matrix: DataFrame, rows = plexes, columns = physical channels.
        max_iter: maximum number of sweeps.
        tol: stop when a sweep changes no level by more than this.

    Returns:
        Tuple (plex_level, channel_level, residual): plex_level is a Series centred on median 0,
        channel_level a Series carrying the overall level, residual a DataFrame like matrix.
    """
    residual = matrix.to_numpy(dtype=float).copy()
    row = np.zeros(residual.shape[0])
    col = np.zeros(residual.shape[1])
    for sweep in range(max_iter):
        col_step = np.median(residual, axis=0)
        residual -= col_step[None, :]
        col += col_step
        row_step = np.median(residual, axis=1)
        residual -= row_step[:, None]
        row += row_step
        if max(np.abs(col_step).max(), np.abs(row_step).max()) < tol and sweep > 0:
            break
    centre = np.median(row)
    return (pd.Series(row - centre, index=matrix.index, name="plex_level"),
            pd.Series(col + centre, index=matrix.columns, name="channel_level"),
            pd.DataFrame(residual, index=matrix.index, columns=matrix.columns),)


def correct_channel_consensus(df: pd.DataFrame,
                              cell_line: str = "WT",
                              data_type: str = "raw:abs",
                              conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
                              shared_timepoints: tuple = ("full", "starve",),
                              mode: str = "random",
                              reference: str = "starve",
                              min_common_sites: int = 200,) -> tuple:
    """
    Bring the replicates of every TMT channel into agreement across plexes (starve included).

    An error in the amount of material in one channel multiplies every peptide of that channel by
    one factor: one log2 constant per channel and plex. The channel medians (common sites) are
    split by median polish into

        median[r, k] = plex level[r] + channel level[k] + residual[r, k]

    and the residual — the part of a channel that disagrees with the same sample in the other
    plexes — is removed from every site of that column, together with what is left of the plex
    level. No channel is taken as error-free: the starve channel is corrected like any other.

        mode="random"  removes plex level + residual. Every channel then has the same median in
                       every plex; the shift against the reference that the plexes agree on stays.
        mode="total"   also removes the shift the plexes agree on: the median, over the common
                       sites, of the site's mean log2 difference to the reference channel once the
                       random part is gone. The median log2:FC of every channel is then 0 (median
                       normalisation against the reference: assumes most sites do not change).

    Because the target is the median of the replicates and the reference can itself be corrected,
    the mean log2:FC of a site seen in every plex is not exactly preserved under "random": it
    moves by a constant per channel (reported as fc_change in the offsets table).

    Args:
        df: DataFrame with raw (linear) replicate columns (normally after correct_plex_effect).
        cell_line: cell line prefix, e.g. 'WT'.
        data_type: raw intensity data type; must start with 'raw:'.
        conditions: condition tokens with underscores.
        shared_timepoints: timepoints that are one physical sample shared by all conditions.
        mode: 'random' or 'total' (see above).
        reference: physical channel the shared shift is measured against in mode='total'.
        min_common_sites: smallest number of common sites accepted for the medians.

    Returns:
        Tuple (corrected_df, offsets):
            corrected_df  copy of df with the selected raw columns divided by 2**applied.
            offsets       one row per column: column, condition, timepoint, plex, channel, n_sites,
                          median (site-centred), plex_level, channel_level, residual,
                          shift_vs_reference (median log2:FC of the channel vs the reference after
                          the random correction), applied, fc_change (change of the channel's mean
                          log2 difference to the reference caused by the correction).
    """
    if not data_type.startswith("raw:"):
        raise ValueError(f"correct_channel_consensus: expects a raw (linear) data_type, got '{data_type}'.")
    if mode not in ("random", "total"):
        raise ValueError(f"correct_channel_consensus: mode must be 'random' or 'total', got '{mode}'.")
    layout = physical_channel_layout(df,
                                     cell_line=cell_line,
                                     data_type=data_type,
                                     conditions=conditions,
                                     shared_timepoints=shared_timepoints,)
    matrix, n_common = channel_median_matrix(df,
                                             layout,
                                             min_common_sites=min_common_sites,)
    if reference not in matrix.columns:
        raise ValueError(f"correct_channel_consensus: reference '{reference}' is not a physical channel "
                         f"({list(matrix.columns)}).")
    plex_level, channel_level, residual = median_polish(matrix,)
    applied = residual.add(plex_level, axis=0)

    # Shift shared by the plexes: median fold change vs the reference after the random correction.
    cube, plexes, channels = log2_cube(df,
                                       layout,)
    common = ~np.isnan(cube).any(axis=(1, 2))
    site_mean = (cube[common] - applied.loc[plexes, channels].to_numpy()[None, :, :]).mean(axis=1)
    shift_vs_reference = pd.Series(np.median(site_mean - site_mean[:, [channels.index(reference)]], axis=0),
                                   index=channels,)
    if mode == "total":
        applied = applied.add(shift_vs_reference, axis=1)
    fc_change = -(applied.mean(axis=0) - applied[reference].mean())

    offsets = layout.drop(columns="primary").copy()
    offsets["n_sites"] = n_common
    lookup = list(zip(offsets["plex"], offsets["channel"]))
    offsets["median"] = [matrix.at[r, k] for r, k in lookup]
    offsets["plex_level"] = offsets["plex"].map(plex_level)
    offsets["channel_level"] = offsets["channel"].map(channel_level)
    offsets["residual"] = [residual.at[r, k] for r, k in lookup]
    offsets["shift_vs_reference"] = offsets["channel"].map(shift_vs_reference)
    offsets["applied"] = [applied.at[r, k] for r, k in lookup]
    offsets["fc_change"] = offsets["channel"].map(fc_change)

    result = df.copy()
    for row in offsets.itertuples():
        result[row.column] = result[row.column].astype(float) / (2.0 ** row.applied)
    return result, offsets


def channel_agreement_report(offsets: pd.DataFrame,
                             tolerance: float = 0.1,) -> pd.DataFrame:
    """
    Say, for every physical channel, how its replicates agree across plexes.

    Works on the residuals of correct_channel_consensus (each channel's deviation from the median
    of its replicates, plex level removed). Replicates "agree" when they lie within `tolerance`
    log2 of each other:

        all agree           every replicate within tolerance
        n-1 agree, 1 off    all but one within tolerance; the odd plex and its distance are given
        2 vs 2              (four plexes) two pairs, each within tolerance, apart from each other
        spread              none of the above

    Args:
        offsets: offsets table returned by correct_channel_consensus.
        tolerance: largest log2 range for replicates to count as agreeing.

    Returns:
        DataFrame, one row per physical channel: channel, pattern, off_plex, off_by (log2, signed,
        relative to the median of the agreeing replicates; for '2 vs 2' the gap between the pairs),
        range, and one residual column per plex.
    """
    wide = (offsets.drop_duplicates(["channel", "plex"])
                   .pivot(index="channel", columns="plex", values="residual")
                   .reindex(offsets["channel"].drop_duplicates().tolist()))
    rows = []
    for channel, values in wide.iterrows():
        values = values.dropna()
        ordered = values.sort_values()
        n = len(ordered)
        spread = float(ordered.iloc[-1] - ordered.iloc[0])
        pattern, off_plex, off_by = "spread", None, np.nan
        if spread <= tolerance:
            pattern = "all agree"
        elif n >= 3 and ordered.iloc[-2] - ordered.iloc[0] <= tolerance:
            pattern, off_plex = f"{n - 1} agree, 1 off", ordered.index[-1]
            off_by = float(ordered.iloc[-1] - ordered.iloc[:-1].median())
        elif n >= 3 and ordered.iloc[-1] - ordered.iloc[1] <= tolerance:
            pattern, off_plex = f"{n - 1} agree, 1 off", ordered.index[0]
            off_by = float(ordered.iloc[0] - ordered.iloc[1:].median())
        elif n == 4 and ordered.iloc[1] - ordered.iloc[0] <= tolerance \
                and ordered.iloc[3] - ordered.iloc[2] <= tolerance:
            pattern = "2 vs 2"
            off_plex = "+".join(ordered.index[2:])
            off_by = float(ordered.iloc[2:].mean() - ordered.iloc[:2].mean())
        rows.append({"channel": channel,
                     "pattern": pattern,
                     "off_plex": off_plex,
                     "off_by": off_by,
                     "range": spread,
                     **values.reindex(wide.columns).to_dict(),})
    return pd.DataFrame(rows)


def sample_pca(df: pd.DataFrame,
               cell_line: str = "WT",
               data_type: str = "log2:abs",
               conditions: list = ['_EGF_', '_INS_', '_EGFnINS_'],
               shared_timepoints: tuple = ("full", "starve",),
               n_components: int = 5,
               sites: str = "complete",) -> dict:
    """
    PCA of the physical samples (one point per channel and plex).

    Each control sample enters once (not once per condition). Sites are centred on their mean over
    the samples in which they were quantified; no scaling.

    Args:
        df: DataFrame with replicate columns of data_type.
        cell_line: cell line prefix, e.g. 'WT'.
        data_type: 'log2:abs' (default) or a raw type, which is log2-transformed here.
        conditions: condition tokens with underscores.
        shared_timepoints: timepoints that are one physical sample shared by all conditions.
        n_components: number of principal components to keep.
        sites: "complete" (default) — only sites quantified in every sample, no imputation;
            "all" — every site quantified in at least 2 samples; a missing value is set to the
            site's own mean (0 after centring), so it adds nothing to the site's variance. Samples
            from plexes with fewer detections carry more such zeros and are pulled towards the
            origin, so plex structure in this mode can be a detection effect.

    Returns:
        Dict with: scores (DataFrame, one row per sample: PC1.., condition, timepoint, plex, channel),
        explained (array of explained-variance ratios), centred (samples x sites array used for the
        PCA), n_sites, missing_fraction (share of the matrix that was imputed; 0 for "complete").
    """
    if sites not in ("complete", "all",):
        raise ValueError(f"sites must be 'complete' or 'all', got {sites!r}")
    layout = physical_channel_layout(df,
                                     cell_line=cell_line,
                                     data_type=data_type,
                                     conditions=conditions,
                                     shared_timepoints=shared_timepoints,)
    samples = layout[layout["primary"]].reset_index(drop=True)
    values = df[samples["column"].tolist()].to_numpy(dtype=float)
    if not data_type.startswith("log2:"):
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.where(values > 0, np.log2(values), np.nan)
    if sites == "complete":
        keep = ~np.isnan(values).any(axis=1)
    else:
        keep = (~np.isnan(values)).sum(axis=1) >= 2
    kept = values[keep]
    missing_fraction = float(np.isnan(kept).mean()) if kept.size else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        site_mean = np.nanmean(kept, axis=1, keepdims=True)
    centred = np.nan_to_num(kept - site_mean, nan=0.0).T     # missing -> site mean -> 0

    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(centred)
    scores = pd.DataFrame(coords,
                          columns=[f"PC{i + 1}" for i in range(n_components)],)
    scores = pd.concat([scores, samples[["condition", "timepoint", "plex", "channel"]]], axis=1)
    scores.index = samples["column"].tolist()
    return {"scores": scores,
            "explained": pca.explained_variance_ratio_,
            "centred": centred,
            "n_sites": int(keep.sum()),
            "missing_fraction": missing_fraction,}


def _between_group_share(centred: np.ndarray,
                         labels: np.ndarray,) -> float:
    """
    Share of the total variance (sum of squares over all sites) that lies between groups of samples.

    Args:
        centred: samples x sites array, each site centred on its mean over the samples.
        labels: group label of every sample.

    Returns:
        Between-group sum of squares divided by the total sum of squares.
    """
    total = float((centred ** 2).sum())
    between = 0.0
    for label in np.unique(labels):
        members = centred[labels == label]
        between += len(members) * float((members.mean(axis=0) ** 2).sum())
    return between / total


def replicate_grouping_metrics(pca_result: dict,
                               n_pcs: int = 5,) -> dict:
    """
    Numbers for "do the replicates of a sample sit together?" from one sample_pca result.

    Args:
        pca_result: dict returned by sample_pca.
        n_pcs: number of leading principal components used for the distances.

    Returns:
        Dict with:
            n_sites              sites in the PCA
            var_plex             share of all variance explained by plex (0 = no plex effect)
            var_sample           share explained by the sample (condition x timepoint)
            within_between       mean distance between replicates of one sample divided by the mean
                                 distance between different samples, on the first n_pcs PCs
                                 (smaller = replicates group better)
            silhouette           silhouette of the samples grouped by condition x timepoint on those
                                 PCs (-1..1, larger = better)
            PC1, PC2             explained-variance ratios
    """
    scores = pca_result["scores"]
    coords = scores[[f"PC{i + 1}" for i in range(n_pcs)]].to_numpy()
    channel = scores["channel"].to_numpy()
    distance = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    same = channel[:, None] == channel[None, :]
    off_diagonal = ~np.eye(len(channel), dtype=bool)
    return {"n_sites": pca_result["n_sites"],
            "var_plex": _between_group_share(pca_result["centred"],
                                             scores["plex"].to_numpy(),),
            "var_sample": _between_group_share(pca_result["centred"],
                                               channel,),
            "within_between": float(distance[same & off_diagonal].mean() / distance[~same].mean()),
            "silhouette": float(silhouette_score(coords,
                                                 channel,)),
            "PC1": float(pca_result["explained"][0]),
            "PC2": float(pca_result["explained"][1]),}


def plot_pca_panels(pca_results: dict,
                    pcs: tuple = (1, 2,),
                    ncols: int = 2,
                    label_plex: bool = True,
                    panel_size: tuple = (6.0, 5.0,),):
    """
    One PCA panel per table: colour = timepoint, marker = condition, replicates joined to their centroid.

    The spokes from every replicate to the centroid of its sample show directly how tightly the
    replicates group; the plex label next to each point shows whether a plex is pulling away.

    Args:
        pca_results: {table name: dict returned by sample_pca}.
        pcs: the two principal components to draw (1-based).
        ncols: number of panels per row.
        label_plex: write the plex label next to every point.
        panel_size: (width, height) of one panel in inches.

    Returns:
        The matplotlib Figure.
    """
    first = next(iter(pca_results.values()))["scores"]
    timepoints = _sort_timepoints(first["timepoint"].unique().tolist())
    stimulated = [tp for tp in timepoints if tp not in ("full", "starve")]
    colours = {"full": "0.6", "starve": "black",
               **{tp: plt.cm.viridis(i / max(len(stimulated) - 1, 1)) for i, tp in enumerate(stimulated)}}
    conditions = first.loc[first["channel"] != first["timepoint"], "condition"].drop_duplicates().tolist()
    markers = dict(zip(conditions, ["o", "s", "^", "D", "v", "P"]))

    nrows = int(np.ceil(len(pca_results) / ncols))
    fig, axes = plt.subplots(nrows,
                             ncols,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             squeeze=False,)
    x_name, y_name = f"PC{pcs[0]}", f"PC{pcs[1]}"
    for ax, (name, result) in zip(axes.ravel(), pca_results.items()):
        scores = result["scores"]
        for channel, group in scores.groupby("channel"):
            is_control = group["channel"].iloc[0] == group["timepoint"].iloc[0]
            colour = colours[group["timepoint"].iloc[0]]
            marker = "X" if is_control else markers[group["condition"].iloc[0]]
            centre_x, centre_y = group[x_name].mean(), group[y_name].mean()
            for _, point in group.iterrows():
                ax.plot([centre_x, point[x_name]], [centre_y, point[y_name]], color=colour, lw=0.7, alpha=0.6)
                if label_plex:
                    ax.annotate(point["plex"], (point[x_name], point[y_name]), fontsize=6, alpha=0.7,
                                xytext=(3, 3), textcoords="offset points")
            ax.scatter(group[x_name], group[y_name], color=colour, marker=marker, s=38,
                       edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xlabel(f"{x_name} ({result['explained'][pcs[0] - 1]:.1%})")
        ax.set_ylabel(f"{y_name} ({result['explained'][pcs[1] - 1]:.1%})")
        imputed = result.get("missing_fraction", 0.0)
        ax.set_title(f"{name}  ({result['n_sites']} sites"
                     + (f", {imputed:.0%} imputed)" if imputed > 0 else ")"), fontsize=10)
    for ax in axes.ravel()[len(pca_results):]:
        ax.axis("off")

    handles = [plt.Line2D([], [], marker="o", ls="", color=colours[tp], label=tp) for tp in timepoints]
    handles += [plt.Line2D([], [], marker=markers[c], ls="", color="0.4", label=c) for c in conditions]
    handles += [plt.Line2D([], [], marker="X", ls="", color="0.4", label="control")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    return fig

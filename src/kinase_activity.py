"""
Kinase activity inference (KSEA) from phosphosite fold-changes.

Sections 1-4: classic KSEA on yes/no substrate sets from the top-N predictions.
Section 5 (added 2026-10-02): weighted KSEA — every site weighs into every kinase by its
kinase_library percentile (percentile_to_weights, weighted_ksea_from_values,
weighted_kinase_activity_profile, activity_matrix). plot_activity_profiles() plots both.
Section 6: the same per cell line. Section 7: SIGNOR curated links on top of the weights.
Section 8 (added 2026-10-28): comparison of stimulation conditions (hme1_2 EGF / INS /
EGFnINS) — per-condition profiles, differential (contrast) KSEA, a plex-level replicate test,
co-stimulation classes, kinase-level additivity, profile similarity and their plots.

Motivation
──────────
You cannot measure a kinase's activity directly in this data — you measure the
phosphorylation of thousands of sites. KSEA (Kinase-Substrate Enrichment Analysis, Casado
et al. 2013, Sci. Signal.) infers a kinase's activity from the COLLECTIVE behaviour of its
substrates: if a kinase is active, its substrate sites should, on average, go up. Averaging
over many substrates cancels site-specific noise and turns a noisy per-site signal into a
robust per-kinase readout — and, computed at each timepoint, an activity TRAJECTORY.

The KSEA score
──────────────
For a kinase K with substrate set S in one condition/timepoint (one column of log2 fold-
changes vs the starve reference):

    z_K = (mean_S − mean_P) * sqrt(m) / delta

  * mean_S  = mean log2FC of the m substrates of K,
  * mean_P  = mean log2FC of the whole quantified population P (the background),
  * m       = number of substrates of K quantified in this column,
  * delta   = standard deviation of log2FC across the population P.

Read it as a z-score: (mean_S − mean_P) is how far the substrate set sits above/below the
global average; dividing by delta/sqrt(m) — the standard error of a mean of m draws from a
population with spread delta — expresses that shift in standard-error units. So z_K is large
and positive when K's substrates are coordinately UP well beyond what the sample size and
background scatter would produce by chance → inferred activation; large negative → inferred
inhibition. A two-sided normal p-value follows from z, and we Benjamini-Hochberg correct
across kinases within each column.

What the substrate set is here (important caveat to state up front)
──────────────────────────────────────────────────────────────────
Classic KSEA uses curated kinase-substrate relationships (PhosphoSitePlus/NetworKIN). Here
the substrate set for K is defined by the kinase_library MOTIF prediction (K among a site's
top-N predicted kinases, optionally above a percentile threshold). This is a deliberate,
statable choice: the readout is the activity of the *motif-defined* substrate set of K, not
of experimentally validated substrates. Consequences to acknowledge when defending it:
  * Motif match ≠ physical substrate (no localisation/context/scaffold information).
  * Substrate sets of related kinases overlap (shared motifs) → correlated, non-independent
    scores; treat kinases within a family as one signal, not independent evidence.
  * z reflects net phosphorylation change, which also depends on phosphatases and on protein
    abundance — KSEA attributes it to the kinase but cannot prove causation.
Use a stringent substrate set (e.g. min_percentile≈90, min_substrates≈5) to trade a little
sensitivity for much better specificity, and validate against known biology (ERK/RSK up
early after EGF).

References: Casado et al. 2013 (Sci. Signal. 6:rs6); Wiredja, Koyutürk & Chance 2017
(KSEAapp, Bioinformatics) for the z-score implementation; Johnson et al. 2023 (Nature) for
the motif matrices behind the substrate predictions.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.cluster_enrichment import kinase_membership


# ---------------------------------------------------------------------------
# 1. Substrate sets
# ---------------------------------------------------------------------------
def kinase_substrate_sets(df,
                          kinases=None,
                          kinase_prefix="predicted_kinase",
                          top_n=5,
                          ranks=None,
                          min_percentile=None,
                          groups=None,
                          keep_members=False,):
    """
    Map each kinase (or merged kinase group) to the row-index of its predicted substrate sites.

    Thin wrapper over cluster_enrichment.kinase_membership() (same substrate definition, so
    enrichment and activity analyses stay consistent). When `groups` is given, paralogs are
    merged: the group's substrate set is the **union** of its members' predicted substrates
    (shared sites counted once), which is the statistically correct way to pool paralogs for
    KSEA — the z-score's sqrt(m) term then reflects the true, deduplicated set size.

    Args:
        df: dataframe with predicted-kinase columns.
        kinases: kinase name/list to include; if None, all kinases seen in the columns.
        kinase_prefix: predicted-kinase column prefix (default "predicted_kinase").
        top_n: highest rank to scan when `ranks` is None (default 5).
        ranks: explicit ranks to scan (overrides top_n).
        min_percentile: require the matching *_prob >= this to count a substrate.
        groups: optional manual paralog merge, e.g. {"ERK1/2": ["ERK1", "ERK2"]}.
        keep_members: if True, keep individual members alongside the merged group.

    Returns:
        dict {kinase-or-group: pandas Index of substrate site rows}.
    """
    membership = kinase_membership(df,
                                   kinases=kinases,
                                   kinase_prefix=kinase_prefix,
                                   top_n=top_n,
                                   ranks=ranks,
                                   min_percentile=min_percentile,
                                   groups=groups,
                                   keep_members=keep_members,)
    return {kinase: membership.index[membership[kinase]] for kinase in membership.columns}


# ---------------------------------------------------------------------------
# 2. KSEA on a single fold-change vector
# ---------------------------------------------------------------------------
def ksea_from_values(fold_changes,
                     substrate_sets,
                     min_substrates=5,):
    """
    Compute KSEA z-scores for one column of log2 fold-changes.

    Args:
        fold_changes: Series of log2FC per site (the population P = its non-null entries).
        substrate_sets: dict {kinase: Index of substrate sites} from kinase_substrate_sets().
        min_substrates: minimum quantified substrates required to score a kinase; kinases
            below this are skipped (a mean of too few sites is not trustworthy). Default 5.

    Returns:
        DataFrame indexed by kinase with columns: n_substrates, mean_fc (mean_S),
        population_mean (mean_P), z_score, p_value. Kinases with fewer than min_substrates
        quantified substrates are omitted.
    """
    population = fold_changes.dropna()
    mean_p = float(population.mean())
    delta = float(population.std(ddof=1))
    pop_index = population.index

    records = []
    for kinase, sites in substrate_sets.items():
        substrate_values = population.reindex(pop_index.intersection(sites)).dropna()
        m = int(substrate_values.shape[0])
        if m < min_substrates:
            continue
        mean_s = float(substrate_values.mean())
        z = (mean_s - mean_p) * np.sqrt(m) / delta if delta > 0 else np.nan
        p = float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan
        records.append({"kinase": kinase,
                        "n_substrates": m,
                        "mean_fc": mean_s,
                        "population_mean": mean_p,
                        "z_score": z,
                        "p_value": p,})

    return pd.DataFrame(records).set_index("kinase") if records else pd.DataFrame(
        columns=["n_substrates", "mean_fc", "population_mean", "z_score", "p_value"])


# ---------------------------------------------------------------------------
# 3. Activity trajectories across conditions x timepoints
# ---------------------------------------------------------------------------
def kinase_activity_profile(df,
                            conditions,
                            timepoints,
                            cell_line="WT",
                            data_type="log2:FC",
                            kinases=None,
                            kinase_prefix="predicted_kinase",
                            top_n=5,
                            ranks=None,
                            min_percentile=90,
                            min_substrates=5,
                            fdr_method="fdr_bh",
                            groups=None,
                            keep_members=False,):
    """
    Compute a KSEA activity trajectory for each kinase (or merged group) across conditions
    and timepoints.

    Substrate sets are built once from the predictions, then KSEA is run on each
    {cell_line}_{data_type}_{condition}_{timepoint} fold-change column. FDR correction is
    applied across kinases WITHIN each (condition, timepoint) column.

    Args:
        df: dataframe with predicted-kinase columns and log2FC columns.
        conditions: bare condition tokens present in the column names, e.g.
            ["EGF", "INS", "EGFnINS"].
        timepoints: ordered timepoint tokens to profile, e.g. ["2", "5", "10", "15", "90"]
            (omit "full"/"starve": starve is the reference so its FC is 0 by construction).
        cell_line: cell-line token in the column names (default "WT").
        data_type: fold-change data type token (default "log2:FC").
        kinases: kinases to profile; if None, all predicted kinases.
        kinase_prefix: predicted-kinase column prefix (default "predicted_kinase").
        top_n / ranks / min_percentile: substrate-set definition (default: top 5 with
            percentile >= 90 — a stringent, specificity-favouring set for activity inference).
        min_substrates: minimum quantified substrates to score a kinase (default 5).
        fdr_method: multipletests method applied per column (default BH).
        groups: optional manual paralog merge, e.g. {"ERK1/2": ["ERK1", "ERK2"]}. Merged
            groups are scored on the UNION of their members' substrates (see
            kinase_substrate_sets) — the correct way to pool indistinguishable paralogs.
        keep_members: if True, also profile the individual members alongside the group.

    Returns:
        Tidy long DataFrame with columns: kinase, condition, timepoint, n_substrates,
        mean_fc, z_score, p_value, q_value. `timepoint` is an ordered categorical so it plots
        in the supplied order. Merged groups appear under their group name (e.g. "ERK1/2").
    """
    substrate_sets = kinase_substrate_sets(df,
                                           kinases=kinases,
                                           kinase_prefix=kinase_prefix,
                                           top_n=top_n,
                                           ranks=ranks,
                                           min_percentile=min_percentile,
                                           groups=groups,
                                           keep_members=keep_members,)
    frames = []
    for condition in conditions:
        for timepoint in timepoints:
            column = f"{cell_line}_{data_type}_{condition}_{timepoint}"
            if column not in df.columns:
                continue
            scores = ksea_from_values(df[column],
                                      substrate_sets,
                                      min_substrates=min_substrates,)
            if scores.empty:
                continue
            scores = scores.reset_index()
            scores["condition"] = condition
            scores["timepoint"] = timepoint
            scores["q_value"] = multipletests(scores["p_value"], method=fdr_method)[1]
            frames.append(scores)

    if not frames:
        return pd.DataFrame(columns=["kinase", "condition", "timepoint", "n_substrates",
                                     "mean_fc", "z_score", "p_value", "q_value"])
    profile = pd.concat(frames, ignore_index=True,)
    profile["timepoint"] = pd.Categorical(profile["timepoint"],
                                          categories=list(timepoints),
                                          ordered=True,)
    return profile[["kinase", "condition", "timepoint", "n_substrates",
                    "mean_fc", "z_score", "p_value", "q_value"]]


# ---------------------------------------------------------------------------
# 4. Plot
# ---------------------------------------------------------------------------
def plot_activity_profiles(profile_df,
                           kinases=None,
                           conditions=None,
                           value="z_score",
                           sig_col="q_value",
                           sig_threshold=0.05,
                           figsize=None,):
    """
    Plot KSEA activity trajectories: `value` vs timepoint, one panel per condition, one line
    per kinase. Points that pass the significance threshold are drawn filled, others hollow.

    Args:
        profile_df: output of kinase_activity_profile().
        kinases: subset of kinases to plot (default: all in profile_df).
        conditions: subset/order of conditions (default: order of appearance).
        value: y-axis quantity (default "z_score").
        sig_col: significance column for the filled/hollow marker (default "q_value").
        sig_threshold: threshold below which a point is filled (default 0.05).
        figsize: figure size; auto-sized if None.

    Returns:
        (fig, axes).
    """
    data = profile_df if kinases is None else profile_df[profile_df["kinase"].isin(kinases)]
    if conditions is None:
        conditions = list(dict.fromkeys(data["condition"]))
    timepoints = list(data["timepoint"].cat.categories) if hasattr(data["timepoint"], "cat") \
        else list(dict.fromkeys(data["timepoint"]))

    if figsize is None:
        figsize = (4.6 * len(conditions), 4.2)
    fig, axes = plt.subplots(1, len(conditions), figsize=figsize, sharey=True, squeeze=False,)
    axes = axes[0]

    plotted = sorted(data["kinase"].unique())
    cmap = plt.get_cmap("tab10" if len(plotted) <= 10 else "tab20")
    colours = {k: cmap(i % cmap.N) for i, k in enumerate(plotted)}
    x = range(len(timepoints))

    for ax, condition in zip(axes, conditions):
        sub = data[data["condition"] == condition]
        for kinase in plotted:
            series = (sub[sub["kinase"] == kinase]
                      .set_index("timepoint")
                      .reindex(timepoints))
            y = series[value].to_numpy(dtype=float)
            ax.plot(x, y, "-", color=colours[kinase], lw=1.8, label=kinase,)
            sig = series[sig_col].to_numpy(dtype=float) < sig_threshold
            ax.scatter(np.array(x)[sig], y[sig], color=colours[kinase], s=40, zorder=3,)
            ax.scatter(np.array(x)[~sig], y[~sig], facecolors="white",
                       edgecolors=colours[kinase], s=30, zorder=3,)
        ax.axhline(0, color="grey", ls="--", lw=1,)
        ax.set_xticks(list(x))
        ax.set_xticklabels(timepoints,)
        ax.set_xlabel("timepoint")
        ax.set_title(condition)
        ax.grid(alpha=0.3,)
    axes[0].set_ylabel(f"{value} (filled = {sig_col} < {sig_threshold})")
    axes[-1].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left",)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# 5. Weighted KSEA (substrate weights from a site x kinase percentile matrix)
# ---------------------------------------------------------------------------
# Instead of a yes/no substrate set, every site contributes to every kinase with a weight
# w_iK >= 0 taken from the kinase_library percentile matrix
# (src/phosphosite_deconvolution.kinase_percentile_matrix). For one fold-change column x:
#
#     mean_K = sum_i w_iK x_i / sum_i w_iK                         (weighted substrate mean)
#     SE_K   = delta * sqrt(sum_i w_iK^2) / sum_i w_iK             (SE of that mean for iid sites)
#     z_K    = (mean_K - mean_P) / SE_K
#
# With 0/1 weights this is exactly classic KSEA (sqrt(sum w^2)/sum w = 1/sqrt(m)), checked in
# kinase_matrix_deconvoluted_sites.ipynb. n_effective = (sum w)^2 / sum w^2 is the number of
# equally weighted substrates that would give the same SE; it replaces m in min-size filters.

def percentile_to_weights(percentile_matrix,
                          mode="ramp",
                          threshold=90.0,
                          power=4.0,):
    """
    Turn a site x kinase percentile matrix (0-100) into non-negative substrate weights.

    Percentiles are uniform over the reference phosphoproteome by construction, so using
    them raw (p/100) gives every kinase a weight of ~0.5 on a typical site and dilutes the
    substrate mean towards the population mean. The modes below concentrate the weight on
    the sites that actually match the motif.

    Args:
        percentile_matrix: DataFrame, sites x kinases, values 0-100 (0 = other kinome).
        mode: "ramp"   — w = (p - threshold) / (100 - threshold), 0 below the threshold
                         (default; 90 -> weight 0 at p=90, 1 at p=100);
              "linear" — w = p / 100 above the threshold, 0 below;
              "power"  — w = (p / 100) ** power above the threshold, 0 below.
        threshold: percentile below which a site gets weight 0 (default 90; 0 disables).
        power: exponent for mode="power" (default 4).

    Returns:
        DataFrame of weights with the same shape, index and columns as the input.
    """
    p = percentile_matrix.astype(float)
    below = p < threshold
    if mode == "ramp":
        if threshold >= 100:
            raise ValueError("threshold must be < 100 for mode='ramp'.")
        weights = (p - threshold) / (100.0 - threshold)
    elif mode == "linear":
        weights = p / 100.0
    elif mode == "power":
        weights = (p / 100.0) ** power
    else:
        raise ValueError(f"Unknown mode {mode!r} (expected 'ramp', 'linear' or 'power').")
    return weights.mask(below, 0.0).clip(lower=0.0)


def weighted_ksea_from_values(fold_changes,
                              weights,
                              min_effective_substrates=5.0,):
    """
    Weighted KSEA z-scores for one column of log2 fold changes.

    The population P is every site of `weights` with a non-missing fold change; its mean and
    SD are unweighted, as in classic KSEA. A site that appears twice (e.g. two `_dec` rows of
    one residue) simply contributes twice to the weighted mean.

    Args:
        fold_changes: Series of log2FC indexed by site (same keys as `weights.index`).
        weights: DataFrame, sites x kinases, from percentile_to_weights().
        min_effective_substrates: kinases whose observed n_effective is below this get NaN
            z / p (default 5).

    Returns:
        DataFrame indexed by kinase with columns: n_sites (observed sites with w > 0),
        sum_weights, n_effective, mean_fc (weighted substrate mean), population_mean,
        population_sd, z_score, p_value.
    """
    x = fold_changes.reindex(weights.index).astype(float)
    observed = x.notna().to_numpy()
    xv = x.to_numpy()[observed]
    w = weights.to_numpy(dtype=float)[observed]

    mean_p = float(xv.mean())
    delta = float(xv.std(ddof=1))
    sum_w = w.sum(axis=0)
    sum_w2 = (w ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_k = (w.T @ xv) / sum_w
        n_eff = sum_w ** 2 / sum_w2
        se = delta * np.sqrt(sum_w2) / sum_w
        z = (mean_k - mean_p) / se
    z = np.where(n_eff >= min_effective_substrates, z, np.nan)
    p = np.where(np.isfinite(z), 2 * norm.sf(np.abs(z)), np.nan)

    return pd.DataFrame({"n_sites": (w > 0).sum(axis=0),
                         "sum_weights": sum_w,
                         "n_effective": n_eff,
                         "mean_fc": mean_k,
                         "population_mean": mean_p,
                         "population_sd": delta,
                         "z_score": z,
                         "p_value": p,},
                        index=pd.Index(weights.columns, name="kinase"),)


def weighted_kinase_activity_profile(df,
                                     weights,
                                     condition="EGF",
                                     cell_line="WT",
                                     data_type="log2:FC",
                                     timepoints=None,
                                     starve_from_full=True,
                                     site_col="site",
                                     min_effective_substrates=5.0,
                                     fdr_method="fdr_bh",):
    """
    Weighted KSEA at every timepoint of one condition.

    Stimulation timepoints use their stored `log2:FC` (t vs starve). The starve point has
    no fold change of its own (it is the reference), so with `starve_from_full=True` it is
    scored on **-log2:FC_full = log2(starve) - log2(full)**: the change from full media into
    starvation. A negative z at "starve" therefore reads "this kinase was switched off by
    removing the growth factors". Note the reference differs: starve is relative to full,
    every later point relative to starve. FDR is applied across kinases within each timepoint.

    Args:
        df: data table with a `site_col` key and {cell_line}_{data_type}_{_condition_}_{tp}
            columns.
        weights: DataFrame, sites x kinases, from percentile_to_weights(); its index holds
            the site keys.
        condition: condition token without underscores (default "EGF").
        cell_line: cell line token (default "WT").
        data_type: fold-change data type (default "log2:FC").
        timepoints: stimulation timepoints in plotting order; None = every timepoint in the
            columns except "full" and "starve", in column order.
        starve_from_full: add the "starve" point from -log2:FC_full (default True).
        site_col: column holding the site key (default "site").
        min_effective_substrates: passed to weighted_ksea_from_values() (default 5).
        fdr_method: multipletests method applied per timepoint (default BH).

    Returns:
        (per_timepoint, profile):
            per_timepoint — dict {timepoint: DataFrame kinase x statistics (as returned by
                weighted_ksea_from_values() plus q_value)}, in plotting order;
            profile — tidy long DataFrame (kinase, condition, timepoint, n_effective, mean_fc,
                z_score, p_value, q_value, ...) with `timepoint` an ordered categorical,
                directly usable by plot_activity_profiles().
    """
    from src.column_spec import ColumnSpec

    columns = ColumnSpec.select(df,
                                cell_lines=[cell_line],
                                data_type=data_type,
                                conditions=[f"_{condition}_"],)
    by_tp = {c.split("_")[3]: c for c in columns}
    if timepoints is None:
        timepoints = [tp for tp in by_tp if tp not in ("full", "starve")]
    data = df.set_index(site_col)
    if not data.index.is_unique:
        raise ValueError(f"'{site_col}' must be unique to align the data with the weights.")

    series = {}
    if starve_from_full:
        if "full" not in by_tp:
            raise ValueError("starve_from_full=True needs the log2:FC 'full' column.")
        series["starve"] = -data[by_tp["full"]]
    for tp in timepoints:
        series[str(tp)] = data[by_tp[str(tp)]]

    per_timepoint, frames = {}, []
    for tp, fc in series.items():
        scores = weighted_ksea_from_values(fc,
                                           weights,
                                           min_effective_substrates=min_effective_substrates,)
        scores["q_value"] = np.nan
        tested = scores["p_value"].notna()
        if tested.any():
            scores.loc[tested, "q_value"] = multipletests(scores.loc[tested, "p_value"],
                                                          method=fdr_method,)[1]
        per_timepoint[tp] = scores
        long = scores.reset_index()
        long["condition"] = condition
        long["timepoint"] = tp
        frames.append(long)

    profile = pd.concat(frames, ignore_index=True,)
    profile["timepoint"] = pd.Categorical(profile["timepoint"],
                                          categories=list(series),
                                          ordered=True,)
    lead = ["kinase", "condition", "timepoint"]
    return per_timepoint, profile[lead + [c for c in profile.columns if c not in lead]]


def activity_matrix(profile,
                    value="z_score",
                    condition=None,):
    """
    Pivot a tidy activity profile into a kinase x timepoint matrix.

    Args:
        profile: long table from weighted_kinase_activity_profile() or
            kinase_activity_profile().
        value: column to put in the cells (default "z_score"; e.g. "mean_fc", "q_value").
        condition: keep one condition only; None requires the profile to hold a single one.

    Returns:
        DataFrame, kinases x timepoints (timepoints in their categorical order).
    """
    data = profile if condition is None else profile[profile["condition"] == condition]
    if data["condition"].nunique() > 1:
        raise ValueError("Several conditions in the profile; pass `condition=`.")
    return data.pivot_table(index="kinase",
                            columns="timepoint",
                            values=value,
                            observed=False,
                            dropna=False,)


# ---------------------------------------------------------------------------
# 6. One kinase across cell lines (weighted KSEA run per cell line)
# ---------------------------------------------------------------------------
# Used by kinase_activity_across_cell_lines.ipynb (2026-10-15). The weights depend on sequence
# only, so one weight matrix serves every cell line; the site set should be the same in every
# line (coverage filter on all lines first) so the lines are scored on identical substrates.

def weighted_kinase_activity_by_cell_line(df,
                                          weights,
                                          cell_lines,
                                          condition="EGF",
                                          data_type="log2:FC",
                                          timepoints=None,
                                          starve_from_full=True,
                                          site_col="site",
                                          min_effective_substrates=5.0,
                                          fdr_method="fdr_bh",):
    """
    Run weighted_kinase_activity_profile() once per cell line and stack the results.

    Args:
        df: data table with a `site_col` key and {cell_line}_{data_type}_{_condition_}_{tp}
            columns for every cell line in cell_lines.
        weights: DataFrame, sites x kinases, from percentile_to_weights().
        cell_lines: cell line tokens, in plotting order.
        condition: condition token without underscores (default "EGF").
        data_type: fold-change data type (default "log2:FC").
        timepoints: stimulation timepoints; None = every timepoint of each line except full /
            starve.
        starve_from_full: add the "starve" point from -log2:FC_full (default True).
        site_col: column holding the site key (default "site").
        min_effective_substrates: passed to weighted_ksea_from_values() (default 5).
        fdr_method: multipletests method, applied per cell line and timepoint (default BH).

    Returns:
        (per_cell_line, profile):
            per_cell_line - dict {cell_line: {timepoint: kinase x statistics DataFrame}};
            profile - tidy long DataFrame as weighted_kinase_activity_profile() returns, plus
                `cell_line` (ordered categorical, order of cell_lines) and
                `mean_fc_minus_population` (= mean_fc - population_mean, the z numerator in
                log2 units). `timepoint` is an ordered categorical over the union of timepoints.
    """
    per_cell_line, frames, order = {}, [], []
    for cell_line in cell_lines:
        per_tp, profile = weighted_kinase_activity_profile(df,
                                                           weights,
                                                           condition=condition,
                                                           cell_line=cell_line,
                                                           data_type=data_type,
                                                           timepoints=timepoints,
                                                           starve_from_full=starve_from_full,
                                                           site_col=site_col,
                                                           min_effective_substrates=min_effective_substrates,
                                                           fdr_method=fdr_method,)
        per_cell_line[cell_line] = per_tp
        order += [tp for tp in profile["timepoint"].cat.categories if tp not in order]
        profile = profile.assign(cell_line=cell_line)
        profile["timepoint"] = profile["timepoint"].astype(str)
        frames.append(profile)
    profile = pd.concat(frames, ignore_index=True,)
    profile["timepoint"] = pd.Categorical(profile["timepoint"], categories=order, ordered=True,)
    profile["cell_line"] = pd.Categorical(profile["cell_line"], categories=list(cell_lines), ordered=True,)
    profile["mean_fc_minus_population"] = profile["mean_fc"] - profile["population_mean"]
    lead = ["kinase", "cell_line", "condition", "timepoint"]
    return per_cell_line, profile[lead + [c for c in profile.columns if c not in lead]]


def replicate_kinase_scores(df,
                            weights,
                            cell_lines,
                            condition="EGF",
                            fold_change="FC",
                            reference_line="WT",
                            timepoints=None,
                            starve_from_full=True,
                            site_col="site",
                            min_effective_substrates=5.0,):
    """
    Weighted KSEA scored separately on every replicate, to measure how reproducible a kinase's
    imputed activity is (added 2026-11-26).

    For each cell line, timepoint and replicate r, the fold change is the replicate's own log2
    intensity against the REFERENCE MEAN of the same fold-change definition, so the three
    replicate scores scatter around the score of the mean profile:

        "FC"   : log2:abs(line, t, r) - log2:mean(line, starve); with starve_from_full the starve
                 point is log2:abs(line, starve, r) - log2:mean(line, full)  (= -log2:FC_full)
        "FFC"  : log2:abs(line, t, r) - log2:mean(line, full); starve is a timepoint of its own
        "wtFC" : log2:abs(line, t, r) - log2:mean(reference_line, starve); starve is a timepoint

    The weighted KSEA (weighted_ksea_from_values) is run on each replicate's fold changes with the
    same weights. The spread of the replicate scores carries the run-to-run measurement noise,
    which the analytic SE of the mean score does not.

    Args:
        df: table with a `site_col` key and per-replicate `log2:abs` plus `log2:mean` columns of
            every cell line (project naming scheme).
        weights: DataFrame, sites x kinases, from percentile_to_weights() / add_signor_weights().
        cell_lines: cell line tokens.
        condition: condition token without underscores (default "EGF").
        fold_change: "FC", "FFC" or "wtFC" (as the notebook's FOLD_CHANGE).
        reference_line: line whose starve is the reference for "wtFC" (default "WT").
        timepoints: stimulation timepoints; None = every timepoint of the line except full/starve.
        starve_from_full: for "FC", add the starve point as starve - full (default True).
        site_col: column holding the site key (default "site").
        min_effective_substrates: passed to weighted_ksea_from_values() (default 5).

    Returns:
        Long DataFrame: kinase, cell_line, timepoint, replicate, n_effective, mean_fc,
        population_mean, mean_fc_minus_population, z_score. Replicates without data (excluded
        runs) are absent.
    """
    from src.column_spec import ColumnSpec

    if fold_change not in ("FC", "FFC", "wtFC",):
        raise ValueError(f"fold_change must be 'FC', 'FFC' or 'wtFC', got {fold_change!r}")
    table = df.set_index(site_col)
    rows = []
    for cell_line in cell_lines:
        abs_cols = ColumnSpec.select(table,
                                     cell_lines=[cell_line],
                                     data_type="log2:abs",
                                     conditions=[f"_{condition}_"],)
        abs_cols = [c for c in abs_cols if c.split("_")[0] == cell_line]
        if not abs_cols:
            raise ValueError(f"no log2:abs replicate columns for {cell_line}")
        by_point = {}
        for column in abs_cols:
            by_point.setdefault(column.split("_")[3], []).append(column)

        def mean_of(line, timepoint):
            """Reference mean (log2:mean column) of one group."""
            return table[f"{line}_log2:mean_{condition}_{timepoint}"]

        stim = timepoints if timepoints is not None else [tp for tp in by_point if tp not in ("full", "starve")]
        if fold_change == "FC":
            plan = [(tp, mean_of(cell_line, "starve")) for tp in stim]
            if starve_from_full:
                plan = [("starve", mean_of(cell_line, "full"))] + plan
        elif fold_change == "FFC":
            plan = [(tp, mean_of(cell_line, "full")) for tp in ["starve"] + list(stim)]
        else:
            plan = [(tp, mean_of(reference_line, "starve")) for tp in ["starve"] + list(stim)]

        for timepoint, reference in plan:
            for column in sorted(by_point.get(timepoint, [])):
                fold_changes = table[column] - reference
                if fold_changes.notna().sum() < 3:
                    continue
                scores = weighted_ksea_from_values(fold_changes,
                                                   weights,
                                                   min_effective_substrates=min_effective_substrates,)
                scores = scores.assign(kinase=scores.index,
                                       cell_line=cell_line,
                                       timepoint=timepoint,
                                       replicate=column.split("_")[-1],)
                rows.append(scores[["kinase", "cell_line", "timepoint", "replicate", "n_effective",
                                    "mean_fc", "population_mean", "z_score"]])
    out = pd.concat(rows, ignore_index=True,)
    out["mean_fc_minus_population"] = out["mean_fc"] - out["population_mean"]
    return out.reset_index(drop=True)


def replicate_score_summary(replicate_scores,
                            value="mean_fc_minus_population",):
    """
    Spread of the replicate kinase scores per kinase x cell line x timepoint.

    Args:
        replicate_scores: output of replicate_kinase_scores().
        value: score column to summarise.

    Returns:
        DataFrame with kinase, cell_line, timepoint, n_rep, rep_mean, rep_sd, rep_sem and
        rep_ci95 (half-width of the t-based 95% confidence interval; NaN with < 2 replicates).
        With 3 replicates t(2) = 4.30, so the CI is wide by construction.
    """
    from scipy.stats import t as t_dist

    grouped = replicate_scores.groupby(["kinase", "cell_line", "timepoint"], observed=True,)[value]
    summary = grouped.agg(n_rep="count", rep_mean="mean", rep_sd="std",).reset_index()
    summary["rep_sem"] = summary["rep_sd"] / np.sqrt(summary["n_rep"])
    summary["rep_ci95"] = np.where(summary["n_rep"] >= 2,
                                   t_dist.ppf(0.975, (summary["n_rep"] - 1).clip(lower=1)) * summary["rep_sem"],
                                   np.nan)
    summary.attrs["value"] = value
    return summary


def plot_kinase_across_cell_lines(profile,
                                  kinases,
                                  value="z_score",
                                  cell_lines=None,
                                  colors=None,
                                  sig_col="q_value",
                                  sig_threshold=0.05,
                                  ncols=3,
                                  panel_size=(4.4, 3.6),
                                  sharey=False,
                                  group_col="cell_line",
                                  error=None,
                                  replicate_summary=None,
                                  error_scale="sem",
                                  error_alpha=0.15,
                                  ylim=None,):
    """
    One panel per kinase, one line per cell line: `value` vs timepoint.

    `group_col` (added 2026-10-28) names the column that defines the lines, so the same plot
    draws one line per condition (`group_col="condition"`, output of
    weighted_kinase_activity_by_condition()) or per contrast (`group_col="contrast"`, output of
    differential_kinase_activity()). The default keeps the cell-line behaviour.

    Points that pass the significance threshold are drawn filled, others hollow (the
    significance always comes from the z test, whatever `value` is plotted).

    Args:
        profile: output of weighted_kinase_activity_by_cell_line().
        kinases: kinase names (columns of the weight matrix), one panel each.
        value: y-axis quantity: "z_score", "mean_fc" or "mean_fc_minus_population".
        cell_lines: subset/order of cell lines (default: all, in their categorical order).
        colors: optional {cell_line: colour}; missing lines get tab10 colours.
        sig_col: significance column for the filled/hollow marker (default "q_value").
        sig_threshold: threshold below which a point is filled (default 0.05).
        ncols: panels per row.
        panel_size: (width, height) of one panel in inches.
        sharey: share the y axis between panels (default False: kinases differ in scale).
        group_col: column whose values are drawn as separate lines (default "cell_line";
            "condition" or "contrast" for the condition comparison). `cell_lines` and `colors`
            then refer to the values of this column.
        error: shaded band around each line (added 2026-11-26). None (default) = no band;
            "se" = analytic standard error of the score from the KSEA formula
            (population_sd / sqrt(n_effective) for mean-based values, 1 for z_score), which treats
            substrates as independent and ignores replicate noise; "replicate" = spread of the
            score across replicates, from `replicate_summary`.
        replicate_summary: output of replicate_score_summary() for the same `value` (needed for
            error="replicate").
        error_scale: band half-width: "sem" (1 standard error, default), "ci95" (95% interval:
            1.96 SE for "se", t-based for "replicate") or "sd" (replicate SD; "replicate" only).
        error_alpha: band transparency (default 0.15).
        ylim: y-axis range (added 2026-11-26). None (default) = each panel scaled automatically
            (bands included); "shared" = one common automatic range for all panels; a tuple
            (low, high), e.g. (-1, 4) = that range for every panel (None inside the tuple keeps
            that end automatic, e.g. (None, 4)); a dict {kinase: (low, high)} = ranges for the
            listed kinases, the others automatic.

    Returns:
        (fig, axes) with axes flattened; unused panels are hidden. Kinases absent from the
        profile get an empty panel titled 'not scored'.
    """
    if cell_lines is None:
        cell_lines = list(profile[group_col].cat.categories) if hasattr(profile[group_col], "cat") \
            else list(dict.fromkeys(profile[group_col]))
    timepoints = list(profile["timepoint"].cat.categories) if hasattr(profile["timepoint"], "cat") \
        else list(dict.fromkeys(profile["timepoint"]))
    cmap = plt.get_cmap("tab10")
    colors = {**{cl: cmap(i % cmap.N) for i, cl in enumerate(cell_lines)}, **(colors or {})}

    nrows = int(np.ceil(len(kinases) / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, len(kinases)),
                             figsize=(panel_size[0] * min(ncols, len(kinases)), panel_size[1] * nrows),
                             sharey=sharey, squeeze=False,)
    axes = axes.ravel()
    x = np.arange(len(timepoints))
    if error == "replicate":
        if replicate_summary is None:
            raise ValueError("error='replicate' needs replicate_summary (replicate_score_summary()).")
        if replicate_summary.attrs.get("value", value) != value:
            raise ValueError(f"replicate_summary was computed for {replicate_summary.attrs['value']!r}, "
                             f"not for {value!r}.")
        half_col = {"sem": "rep_sem", "ci95": "rep_ci95", "sd": "rep_sd"}[error_scale]
        rep = replicate_summary.assign(timepoint=replicate_summary["timepoint"].astype(str),
                                       **{group_col: replicate_summary["cell_line"].astype(str)})
    elif error not in (None, "se",):
        raise ValueError(f"error must be None, 'se' or 'replicate', got {error!r}")
    for ax, kinase in zip(axes, kinases):
        sub = profile[profile["kinase"] == kinase]
        if sub.empty:
            ax.set_title(f"{kinase} (not scored)")
            continue
        for cell_line in cell_lines:
            series = (sub[sub[group_col] == cell_line]
                      .set_index("timepoint")
                      .reindex(timepoints))
            y = series[value].to_numpy(dtype=float)
            sig = series[sig_col].to_numpy(dtype=float) < sig_threshold
            half = None
            if error == "se":
                factor = 1.96 if error_scale == "ci95" else 1.0
                if value == "z_score":
                    half = np.full(len(x), factor)
                else:
                    half = factor * (series["population_sd"] / np.sqrt(series["n_effective"])).to_numpy(dtype=float)
            elif error == "replicate":
                spread = (rep[(rep["kinase"] == kinase) & (rep[group_col] == str(cell_line))]
                          .set_index("timepoint")[half_col]
                          .reindex([str(t) for t in timepoints]))
                half = spread.to_numpy(dtype=float)
            if half is not None:
                ax.fill_between(x, y - half, y + half, color=colors[cell_line], alpha=error_alpha, lw=0,)
            ax.plot(x, y, "-", color=colors[cell_line], lw=1.6, label=cell_line,)
            ax.scatter(x[sig], y[sig], color=colors[cell_line], s=32, zorder=3,)
            ax.scatter(x[~sig], y[~sig], facecolors="white", edgecolors=colors[cell_line], s=24, zorder=3,)
        ax.axhline(0, color="grey", ls="--", lw=1,)
        ax.set_xticks(x)
        ax.set_xticklabels(timepoints,)
        ax.set_title(kinase)
        ax.set_xlabel("timepoint")
        ax.set_ylabel(value)
        ax.grid(alpha=0.3,)
    used = axes[:len(kinases)]
    if isinstance(ylim, str):
        if ylim != "shared":
            raise ValueError(f"ylim must be None, 'shared', a (low, high) tuple or a dict, got {ylim!r}")
        lows, highs = zip(*(ax.get_ylim() for ax in used))
        for ax in used:
            ax.set_ylim(min(lows), max(highs),)
    elif isinstance(ylim, dict):
        for ax, kinase in zip(used, kinases):
            if kinase in ylim:
                ax.set_ylim(*ylim[kinase],)
    elif ylim is not None:
        low, high = ylim
        for ax in used:
            ax.set_ylim(bottom=low, top=high,)
    for ax in axes[len(kinases):]:
        ax.set_visible(False)
    axes[min(len(kinases), len(axes)) - 1].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left",)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# 7. SIGNOR curated kinase -> site links on top of the predicted weights
# ---------------------------------------------------------------------------
# Added 2026-10-16. kinase_library weights are motif predictions; SIGNOR lists experimentally
# reported kinase -> residue links. add_signor_weights() raises the weight of every SIGNOR kinase
# on its reported site to max(w, curated_weight) (default 1 = a perfect motif match). Nothing is
# lowered: a site curated for ERK2 keeps its predicted weight for every other kinase. SIGNOR's
# EFFECT (up/down-regulates the substrate) plays no role. The common name is the UniProt
# accession: kinase_library matrix names are mapped to it with kl.get_kinome_info(); a SIGNOR
# family ('SIGNOR-PF1' = ERK1/2) or complex ('SIGNOR-C17' = CyclinB/CDK1) credits every member
# that has a kinase_library model (for a complex, in practice its catalytic subunit[s]).

def load_signor_groups(families_path=None,
                       complexes_path=None,):
    """
    Read SIGNOR's protein-family and complex membership tables.

    Both are SIGNOR downloads (signor.uniroma2.it/download_complexes.php), ';'-separated with
    columns "SIGNOR ID", "... NAME", "LIST OF ENTITIES" (comma-separated UniProt accessions).

    Args:
        families_path: SIGNOR protein-family csv (e.g. External_Data/Metadata/Signor/
            SIGNOR_protein_families_16_10_26.csv), or None to skip families.
        complexes_path: SIGNOR complex csv (e.g. .../SIGNOR_complexes_16_10_26.csv), or None to
            skip complexes.

    Returns:
        Dict {signor_id: list of member UniProt accessions}. Members that are not plain UniProt
        accessions (nested SIGNOR ids, chemicals) are kept as they are and later ignored.
    """
    groups = {}
    for path in (families_path, complexes_path):
        if path is None:
            continue
        table = pd.read_csv(path, sep=";", dtype=str)
        id_col, members_col = table.columns[0], table.columns[-1]
        for signor_id, members in zip(table[id_col], table[members_col]):
            if isinstance(signor_id, str) and isinstance(members, str):
                groups[signor_id.strip()] = [m.strip() for m in members.split(",") if m.strip()]
    return groups


def kinome_uniprot_map(kinase_names=None,):
    """
    Map kinase_library matrix names to UniProt accessions and back.

    Args:
        kinase_names: matrix names to keep (e.g. the columns of the weight matrix); None keeps
            every kinase in kl.get_kinome_info().

    Returns:
        DataFrame with columns kinase (matrix name, e.g. 'ERK2', 'BMPR2_TYR'), uniprot and
        type ('ser_thr' / 'tyrosine').
    """
    import kinase_library as kl

    info = kl.get_kinome_info()
    table = pd.DataFrame({"kinase": info["MATRIX_NAME"].astype(str),
                          "uniprot": info["UNIPROT_ID"].astype(str),
                          "type": info["TYPE"].astype(str),})
    if kinase_names is not None:
        table = table[table["kinase"].isin(set(kinase_names))]
    return table.reset_index(drop=True)


def signor_kinase_site_pairs(signor,
                             kinase_names,
                             groups=None,
                             include_families=True,
                             include_complexes=True,):
    """
    Turn SIGNOR kinase -> residue links into (substrate site, kinase_library kinase) pairs.

    Args:
        signor: output of transformations.load_signor_phosphorylations() (columns protein_Id,
            residue, signor_kinase = SIGNOR IDA, signor_effect; the effect is ignored).
        kinase_names: kinase_library matrix names that may receive weight (weight-matrix columns).
        groups: {signor_id: member accessions} from load_signor_groups(); needed to expand
            families / complexes, None drops them.
        include_families: expand 'SIGNOR-PF*' families to all their members.
        include_complexes: expand 'SIGNOR-C*' complexes to all their members.

    Returns:
        DataFrame with columns protein_Id, residue, kinase (matrix name), uniprot (the kinase's
        accession), signor_kinase (the SIGNOR id it came from) and source ('protein', 'family'
        or 'complex'), one row per distinct (site, kinase). A kinase with matrices in both
        kinomes (e.g. BMPR2 / BMPR2_TYR) is credited through the one matching the residue type
        (Y -> tyrosine, S/T -> ser_thr). SIGNOR kinases without a kinase_library model are dropped.
    """
    kinome = kinome_uniprot_map(kinase_names)
    by_uniprot = kinome.groupby("uniprot")
    groups = groups or {}

    rows = []
    for protein, residue, signor_id in zip(signor["protein_Id"], signor["residue"], signor["signor_kinase"]):
        signor_id = str(signor_id)
        if signor_id.startswith("SIGNOR-PF"):
            if not include_families:
                continue
            members, source = groups.get(signor_id, []), "family"
        elif signor_id.startswith("SIGNOR-C"):
            if not include_complexes:
                continue
            members, source = groups.get(signor_id, []), "complex"
        elif signor_id.startswith("SIGNOR-"):
            continue   # fusion proteins, phenotypes, ...
        else:
            members, source = [signor_id], "protein"
        wanted_type = "tyrosine" if str(residue).startswith("Y") else "ser_thr"
        for accession in members:
            if accession not in by_uniprot.groups:
                continue
            options = by_uniprot.get_group(accession)
            matching = options[options["type"] == wanted_type]
            chosen = matching if len(matching) else options.iloc[[0]]
            for kinase in chosen["kinase"]:
                rows.append({"protein_Id": str(protein),
                             "residue": str(residue),
                             "kinase": kinase,
                             "uniprot": accession,
                             "signor_kinase": signor_id,
                             "source": source,})
    pairs = pd.DataFrame(rows, columns=["protein_Id", "residue", "kinase", "uniprot", "signor_kinase", "source"])
    return pairs.drop_duplicates(subset=["protein_Id", "residue", "kinase"]).reset_index(drop=True)


def add_signor_weights(weights,
                       df,
                       pairs,
                       curated_weight=1.0,
                       site_col="site",
                       sites_col="PhosSites",
                       protein_col="protein_Id",):
    """
    Raise the weight of SIGNOR-curated kinases on their reported sites: w = max(w, curated_weight).

    A row is matched on protein + residue: its `PhosSites` (one residue for single and `_dec`
    rows, 'S755;S758' for an undeconvoluted multi-site row, credited when any residue matches)
    against the residue of each SIGNOR pair. No weight is lowered.

    Args:
        weights: DataFrame sites x kinases from percentile_to_weights(); index = site keys.
        df: the scored table (e.g. df_dec_scored) carrying site_col, sites_col and protein_col.
        pairs: output of signor_kinase_site_pairs().
        curated_weight: weight a curated (site, kinase) pair is raised to (default 1.0).
        site_col: column holding the site key that indexes `weights`.
        sites_col: column holding the localized residues ('S755' or 'S755;S758').
        protein_col: column holding the UniProt accession of the site's protein.

    Returns:
        (new_weights, matches, per_kinase):
            new_weights - copy of weights with the curated entries raised;
            matches - one row per (site, kinase) credited: site, protein_Id, residue, kinase,
                signor_kinase, source, weight_before, weight_after;
            per_kinase - per kinase: n_curated_sites, n_already_at_or_above (weight was already
                >= curated_weight), n_raised_from_zero (predicted weight 0, now counts),
                n_raised (any increase), n_effective_before / n_effective_after.
    """
    new = weights.copy()
    rows = df[df[site_col].isin(weights.index)][[site_col, sites_col, protein_col]].copy()
    rows["residue"] = rows[sites_col].astype(str).str.split(";")
    rows = rows.explode("residue")
    rows["residue"] = rows["residue"].str.strip()
    rows[protein_col] = rows[protein_col].astype(str)
    merged = rows.merge(pairs,
                        left_on=[protein_col, "residue"],
                        right_on=["protein_Id", "residue"],
                        how="inner",)
    merged = merged[merged["kinase"].isin(new.columns)]
    merged = merged.drop_duplicates(subset=[site_col, "kinase"])

    if len(merged):
        row_idx = new.index.get_indexer(merged[site_col])
        col_idx = new.columns.get_indexer(merged["kinase"])
        values = new.to_numpy(dtype=float, copy=True)
        before = values[row_idx, col_idx].copy()
        values[row_idx, col_idx] = np.maximum(before, float(curated_weight))
        new = pd.DataFrame(values, index=new.index, columns=new.columns)
        after = values[row_idx, col_idx]
    else:
        before = after = np.array([])
    matches = pd.DataFrame({"site": merged[site_col].to_numpy(),
                            "protein_Id": merged[protein_col].to_numpy(),
                            "residue": merged["residue"].to_numpy(),
                            "kinase": merged["kinase"].to_numpy(),
                            "signor_kinase": merged["signor_kinase"].to_numpy(),
                            "source": merged["source"].to_numpy(),
                            "weight_before": before,
                            "weight_after": after,})

    def n_eff(w):
        """
        Effective number of substrates per kinase.

        Args:
            w: weight DataFrame.

        Returns:
            Series (sum w)^2 / sum w^2 per kinase (NaN when every weight is 0).
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return w.sum() ** 2 / (w ** 2).sum()

    grouped = matches.groupby("kinase")
    per_kinase = pd.DataFrame({
        "n_curated_sites": grouped.size(),
        "n_already_at_or_above": grouped["weight_before"].apply(lambda s: int((s >= curated_weight).sum())),
        "n_raised_from_zero": grouped["weight_before"].apply(lambda s: int((s == 0).sum())),
        "n_raised": grouped.apply(lambda g: int((g["weight_after"] > g["weight_before"]).sum())),
    }) if len(matches) else pd.DataFrame(columns=["n_curated_sites", "n_already_at_or_above",
                                                  "n_raised_from_zero", "n_raised"])
    per_kinase["n_effective_before"] = n_eff(weights).reindex(per_kinase.index)
    per_kinase["n_effective_after"] = n_eff(new).reindex(per_kinase.index)
    per_kinase = per_kinase.sort_values("n_curated_sites", ascending=False)
    return new, matches, per_kinase


# ---------------------------------------------------------------------------
# 8. Comparing stimulation conditions (hme1_2: EGF / INS / EGFnINS)
# ---------------------------------------------------------------------------
# Added 2026-10-28 for kinase_activity_conditions_hme1_2.ipynb. The weights depend on
# sequence only, so one weight matrix serves every condition, and in hme1_2 every condition
# is measured on the same sites (all three arms sit in the same plexes). Three layers:
#
#   (a) activity per condition — weighted_kinase_activity_by_condition(): section 5 run once
#       per condition and stacked (mirrors section 6, one condition per line instead of one
#       cell line).
#   (b) differential activity — differential_kinase_activity(): weighted KSEA on a per-site
#       LINEAR COMBINATION of the conditions' fold changes, e.g. EGFnINS - EGF. The contrast
#       is formed site by site first, so each site is its own control, and the all-site mean of
#       the contrast is subtracted, so a shift that moves every site in one arm (the +0.3 log2
#       EGFnINS channel offset at 15 min) cancels. z > 0 = this kinase's substrates rose MORE in
#       the first condition than an average site did.
#   (c) plex-level replicate test — plex_level_kinase_test(): the same contrast computed
#       within each TMT plex (each plex has its own starve channel, shared by the three arms),
#       and the four per-plex kinase scores tested with a one-sample t-test (df = n_plex - 1).
#       The replicate unit is the plex, so the correlation between sites — which makes the
#       KSEA q-values far too small — no longer matters. Low power (4 plexes), honest error.

def weighted_kinase_activity_by_condition(df,
                                          weights,
                                          conditions,
                                          cell_line="WT",
                                          data_type="log2:FC",
                                          timepoints=None,
                                          starve_from_full=True,
                                          site_col="site",
                                          min_effective_substrates=5.0,
                                          fdr_method="fdr_bh",):
    """
    Run weighted_kinase_activity_profile() once per condition and stack the results.

    Args:
        df: data table with a `site_col` key and {cell_line}_{data_type}_{_condition_}_{tp}
            columns for every condition in `conditions`.
        weights: DataFrame, sites x kinases, from percentile_to_weights() (and optionally
            add_signor_weights()).
        conditions: condition tokens without underscores, in plotting order,
            e.g. ["EGF", "INS", "EGFnINS"].
        cell_line: cell line token (default "WT").
        data_type: fold-change data type (default "log2:FC").
        timepoints: stimulation timepoints; None = every timepoint of each condition except
            full / starve.
        starve_from_full: add the "starve" point from -log2:FC_full (default True). In hme1_2
            the full and starve channels are shared by the three arms, so this point is the
            same in every condition (a useful sanity check).
        site_col: column holding the site key (default "site").
        min_effective_substrates: passed to weighted_ksea_from_values() (default 5).
        fdr_method: multipletests method, applied per condition and timepoint (default BH).

    Returns:
        (per_condition, profile):
            per_condition - dict {condition: {timepoint: kinase x statistics DataFrame}};
            profile - tidy long DataFrame (kinase, condition, timepoint, n_effective, mean_fc,
                population_mean, z_score, p_value, q_value, ...) plus
                `mean_fc_minus_population` (= mean_fc - population_mean, the z numerator in
                log2 units). `condition` and `timepoint` are ordered categoricals.
    """
    per_condition, frames, order = {}, [], []
    for condition in conditions:
        per_tp, profile = weighted_kinase_activity_profile(df,
                                                           weights,
                                                           condition=condition,
                                                           cell_line=cell_line,
                                                           data_type=data_type,
                                                           timepoints=timepoints,
                                                           starve_from_full=starve_from_full,
                                                           site_col=site_col,
                                                           min_effective_substrates=min_effective_substrates,
                                                           fdr_method=fdr_method,)
        per_condition[condition] = per_tp
        order += [tp for tp in profile["timepoint"].cat.categories if tp not in order]
        profile["timepoint"] = profile["timepoint"].astype(str)
        frames.append(profile)
    profile = pd.concat(frames, ignore_index=True,)
    profile["timepoint"] = pd.Categorical(profile["timepoint"], categories=order, ordered=True,)
    profile["condition"] = pd.Categorical(profile["condition"], categories=list(conditions), ordered=True,)
    profile["mean_fc_minus_population"] = profile["mean_fc"] - profile["population_mean"]
    return per_condition, profile


def _condition_timepoint_columns(df,
                                 condition,
                                 cell_line="WT",
                                 data_type="log2:FC",):
    """
    Map timepoint -> column name for one cell line, data type and condition.

    Args:
        df: table following the {CellLine}_{DataType}_{Treatment}_{TimePoint} scheme.
        condition: condition token without underscores.
        cell_line: cell line token (default "WT").
        data_type: data type (default "log2:FC"); must be a non-replicate type.

    Returns:
        dict {timepoint: column}, in column order.
    """
    from src.column_spec import ColumnSpec

    columns = ColumnSpec.select(df,
                                cell_lines=[cell_line],
                                data_type=data_type,
                                conditions=[f"_{condition}_"],
                                exclude_replicate_cols=True,)
    return {c.split("_")[3]: c for c in columns if c.split("_")[0] == cell_line}


def _stimulation_timepoints(tp_maps,):
    """
    Stimulation timepoints shared by several conditions, in the order of the first one.

    Args:
        tp_maps: list of {timepoint: column} dicts (one per condition).

    Returns:
        list of timepoint labels present in every map, excluding full and starve.
    """
    shared = set.intersection(*[set(m) for m in tp_maps])
    return [tp for tp in tp_maps[0] if tp in shared and tp not in ("full", "starve")]


def condition_contrast_values(df,
                              contrast,
                              cell_line="WT",
                              data_type="log2:FC",
                              timepoints=None,
                              site_col="site",
                              scale=None,):
    """
    Per-site linear combination of the conditions' fold changes at each timepoint.

    For contrast {"EGFnINS": 1, "EGF": -1} the value of site i at timepoint t is
    FC_EGFnINS,i(t) - FC_EGF,i(t). Within hme1_2 all three arms divide by the same starve
    channel, so the starve term cancels exactly and the contrast is
    log2(EGFnINS_t) - log2(EGF_t). {"EGFnINS": 1, "EGF": -1, "INS": -1} is the departure from
    additivity (does co-stimulation give more or less than the sum of the single responses).

    Args:
        df: table with a `site_col` key and the {cell_line}_{data_type}_{_condition_}_{tp}
            columns of every condition in the contrast.
        contrast: dict {condition: coefficient}.
        cell_line: cell line token (default "WT").
        data_type: fold-change data type (default "log2:FC").
        timepoints: timepoints to build; None = stimulation timepoints shared by every
            condition of the contrast (full / starve excluded).
        site_col: column holding the site key (default "site").
        scale: None (default) uses the fold changes as they are. "mad" first divides each
            condition's column by its robust spread at that timepoint (1.4826 x MAD over all
            sites, after removing the median), so a condition whose whole fold-change
            distribution is WIDER (a scale difference, e.g. a compressed / expanded TMT
            channel) cannot by itself make the contrast differ. Values are then in SD units.
            A sensitivity check: real biology that widens the distribution is removed too.

    Returns:
        DataFrame sites x timepoints (index = site keys). A site missing in any condition at a
        timepoint is NaN there.
    """
    tp_maps = {c: _condition_timepoint_columns(df, c, cell_line=cell_line, data_type=data_type,)
               for c in contrast}
    for condition, mapping in tp_maps.items():
        if not mapping:
            raise ValueError(f"No {cell_line}_{data_type}_{condition}_* columns in the table.")
    if timepoints is None:
        timepoints = _stimulation_timepoints(list(tp_maps.values()))
    data = df.set_index(site_col)
    out = {}
    for tp in timepoints:
        total = None
        for condition, coef in contrast.items():
            column = data[tp_maps[condition][str(tp)]].astype(float)
            if scale == "mad":
                centred = column - column.median()
                column = centred / (1.4826 * centred.abs().median())
            elif scale is not None:
                raise ValueError("scale must be None or 'mad'.")
            term = float(coef) * column
            total = term if total is None else total + term
        out[str(tp)] = total
    return pd.DataFrame(out)


def differential_kinase_activity(df,
                                 weights,
                                 contrasts,
                                 cell_line="WT",
                                 data_type="log2:FC",
                                 timepoints=None,
                                 site_col="site",
                                 min_effective_substrates=5.0,
                                 fdr_method="fdr_bh",
                                 scale=None,):
    """
    Weighted KSEA on per-site contrasts between conditions (differential kinase activity).

    For every contrast and timepoint, weighted_ksea_from_values() is run on the contrast vector
    from condition_contrast_values(). Its outputs then mean:
      * mean_fc — weighted mean of the CONTRAST over the kinase's substrates (e.g. how much
        higher, in log2, its substrates are in EGFnINS than in EGF);
      * population_mean — the same contrast averaged over all sites (a global shift between
        the two arms, e.g. a channel offset); it is subtracted before z;
      * z_score — (mean_fc - population_mean) / SE: does this kinase's substrate set differ
        between the conditions MORE than an average site does.

    Args:
        df: table with a `site_col` key and the fold-change columns of every condition used.
        weights: DataFrame, sites x kinases (percentile_to_weights / add_signor_weights).
        contrasts: dict {name: {condition: coefficient}}, e.g.
            {"EGFnINS-EGF": {"EGFnINS": 1, "EGF": -1}}. The name is what plots show.
        cell_line: cell line token (default "WT").
        data_type: fold-change data type (default "log2:FC").
        timepoints: timepoints to score; None = stimulation timepoints shared by the contrast's
            conditions.
        site_col: column holding the site key (default "site").
        min_effective_substrates: passed to weighted_ksea_from_values() (default 5).
        fdr_method: multipletests method, applied per contrast and timepoint (default BH).
        scale: passed to condition_contrast_values() (None, or "mad" for the scale-free
            sensitivity check).

    Returns:
        Tidy long DataFrame: kinase, contrast, timepoint, n_sites, sum_weights, n_effective,
        mean_fc, population_mean, population_sd, z_score, p_value, q_value,
        mean_fc_minus_population. `contrast` (order of `contrasts`) and `timepoint` are ordered
        categoricals.
    """
    frames, order = [], []
    for name, contrast in contrasts.items():
        values = condition_contrast_values(df,
                                           contrast,
                                           cell_line=cell_line,
                                           data_type=data_type,
                                           timepoints=timepoints,
                                           site_col=site_col,
                                           scale=scale,)
        order += [tp for tp in values.columns if tp not in order]
        for tp in values.columns:
            scores = weighted_ksea_from_values(values[tp],
                                               weights,
                                               min_effective_substrates=min_effective_substrates,)
            scores["q_value"] = np.nan
            tested = scores["p_value"].notna()
            if tested.any():
                scores.loc[tested, "q_value"] = multipletests(scores.loc[tested, "p_value"],
                                                              method=fdr_method,)[1]
            long = scores.reset_index()
            long["contrast"] = name
            long["timepoint"] = tp
            frames.append(long)
    out = pd.concat(frames, ignore_index=True,)
    out["timepoint"] = pd.Categorical(out["timepoint"], categories=order, ordered=True,)
    out["contrast"] = pd.Categorical(out["contrast"], categories=list(contrasts), ordered=True,)
    out["mean_fc_minus_population"] = out["mean_fc"] - out["population_mean"]
    lead = ["kinase", "contrast", "timepoint"]
    return out[lead + [c for c in out.columns if c not in lead]]


def plex_fold_changes(df,
                      condition,
                      cell_line="WT",
                      timepoints=None,
                      replicates=None,
                      data_type="log2:abs",
                      site_col="site",):
    """
    Within-plex fold changes FC_r(t) = log2:abs(t, r) - log2:abs(starve, r) for one condition.

    In hme1_2 each replicate r is one TMT plex holding its own full and starve channels,
    shared by the three condition arms (see condition_prediction.plex_structure_report), so a
    plex-level fold change uses only measurements from one plex.

    Args:
        df: table with {cell_line}_{data_type}_{_condition_}_{tp}_{rep} replicate columns.
        condition: condition token without underscores.
        cell_line: cell line token (default "WT").
        timepoints: stimulation timepoints; None = every timepoint except full / starve.
        replicates: replicate tokens; None = every replicate found (r1, r2, ...).
        data_type: replicate-level log2 data type (default "log2:abs"). Zeros must already be
            NaN (they are in the 2026-10 hme1_2 tables; otherwise rebuild from raw:abs).
        site_col: column holding the site key (default "site").

    Returns:
        dict {replicate: DataFrame sites x timepoints} (index = site keys).
    """
    from src.column_spec import ColumnSpec

    columns = [c for c in ColumnSpec.select(df,
                                            cell_lines=[cell_line],
                                            data_type=data_type,
                                            conditions=[f"_{condition}_"],)
               if c.split("_")[0] == cell_line and len(c.split("_")) == 5]
    if not columns:
        raise ValueError(f"No {cell_line}_{data_type}_{condition}_*_r* columns in the table.")
    by_rep = {}
    for c in columns:
        _, _, _, tp, rep = c.split("_")
        by_rep.setdefault(rep, {})[tp] = c
    if replicates is None:
        replicates = sorted(by_rep)
    data = df.set_index(site_col)
    out = {}
    for rep in replicates:
        mapping = by_rep[rep]
        if "starve" not in mapping:
            raise ValueError(f"Replicate {rep} has no starve column for {condition}.")
        tps = timepoints if timepoints is not None else [tp for tp in mapping if tp not in ("full", "starve")]
        starve = data[mapping["starve"]].astype(float)
        out[rep] = pd.DataFrame({str(tp): data[mapping[str(tp)]].astype(float) - starve for tp in tps})
    return out


def plex_level_kinase_test(df,
                           weights,
                           contrasts,
                           cell_line="WT",
                           timepoints=None,
                           replicates=None,
                           site_col="site",
                           min_effective_substrates=5.0,
                           fdr_method="fdr_bh",):
    """
    Replicate-level (plex-level) test of kinase activity or of a contrast between conditions.

    For every plex r, the contrast is built from that plex's fold changes only, and the
    kinase-specific score d_K,r(t) = weighted substrate mean - all-site mean is computed with
    weighted_ksea_from_values() (the all-site mean is per plex, so plex-wide offsets cancel).
    The n_plex scores are then tested against 0 with a one-sample t-test. The error term is
    the plex-to-plex scatter of the KINASE score, so site-to-site correlation (shared motifs,
    several sites per protein) cannot inflate the significance the way it does for KSEA's z.
    A single-condition contrast ({"EGF": {"EGF": 1}}) tests activation vs starve itself.

    Args:
        df: table with replicate-level log2:abs columns and a `site_col` key.
        weights: DataFrame, sites x kinases.
        contrasts: dict {name: {condition: coefficient}}.
        cell_line: cell line token (default "WT").
        timepoints: stimulation timepoints; None = every one present.
        replicates: replicate (plex) tokens; None = every replicate found.
        site_col: column holding the site key (default "site").
        min_effective_substrates: a plex whose observed n_effective is below this gives NaN.
        fdr_method: multipletests method, applied per contrast and timepoint (default BH).

    Returns:
        (summary, per_plex):
            summary - long DataFrame kinase, contrast, timepoint, n_plex, mean_score (mean of
                d over plexes, log2 units, comparable to mean_fc_minus_population), sd_score,
                t_stat, p_value, q_value, n_same_sign (plexes agreeing with the sign of the
                mean); `contrast` and `timepoint` ordered categoricals;
            per_plex - long DataFrame kinase, contrast, timepoint, replicate, score.
    """
    from scipy.stats import t as t_dist

    conditions = sorted({c for contrast in contrasts.values() for c in contrast})
    plex_fc = {c: plex_fold_changes(df,
                                    c,
                                    cell_line=cell_line,
                                    timepoints=timepoints,
                                    replicates=replicates,
                                    site_col=site_col,) for c in conditions}
    reps = sorted(set.intersection(*[set(v) for v in plex_fc.values()]))

    rows, tp_order = [], []
    for name, contrast in contrasts.items():
        for rep in reps:
            values = None
            for condition, coef in contrast.items():
                term = float(coef) * plex_fc[condition][rep]
                values = term if values is None else values + term
            for tp in values.columns:
                if tp not in tp_order:
                    tp_order.append(tp)
                scores = weighted_ksea_from_values(values[tp],
                                                   weights,
                                                   min_effective_substrates=min_effective_substrates,)
                score = (scores["mean_fc"] - scores["population_mean"]).where(scores["n_effective"]
                                                                               >= min_effective_substrates)
                rows.append(pd.DataFrame({"kinase": score.index,
                                          "contrast": name,
                                          "timepoint": tp,
                                          "replicate": rep,
                                          "score": score.to_numpy(),}))
    per_plex = pd.concat(rows, ignore_index=True,)

    grouped = per_plex.groupby(["contrast", "timepoint", "kinase"], sort=False,)["score"]
    summary = grouped.agg(n_plex="count", mean_score="mean", sd_score="std",).reset_index()
    n_pos = grouped.apply(lambda s: int((s > 0).sum())).to_numpy()
    n_neg = grouped.apply(lambda s: int((s < 0).sum())).to_numpy()
    summary["n_same_sign"] = np.where(summary["mean_score"] >= 0, n_pos, n_neg)
    with np.errstate(divide="ignore", invalid="ignore"):
        summary["t_stat"] = summary["mean_score"] / (summary["sd_score"] / np.sqrt(summary["n_plex"]))
    dof = summary["n_plex"] - 1
    summary["p_value"] = np.where((dof > 0) & np.isfinite(summary["t_stat"]),
                                  2 * t_dist.sf(np.abs(summary["t_stat"]), np.maximum(dof, 1)),
                                  np.nan,)
    summary["q_value"] = np.nan
    for _, idx in summary.groupby(["contrast", "timepoint"], sort=False,).groups.items():
        tested = summary.loc[idx, "p_value"].notna()
        tested_idx = tested.index[tested]
        if len(tested_idx):
            summary.loc[tested_idx, "q_value"] = multipletests(summary.loc[tested_idx, "p_value"],
                                                               method=fdr_method,)[1]
    for frame in (summary, per_plex):
        frame["timepoint"] = pd.Categorical(frame["timepoint"], categories=tp_order, ordered=True,)
        frame["contrast"] = pd.Categorical(frame["contrast"], categories=list(contrasts), ordered=True,)
    summary = summary[["kinase", "contrast", "timepoint", "n_plex", "mean_score", "sd_score",
                       "t_stat", "p_value", "q_value", "n_same_sign"]]
    return summary, per_plex


def condition_response_table(profile,
                             conditions=None,
                             value="z_score",
                             threshold=3.0,
                             sig_col="q_value",
                             sig_threshold=0.05,
                             direction="up",
                             exclude_timepoints=("starve",),):
    """
    Per kinase: in which conditions it responds, how strongly and when it peaks.

    A kinase "responds" in a condition when, at any stimulation timepoint, its `value` passes
    `threshold` in the chosen direction AND `sig_col` < `sig_threshold`. The peak is the
    timepoint with the largest value (direction "up") or the smallest (direction "down");
    ties go to the earliest timepoint.

    Args:
        profile: output of weighted_kinase_activity_by_condition().
        conditions: conditions to use, in order (default: categorical order of the profile).
        value: quantity thresholded and peaked (default "z_score").
        threshold: |value| needed to count as responding (default 3).
        sig_col: significance column (default "q_value"); None skips the significance check.
        sig_threshold: significance cut-off (default 0.05).
        direction: "up" (activation) or "down" (inhibition / substrates below average).
        exclude_timepoints: timepoints ignored (default ("starve",): shared by every arm).

    Returns:
        DataFrame indexed by kinase with, per condition c: `peak_{c}` (value at the peak),
        `peak_tp_{c}` (peak timepoint) and `responds_{c}` (bool), plus `pattern` — the
        responding conditions joined with "+", or "none".
    """
    if conditions is None:
        conditions = list(profile["condition"].cat.categories) if hasattr(profile["condition"], "cat") \
            else list(dict.fromkeys(profile["condition"]))
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'.")
    sign = 1.0 if direction == "up" else -1.0
    data = profile[~profile["timepoint"].astype(str).isin(exclude_timepoints)]
    timepoints = [tp for tp in (data["timepoint"].cat.categories if hasattr(data["timepoint"], "cat")
                                else dict.fromkeys(data["timepoint"])) if tp not in exclude_timepoints]
    out = {}
    for condition in conditions:
        sub = data[data["condition"] == condition]
        signed = sub.pivot_table(index="kinase", columns="timepoint", values=value,
                                 observed=False, dropna=False,).reindex(columns=timepoints) * sign
        passed = signed >= threshold
        if sig_col is not None:
            sig = sub.pivot_table(index="kinase", columns="timepoint", values=sig_col,
                                  observed=False, dropna=False,).reindex(columns=timepoints)
            passed &= sig.reindex(index=signed.index) < sig_threshold
        filled = signed.fillna(-np.inf)
        peak_tp = filled.idxmax(axis=1).where(signed.notna().any(axis=1))
        out[f"peak_{condition}"] = signed.max(axis=1) * sign
        out[f"peak_tp_{condition}"] = peak_tp
        out[f"responds_{condition}"] = passed.any(axis=1)
    table = pd.DataFrame(out)
    flags = table[[f"responds_{c}" for c in conditions]].fillna(False).astype(bool)
    table["pattern"] = flags.apply(lambda r: "+".join(c for c, f in zip(conditions, r) if f) or "none", axis=1,)
    return table


def co_stimulation_classes(diff_long,
                           combined="EGFnINS",
                           singles=("EGF", "INS"),
                           value="z_score",
                           threshold=3.0,
                           sig_col="q_value",
                           sig_threshold=0.05,):
    """
    Classify each kinase x timepoint by how co-stimulation compares with BOTH single stimuli.

    Uses the two contrasts named f"{combined}-{singles[0]}" and f"{combined}-{singles[1]}"
    from differential_kinase_activity(). A contrast is "higher" when value >= threshold and
    sig < sig_threshold, "lower" when value <= -threshold and sig < sig_threshold, otherwise
    "same". Requiring BOTH contrasts (an intersection-union rule) is what "different from the
    single stimulations" means:

        higher + higher -> "above both"     co-stimulation exceeds each single stimulus
        lower  + lower  -> "below both"     co-stimulation is below each single stimulus
        same vs A, differs from B -> f"like {A}"   co-stimulation follows stimulus A
        same vs B, differs from A -> f"like {B}"
        higher vs one, lower vs the other -> "between"   intermediate (an average of the two)
        same + same     -> "like both"      no difference detected

    Args:
        diff_long: output of differential_kinase_activity() holding both contrasts.
        combined: co-stimulation condition token (default "EGFnINS").
        singles: the two single-stimulus tokens (default ("EGF", "INS")).
        value: column used (default "z_score"; "t_stat" for plex_level_kinase_test output
            renamed accordingly also works).
        threshold: |value| needed (default 3).
        sig_col: significance column (default "q_value"); None skips it.
        sig_threshold: significance cut-off (default 0.05).

    Returns:
        DataFrame (kinase, timepoint, value_vs_{A}, value_vs_{B}, class) with `timepoint` in
        the categorical order of the input.
    """
    a, b = singles
    names = {a: f"{combined}-{a}", b: f"{combined}-{b}"}
    wide = {}
    for single, name in names.items():
        sub = diff_long[diff_long["contrast"] == name]
        if sub.empty:
            raise ValueError(f"Contrast {name!r} not found in diff_long.")
        sub = sub.set_index(["kinase", "timepoint"])
        wide[f"{value}_vs_{single}"] = sub[value]
        wide[f"sig_vs_{single}"] = sub[sig_col] if sig_col is not None else 0.0
    table = pd.DataFrame(wide)

    def call(v, s):
        """
        Direction of one contrast.

        Args:
            v: Series of contrast values.
            s: Series of significance values.

        Returns:
            Series of "higher" / "lower" / "same".
        """
        sig = s < sig_threshold if sig_col is not None else pd.Series(True, index=v.index)
        out = pd.Series("same", index=v.index)
        out[(v >= threshold) & sig] = "higher"
        out[(v <= -threshold) & sig] = "lower"
        return out

    call_a = call(table[f"{value}_vs_{a}"], table[f"sig_vs_{a}"])
    call_b = call(table[f"{value}_vs_{b}"], table[f"sig_vs_{b}"])
    cls = pd.Series("like both", index=table.index)
    cls[(call_a == "higher") & (call_b == "higher")] = "above both"
    cls[(call_a == "lower") & (call_b == "lower")] = "below both"
    cls[(call_a == "same") & (call_b != "same")] = f"like {a}"
    cls[(call_b == "same") & (call_a != "same")] = f"like {b}"
    cls[((call_a == "higher") & (call_b == "lower")) | ((call_a == "lower") & (call_b == "higher"))] = "between"
    table["class"] = cls
    table = table.drop(columns=[f"sig_vs_{a}", f"sig_vs_{b}"]).reset_index()
    return table


def condition_profile_similarity(profile,
                                 pairs,
                                 value="mean_fc_minus_population",
                                 exclude_timepoints=("starve",),):
    """
    Per kinase, compare the SHAPE and the SIZE of its activity profile between two conditions.

    Over the stimulation timepoints, for each pair (A, B):
      * r_{A}_{B} — Pearson correlation of the two profiles (shape; 1 = same time course);
      * slope_{A}_{B} — least-squares slope of B on A through the origin (size; 1 = same
        amplitude, < 1 = B smaller, > 1 = B larger). Only meaningful when r is high.

    Args:
        profile: output of weighted_kinase_activity_by_condition().
        pairs: list of (condition_A, condition_B) tuples.
        value: profile quantity compared (default "mean_fc_minus_population", log2 units; with
            "z_score" the slope also absorbs differences in n_effective, which are none here
            because the weights are shared).
        exclude_timepoints: timepoints left out (default ("starve",)).

    Returns:
        DataFrame indexed by kinase with r_ and slope_ columns for every pair.
    """
    data = profile[~profile["timepoint"].astype(str).isin(exclude_timepoints)]
    wide = data.pivot_table(index="kinase", columns=["condition", "timepoint"], values=value,
                            observed=True,)
    out = {}
    for a, b in pairs:
        xa = wide[a].to_numpy(dtype=float)
        xb = wide[b].to_numpy(dtype=float)
        xa_c = xa - np.nanmean(xa, axis=1, keepdims=True)
        xb_c = xb - np.nanmean(xb, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.nansum(xa_c * xb_c, axis=1) / np.sqrt(np.nansum(xa_c ** 2, axis=1) * np.nansum(xb_c ** 2, axis=1))
            slope = np.nansum(xa * xb, axis=1) / np.nansum(xa ** 2, axis=1)
        out[f"r_{a}_{b}"] = r
        out[f"slope_{a}_{b}"] = slope
    return pd.DataFrame(out, index=wide.index)


def top_kinases(profile,
                value="z_score",
                n=30,
                exclude_timepoints=("starve",),
                by="max_abs",):
    """
    Pick the kinases with the strongest signal in a long activity table.

    Args:
        profile: any long table with kinase, timepoint and `value` columns (per condition or
            per contrast).
        value: quantity ranked (default "z_score").
        n: number of kinases returned (default 30).
        exclude_timepoints: timepoints ignored (default ("starve",)).
        by: "max_abs" (largest |value| anywhere, default), "max" (most positive) or "min"
            (most negative).

    Returns:
        list of kinase names, strongest first.
    """
    data = profile[~profile["timepoint"].astype(str).isin(exclude_timepoints)]
    grouped = data.groupby("kinase", observed=True,)[value]
    if by == "max_abs":
        score = grouped.apply(lambda s: s.abs().max())
    elif by == "max":
        score = grouped.max()
    elif by == "min":
        score = -grouped.min()
    else:
        raise ValueError("by must be 'max_abs', 'max' or 'min'.")
    return list(score.dropna().sort_values(ascending=False).index[:n])


def plot_activity_heatmap(profile,
                          kinases,
                          value="z_score",
                          group_col="condition",
                          groups=None,
                          timepoints=None,
                          sig_col="q_value",
                          sig_threshold=0.05,
                          vmax=None,
                          cluster_rows=True,
                          cmap="RdBu_r",
                          figsize=None,
                          title=None,):
    """
    Heatmap of kinases (rows) x (group, timepoint) blocks (columns), centred at 0.

    One block of columns per condition (or contrast), separated by white lines. Cells with
    `sig_col` < `sig_threshold` get a small black dot.

    Args:
        profile: long table (weighted_kinase_activity_by_condition / differential_kinase_activity).
        kinases: kinases to show (rows).
        value: quantity drawn (default "z_score").
        group_col: column defining the column blocks (default "condition"; "contrast").
        groups: subset / order of the blocks (default: categorical order).
        timepoints: subset / order of timepoints (default: categorical order).
        sig_col: significance column for the dots; None draws none.
        sig_threshold: significance cut-off (default 0.05).
        vmax: colour limit (symmetric); None = 98th percentile of |value| shown.
        cluster_rows: order rows by average-linkage clustering of their values (default True);
            False keeps the order of `kinases`.
        cmap: diverging colormap (default "RdBu_r": red = up / higher, blue = down / lower).
        figsize: figure size; auto if None.
        title: figure title.

    Returns:
        (fig, ax, matrix) — matrix is the kinase x (group, timepoint) DataFrame drawn.
    """
    from scipy.cluster.hierarchy import linkage, leaves_list

    if groups is None:
        groups = list(profile[group_col].cat.categories) if hasattr(profile[group_col], "cat") \
            else list(dict.fromkeys(profile[group_col]))
    if timepoints is None:
        timepoints = list(profile["timepoint"].cat.categories) if hasattr(profile["timepoint"], "cat") \
            else list(dict.fromkeys(profile["timepoint"]))
    data = profile[profile["kinase"].isin(kinases)
                   & profile[group_col].isin(groups)
                   & profile["timepoint"].astype(str).isin([str(t) for t in timepoints])].copy()
    data[group_col] = data[group_col].astype(str)
    data["timepoint"] = data["timepoint"].astype(str)
    cols = [(g, str(t)) for g in groups for t in timepoints
            if ((data[group_col] == g) & (data["timepoint"] == str(t))).any()]
    matrix = data.pivot_table(index="kinase", columns=[group_col, "timepoint"], values=value,).reindex(
        index=[k for k in kinases if k in set(data["kinase"])], columns=pd.MultiIndex.from_tuples(cols),)
    sig = None
    if sig_col is not None:
        sig = data.pivot_table(index="kinase", columns=[group_col, "timepoint"], values=sig_col,).reindex(
            index=matrix.index, columns=matrix.columns,)
    if cluster_rows and len(matrix) > 2:
        order = leaves_list(linkage(matrix.fillna(0).to_numpy(), method="average", metric="euclidean",))
        matrix = matrix.iloc[order]
        sig = sig.iloc[order] if sig is not None else None
    if vmax is None:
        vmax = float(np.nanpercentile(np.abs(matrix.to_numpy()), 98)) if matrix.size else 1.0
    if figsize is None:
        figsize = (0.42 * matrix.shape[1] + 3.0, 0.24 * matrix.shape[0] + 2.0)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax,
                   interpolation="nearest",)
    if sig is not None:
        yy, xx = np.where(sig.to_numpy(dtype=float) < sig_threshold)
        ax.scatter(xx, yy, s=5, color="black", marker="o", linewidths=0,)
    ax.set_yticks(range(matrix.shape[0]))
    ax.set_yticklabels(matrix.index, fontsize=8,)
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_xticklabels([t for _, t in matrix.columns], fontsize=8,)
    blocks = list(dict.fromkeys(g for g, _ in matrix.columns))
    pos = 0
    for g in blocks:
        width = sum(1 for gg, _ in matrix.columns if gg == g)
        ax.text(pos + width / 2 - 0.5, -0.9, g, ha="center", va="bottom", fontsize=9, fontweight="bold",)
        pos += width
        if pos < matrix.shape[1]:
            ax.axvline(pos - 0.5, color="white", lw=3,)
    ax.set_xlabel("timepoint (min)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02,)
    cbar.set_label(value + (f"  (dot = {sig_col} < {sig_threshold})" if sig_col else ""))
    if title:
        ax.set_title(title, pad=22,)
    fig.tight_layout()
    return fig, ax, matrix


def plot_contrast_scatter(diff_long,
                          x_contrast,
                          y_contrast,
                          value="z_score",
                          timepoints=None,
                          threshold=3.0,
                          label_top=6,
                          highlight=None,
                          panel_size=(4.2, 4.0),):
    """
    One panel per timepoint: each kinase placed by two contrasts (e.g. EGFnINS-EGF on x,
    EGFnINS-INS on y). The upper-right quadrant beyond both thresholds is "above both single
    stimuli", the lower-left "below both".

    Args:
        diff_long: output of differential_kinase_activity() holding both contrasts.
        x_contrast: contrast name on the x axis.
        y_contrast: contrast name on the y axis.
        value: quantity plotted (default "z_score").
        timepoints: subset / order of timepoints (default: all, categorical order).
        threshold: dashed guide lines at +/- threshold (default 3).
        label_top: label the n kinases farthest from the origin per panel (default 6).
        highlight: optional list of kinases always labelled and drawn in red.
        panel_size: (width, height) of one panel.

    Returns:
        (fig, axes).
    """
    if timepoints is None:
        timepoints = list(diff_long["timepoint"].cat.categories) if hasattr(diff_long["timepoint"], "cat") \
            else list(dict.fromkeys(diff_long["timepoint"]))
    highlight = list(highlight or [])
    fig, axes = plt.subplots(1, len(timepoints), figsize=(panel_size[0] * len(timepoints), panel_size[1]),
                             squeeze=False,)
    axes = axes[0]
    lim = 0.0
    for ax, tp in zip(axes, timepoints):
        sub = diff_long[diff_long["timepoint"].astype(str) == str(tp)]
        x = sub[sub["contrast"] == x_contrast].set_index("kinase")[value]
        y = sub[sub["contrast"] == y_contrast].set_index("kinase")[value]
        xy = pd.concat([x.rename("x"), y.rename("y")], axis=1,).dropna()
        both_up = (xy["x"] >= threshold) & (xy["y"] >= threshold)
        both_dn = (xy["x"] <= -threshold) & (xy["y"] <= -threshold)
        other = ~(both_up | both_dn)
        ax.scatter(xy.loc[other, "x"], xy.loc[other, "y"], s=10, color="0.6", alpha=0.6,)
        ax.scatter(xy.loc[both_up, "x"], xy.loc[both_up, "y"], s=16, color="tab:red", label="above both",)
        ax.scatter(xy.loc[both_dn, "x"], xy.loc[both_dn, "y"], s=16, color="tab:blue", label="below both",)
        dist = np.sqrt(xy["x"] ** 2 + xy["y"] ** 2).sort_values(ascending=False)
        for k in list(dist.index[:label_top]) + [h for h in highlight if h in xy.index]:
            ax.annotate(k, (xy.loc[k, "x"], xy.loc[k, "y"]), fontsize=7,
                        color="red" if k in highlight else "black",
                        xytext=(2, 2), textcoords="offset points",)
        for h in highlight:
            if h in xy.index:
                ax.scatter(xy.loc[h, "x"], xy.loc[h, "y"], s=30, facecolors="none", edgecolors="red",)
        for v in (threshold, -threshold):
            ax.axvline(v, color="grey", ls=":", lw=0.8,)
            ax.axhline(v, color="grey", ls=":", lw=0.8,)
        ax.axvline(0, color="grey", lw=0.8,)
        ax.axhline(0, color="grey", lw=0.8,)
        lim = max(lim, float(np.nanmax(np.abs(xy.to_numpy()))) if len(xy) else 0.0)
        ax.set_title(f"{tp} min")
        ax.set_xlabel(f"{value}: {x_contrast}")
        ax.grid(alpha=0.2,)
    for ax in axes:
        ax.set_xlim(-lim * 1.08, lim * 1.08)
        ax.set_ylim(-lim * 1.08, lim * 1.08)
    axes[0].set_ylabel(f"{value}: {y_contrast}")
    axes[-1].legend(fontsize=8, loc="lower right",)
    fig.tight_layout()
    return fig, axes


def plot_class_counts(class_table,
                      class_order=None,
                      colors=None,
                      figsize=(7.5, 4.0),
                      title=None,):
    """
    Stacked bars: number of kinases in each co-stimulation class at each timepoint.

    Args:
        class_table: output of co_stimulation_classes().
        class_order: order of the classes in the stack (default: a fixed sensible order, then
            any other class found).
        colors: optional {class: colour}.
        figsize: figure size.
        title: axes title.

    Returns:
        (fig, ax, counts) — counts is the timepoint x class table drawn.
    """
    default = ["above both", "below both", "between", "like EGF", "like INS", "like both"]
    found = list(dict.fromkeys(class_table["class"]))
    order = class_order or [c for c in default if c in found] + [c for c in found if c not in default]
    palette = {"above both": "tab:red", "below both": "tab:blue", "between": "tab:purple",
               "like EGF": "tab:orange", "like INS": "tab:green", "like both": "0.85"}
    palette.update(colors or {})
    counts = (class_table.groupby(["timepoint", "class"], observed=True,).size()
              .unstack(fill_value=0).reindex(columns=order, fill_value=0))
    fig, ax = plt.subplots(figsize=figsize)
    bottom = np.zeros(len(counts))
    x = np.arange(len(counts))
    for c in order:
        ax.bar(x, counts[c].to_numpy(), bottom=bottom, color=palette.get(c, None), label=c, edgecolor="white",)
        bottom += counts[c].to_numpy()
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in counts.index])
    ax.set_xlabel("timepoint (min)")
    ax.set_ylabel("number of kinases")
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left",)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig, ax, counts


def plot_additivity_scatter(profile,
                            combined="EGFnINS",
                            singles=("EGF", "INS"),
                            value="mean_fc_minus_population",
                            timepoints=None,
                            label_top=6,
                            panel_size=(4.0, 4.0),):
    """
    One panel per timepoint: each kinase's co-stimulation activity (y) against the sum of its
    two single-stimulus activities (x). On the diagonal = additive; below it = sub-additive
    (co-stimulation gives less than the sum); above = super-additive. Grey dashed lines: the
    larger and the smaller of the two single responses would lie on y = x only when the other
    single response is 0, so the plot also shows the "max" expectation as a lighter reference.

    Args:
        profile: output of weighted_kinase_activity_by_condition().
        combined: co-stimulation condition (default "EGFnINS").
        singles: the two single conditions (default ("EGF", "INS")).
        value: profile quantity (default "mean_fc_minus_population", log2 units).
        timepoints: subset / order (default: stimulation timepoints, starve excluded).
        label_top: label the n kinases farthest from the diagonal per panel.
        panel_size: (width, height) of one panel.

    Returns:
        (fig, axes, table) — table holds kinase, timepoint, sum_singles, combined, deviation
        (combined - sum), slope (least squares through the origin, per timepoint).
    """
    if timepoints is None:
        cats = list(profile["timepoint"].cat.categories) if hasattr(profile["timepoint"], "cat") \
            else list(dict.fromkeys(profile["timepoint"]))
        timepoints = [t for t in cats if str(t) != "starve"]
    wide = profile.pivot_table(index=["kinase", "timepoint"], columns="condition", values=value,
                               observed=True,).reset_index()
    wide["timepoint"] = wide["timepoint"].astype(str)
    fig, axes = plt.subplots(1, len(timepoints), figsize=(panel_size[0] * len(timepoints), panel_size[1]),
                             squeeze=False,)
    axes = axes[0]
    rows = []
    for ax, tp in zip(axes, timepoints):
        sub = wide[wide["timepoint"] == str(tp)].dropna(subset=[combined, *singles])
        x = sub[singles[0]] + sub[singles[1]]
        y = sub[combined]
        slope = float((x * y).sum() / (x ** 2).sum()) if (x ** 2).sum() > 0 else np.nan
        ax.scatter(x, y, s=10, alpha=0.6, color="tab:gray",)
        lim = float(np.nanmax(np.abs(np.r_[x.to_numpy(), y.to_numpy()]))) * 1.08 if len(sub) else 1.0
        grid = np.linspace(-lim, lim, 2)
        ax.plot(grid, grid, color="black", lw=1, label="additive (y = x)",)
        ax.plot(grid, slope * grid, color="tab:red", lw=1.2, label=f"fit slope {slope:.2f}",)
        dev = (y - x)
        for i in dev.abs().sort_values(ascending=False).index[:label_top]:
            ax.annotate(sub.loc[i, "kinase"], (x[i], y[i]), fontsize=7, xytext=(2, 2), textcoords="offset points",)
        ax.axhline(0, color="grey", lw=0.6,)
        ax.axvline(0, color="grey", lw=0.6,)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"{tp} min")
        ax.set_xlabel(f"{singles[0]} + {singles[1]}")
        ax.legend(fontsize=7, loc="upper left",)
        ax.grid(alpha=0.2,)
        rows.append(pd.DataFrame({"kinase": sub["kinase"].to_numpy(), "timepoint": str(tp),
                                  "sum_singles": x.to_numpy(), "combined": y.to_numpy(),
                                  "deviation": dev.to_numpy(), "slope": slope,}))
    axes[0].set_ylabel(f"{combined}  ({value})")
    fig.tight_layout()
    return fig, axes, pd.concat(rows, ignore_index=True,)


def plot_plex_replicates(per_plex,
                         kinases,
                         contrast,
                         summary=None,
                         ncols=3,
                         panel_size=(4.0, 3.2),):
    """
    One panel per kinase: the per-plex kinase scores of one contrast across timepoints (one
    thin line per plex) and their mean (thick line). Four lines that agree = a reproducible
    difference; lines that cross 0 in different directions = plex-to-plex noise.

    Args:
        per_plex: second output of plex_level_kinase_test().
        kinases: kinases to draw.
        contrast: contrast name to draw.
        summary: optional first output of plex_level_kinase_test(); when given, timepoints with
            q_value < 0.05 are marked with a star above the mean line.
        ncols: panels per row.
        panel_size: (width, height) of one panel.

    Returns:
        (fig, axes).
    """
    data = per_plex[per_plex["contrast"] == contrast]
    timepoints = list(data["timepoint"].cat.categories) if hasattr(data["timepoint"], "cat") \
        else list(dict.fromkeys(data["timepoint"]))
    x = np.arange(len(timepoints))
    nrows = int(np.ceil(len(kinases) / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, len(kinases)),
                             figsize=(panel_size[0] * min(ncols, len(kinases)), panel_size[1] * nrows),
                             squeeze=False,)
    axes = axes.ravel()
    for ax, kinase in zip(axes, kinases):
        sub = data[data["kinase"] == kinase]
        wide = sub.pivot_table(index="timepoint", columns="replicate", values="score",
                               observed=False,).reindex(timepoints)
        for rep in wide.columns:
            ax.plot(x, wide[rep].to_numpy(dtype=float), "-o", lw=0.8, ms=3, alpha=0.7, label=rep,)
        mean = wide.mean(axis=1).to_numpy(dtype=float)
        ax.plot(x, mean, "-", color="black", lw=2.2, label="mean",)
        if summary is not None:
            s = summary[(summary["contrast"] == contrast) & (summary["kinase"] == kinase)].set_index("timepoint")
            q = s["q_value"].reindex(timepoints).to_numpy(dtype=float)
            top = np.nanmax(wide.to_numpy(dtype=float)) if wide.notna().any().any() else 0.0
            for xi, qi in zip(x, q):
                if qi < 0.05:
                    ax.text(xi, top, "*", ha="center", va="bottom", fontsize=13,)
        ax.axhline(0, color="grey", ls="--", lw=1,)
        ax.set_xticks(x)
        ax.set_xticklabels(timepoints)
        ax.set_title(kinase)
        ax.grid(alpha=0.3,)
    for ax in axes[len(kinases):]:
        ax.set_visible(False)
    axes[0].set_ylabel(f"{contrast}: substrate mean - all-site mean (log2)")
    axes[min(len(kinases), len(axes)) - 1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left",)
    fig.tight_layout()
    return fig, axes


def kinase_weight_similarity(weights,
                             kinases,):
    """
    Cosine similarity between the substrate-weight columns of kinases.

    Two kinases with similarity ~1 put their weight on the same sites, so their KSEA scores
    are near-copies of each other and count as ONE signal, not two (e.g. the basophilic
    AKT / P70S6K / P90RSK / PKA / SGK group, or ERK1 / ERK2 / CDKs).

    Args:
        weights: DataFrame, sites x kinases.
        kinases: kinases to compare (columns of `weights`).

    Returns:
        DataFrame kinases x kinases of cosine similarities (0 = no shared weighted site,
        1 = identical weighting).
    """
    w = weights[[k for k in kinases if k in weights.columns]].to_numpy(dtype=float)
    norm_ = np.sqrt((w ** 2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = (w.T @ w) / np.outer(norm_, norm_)
    names = [k for k in kinases if k in weights.columns]
    return pd.DataFrame(sim, index=names, columns=names)


def plot_peak_crosstab(response_table,
                       condition_a,
                       condition_b,
                       kinases=None,
                       timepoints=None,
                       figsize=(4.6, 4.0),):
    """
    Cross-tabulate the activity-peak timepoint of kinases in two conditions.

    Counts on the diagonal = the kinase peaks at the same time in both conditions; above /
    below = it peaks later / earlier in condition_b.

    Args:
        response_table: output of condition_response_table().
        condition_a: condition on the rows.
        condition_b: condition on the columns.
        kinases: optional subset (e.g. kinases that respond in both conditions).
        timepoints: order of the timepoints (default: numeric order of what is present).
        figsize: figure size.

    Returns:
        (fig, ax, table) — table is the timepoint x timepoint count matrix.
    """
    data = response_table if kinases is None else response_table.loc[response_table.index.intersection(kinases)]
    a = data[f"peak_tp_{condition_a}"].astype(str)
    b = data[f"peak_tp_{condition_b}"].astype(str)
    if timepoints is None:
        present = (set(a) | set(b)) - {"nan"}
        timepoints = sorted(present, key=lambda t: float(t) if t.replace(".", "").isdigit() else 1e9)
    table = pd.crosstab(a, b).reindex(index=timepoints, columns=timepoints, fill_value=0)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(table.to_numpy(), cmap="Greys",)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > table.to_numpy().max() / 2 else "black",)
    ax.set_xticks(range(len(timepoints)))
    ax.set_xticklabels(timepoints)
    ax.set_yticks(range(len(timepoints)))
    ax.set_yticklabels(timepoints)
    ax.set_xlabel(f"peak timepoint in {condition_b} (min)")
    ax.set_ylabel(f"peak timepoint in {condition_a} (min)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="number of kinases",)
    fig.tight_layout()
    return fig, ax, table

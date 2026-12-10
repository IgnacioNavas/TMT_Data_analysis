"""
The value of temporal resolution (step 1.1 of the condition-prediction work, hme1_2 WT).

Used by `notebooks/08_ml/03_value_of_temporal_resolution.ipynb` (and the envelope part by
`02_candidate_classes.ipynb`).

Sections
  1. Envelope statistics: centred condition-vs-condition limma contrasts and the per-timepoint
     intersection-union test "is EGFnINS above (below) BOTH EGF and INS at t?"
  2. Analysis 1 — discoveries vs the timepoints available: all 31 subsets of {2, 5, 10, 15, 90},
     within-site Bonferroni + BH across sites, snapshot recall, divergence timing, saturation
  3. Analysis 2 — does the trajectory help predict one timepoint? Cross-plex fixed-target Ridge /
     XGBoost over input subsets, against the split ceiling
  4. Figures

Nothing here changes a step-1 function; step-1 functions are imported and called as they are.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.condition_prediction import (SPLITS,
                                      TIMEPOINTS,
                                      fit_predict_ridge,
                                      fit_predict_xgb,)

OTHERS = ("EGF", "INS")


# ═════════════════════════════════════════════════════════════════════════════════════════
# 1. Envelope statistics
# ═════════════════════════════════════════════════════════════════════════════════════════

def load_envelope_contrasts(path: Path,
                            sites: Sequence[str],) -> pd.DataFrame:
    """
    Read the limma envelope contrasts and align them on the modelled sites.

    Args:
      path: Output of notebooks/08_ml/envelope_contrasts_limma.R.
      sites: The modelled sites, in model order.

    Returns:
      DataFrame indexed by site, in the order of `sites`; raises if any site is missing.
    """
    table = pd.read_csv(path, sep="\t").set_index("site")
    missing = pd.Index(sites).difference(table.index)
    if len(missing):
        raise ValueError(f"{len(missing)} modelled sites have no envelope contrast")
    return table.loc[list(sites)]


def _label(other: str,
           timepoint: str,) -> str:
    """
    Column stem of one envelope contrast.

    Args:
      other: 'EGF' or 'INS'.
      timepoint: Timepoint label.

    Returns:
      'EGFnINS_vs_{other}_{timepoint}'.
    """
    return f"EGFnINS_vs_{other}_{timepoint}"


def envelope_differences(contrasts: pd.DataFrame,
                         center: bool = True,) -> Dict[str, pd.DataFrame]:
    """
    Centred contrast estimates, their SE, df and t, per (other condition, timepoint).

    Centring subtracts, per contrast, the median logFC over the given sites (the modelled set):
    under the assumption that most sites are not emergent at any timepoint, the median is the
    typical per-channel offset (loading or a genuine global change — the data cannot tell).

    Args:
      contrasts: load_envelope_contrasts output.
      center: Subtract the per-contrast median.

    Returns:
      Dict with 'diff', 'se', 'df', 't' (each DataFrame sites x MultiIndex (other, timepoint))
      and 'offset' (Series of the subtracted medians; zeros when center=False).
    """
    keys = [(o, t) for t in TIMEPOINTS for o in OTHERS]
    columns = pd.MultiIndex.from_tuples(keys, names=["other", "timepoint"])
    diff = pd.DataFrame({k: contrasts[f"{_label(*k)}_logFC"] for k in keys})
    se = pd.DataFrame({k: contrasts[f"{_label(*k)}_SE"] for k in keys})
    dof = pd.DataFrame({k: contrasts[f"{_label(*k)}_df"] for k in keys})
    diff.columns = se.columns = dof.columns = columns
    offset = diff.median() if center else pd.Series(0.0, index=columns)
    diff = diff - offset
    return {"diff": diff, "se": se, "df": dof, "t": diff / se, "offset": offset}


def envelope_pvalues(diffs: Dict[str, pd.DataFrame],
                     min_delta: float = 0.0,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Intersection-union test per site and timepoint: outside the envelope upward / downward.

    Upward at t means EGFnINS > EGF AND EGFnINS > INS. Each condition gets a one-sided p from its
    centred t and df.total; the site is outside only if BOTH hold, so the test's p-value is the
    larger of the two (the IUT: rejecting an intersection-of-alternatives needs every component
    rejected, and the max p is exactly that). Downward is the mirror image. With min_delta > 0 the
    p-value is set to 1 wherever the smaller of the two differences, in the tested direction,
    is below min_delta.

    Args:
      diffs: envelope_differences output.
      min_delta: Minimum centred difference (log2) required in the tested direction.

    Returns:
      Tuple (p_up, p_down), DataFrames sites x timepoints.
    """
    p_up, p_down = {}, {}
    for timepoint in TIMEPOINTS:
        t_e, t_i = diffs["t"][("EGF", timepoint)], diffs["t"][("INS", timepoint)]
        d_e, d_i = diffs["diff"][("EGF", timepoint)], diffs["diff"][("INS", timepoint)]
        df_e, df_i = diffs["df"][("EGF", timepoint)], diffs["df"][("INS", timepoint)]
        up = np.maximum(stats.t.sf(t_e, df_e), stats.t.sf(t_i, df_i))
        down = np.maximum(stats.t.cdf(t_e, df_e), stats.t.cdf(t_i, df_i))
        if min_delta > 0:
            up = np.where(np.minimum(d_e, d_i) < min_delta, 1.0, up)
            down = np.where(np.minimum(-d_e, -d_i) < min_delta, 1.0, down)
        p_up[timepoint], p_down[timepoint] = up, down
    index = diffs["diff"].index
    return pd.DataFrame(p_up, index=index), pd.DataFrame(p_down, index=index)


def envelope_tests_table(diffs: Dict[str, pd.DataFrame],
                         p_up: pd.DataFrame,
                         p_down: pd.DataFrame,) -> pd.DataFrame:
    """
    Long table site x timepoint of the centred differences and the IUT p-values.

    Args:
      diffs: envelope_differences output.
      p_up: Upward IUT p-values.
      p_down: Downward IUT p-values.

    Returns:
      DataFrame with site, timepoint, d_EGF, d_INS, se_EGF, se_INS, p_up, p_down.
    """
    rows = []
    for timepoint in TIMEPOINTS:
        block = pd.DataFrame({"site": p_up.index, "timepoint": timepoint,
                              "d_EGF": diffs["diff"][("EGF", timepoint)].to_numpy(),
                              "d_INS": diffs["diff"][("INS", timepoint)].to_numpy(),
                              "se_EGF": diffs["se"][("EGF", timepoint)].to_numpy(),
                              "se_INS": diffs["se"][("INS", timepoint)].to_numpy(),
                              "p_up": p_up[timepoint].to_numpy(), "p_down": p_down[timepoint].to_numpy()})
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 2. Analysis 1 — discoveries vs timepoints
# ═════════════════════════════════════════════════════════════════════════════════════════

def all_subsets(timepoints: Sequence[str] = TIMEPOINTS,) -> List[tuple]:
    """
    Every non-empty subset of the timepoints, ordered by size then grid order.

    Args:
      timepoints: The grid.

    Returns:
      List of tuples (31 for five timepoints).
    """
    return [s for k in range(1, len(timepoints) + 1) for s in combinations(timepoints, k)]


def subset_site_pvalues(p_up: pd.DataFrame,
                        p_down: pd.DataFrame,
                        subset: Sequence[str],) -> tuple[pd.Series, pd.Series]:
    """
    One p-value per site for a set of timepoints: Bonferroni within the site, then the direction.

    p_site(S) = min(1, 2 |S| min over t in S and over up / down of p(t)). Every extra timepoint is
    one more chance to cross a threshold by noise; the factor 2|S| charges for it, so subsets of
    different sizes are compared fairly.

    Args:
      p_up: Upward IUT p-values (sites x timepoints).
      p_down: Downward IUT p-values.
      subset: Timepoints available.

    Returns:
      Tuple (p_site, direction): Series of p-values and of 'up' / 'down' (the direction of the
      smallest p).
    """
    up = p_up[list(subset)].min(axis=1)
    down = p_down[list(subset)].min(axis=1)
    p = np.minimum(1.0, 2 * len(subset) * np.minimum(up, down))
    return pd.Series(p, index=p_up.index), pd.Series(np.where(up <= down, "up", "down"), index=p_up.index)


def bh(p: pd.Series,) -> pd.Series:
    """
    Benjamini-Hochberg FDR across sites.

    Args:
      p: p-values.

    Returns:
      Series of adjusted values, same index.
    """
    return pd.Series(stats.false_discovery_control(p.to_numpy()), index=p.index)


def subset_discoveries(p_up: pd.DataFrame,
                       p_down: pd.DataFrame,
                       fdr_cut: float = 0.1,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Emergent-site counts for all 31 timepoint subsets.

    Args:
      p_up: Upward IUT p-values.
      p_down: Downward IUT p-values.
      fdr_cut: BH threshold across sites.

    Returns:
      Tuple (table, calls): table has subset ('2+5+...'), k, n_emergent, n_up, n_down;
      calls is a boolean DataFrame sites x subsets (emergent or not).
    """
    rows, calls = [], {}
    for subset in all_subsets():
        p, direction = subset_site_pvalues(p_up,
                                           p_down,
                                           subset,)
        hit = bh(p) < fdr_cut
        name = "+".join(subset)
        calls[name] = hit
        rows.append({"subset": name, "k": len(subset), "n_emergent": int(hit.sum()),
                     "n_up": int((hit & (direction == "up")).sum()),
                     "n_down": int((hit & (direction == "down")).sum())})
    return pd.DataFrame(rows), pd.DataFrame(calls)


def nominal_excess(p_up: pd.DataFrame,
                   p_down: pd.DataFrame,
                   alpha: float = 0.001,) -> pd.DataFrame:
    """
    Descriptive layer for a near-empty FDR result: sites below a nominal p, minus chance.

    For every subset, the number of sites with p_site(S) < alpha (the within-site Bonferroni
    p-value of subset_site_pvalues) against the alpha * N expected if no site were emergent.
    The excess is a count of sites beyond chance, not a list: it says how much signal each
    subset carries even when BH calls almost nothing.

    Args:
      p_up: Upward IUT p-values.
      p_down: Downward IUT p-values.
      alpha: Nominal threshold.

    Returns:
      DataFrame with subset, k, n_below, expected, excess.
    """
    rows = []
    n = len(p_up)
    for subset in all_subsets():
        p, _ = subset_site_pvalues(p_up,
                                   p_down,
                                   subset,)
        below = int((p < alpha).sum())
        rows.append({"subset": "+".join(subset), "k": len(subset), "n_below": below,
                     "expected": alpha * n, "excess": below - alpha * n})
    return pd.DataFrame(rows)


def per_k_summary(table: pd.DataFrame,) -> pd.DataFrame:
    """
    Best, mean and worst subset per subset size k.

    Args:
      table: subset_discoveries table.

    Returns:
      DataFrame indexed by k with best, best_subset, mean, worst, worst_subset.
    """
    rows = []
    for k, block in table.groupby("k"):
        best = block.loc[block["n_emergent"].idxmax()]
        worst = block.loc[block["n_emergent"].idxmin()]
        rows.append({"k": k, "best": best["n_emergent"], "best_subset": best["subset"],
                     "mean": block["n_emergent"].mean(), "worst": worst["n_emergent"],
                     "worst_subset": worst["subset"]})
    return pd.DataFrame(rows).set_index("k")


def snapshot_recall(calls: pd.DataFrame,) -> tuple[pd.DataFrame, float]:
    """
    Fraction of full-grid emergent sites each single timepoint detects.

    Args:
      calls: subset_discoveries calls.

    Returns:
      Tuple (table, snapshot_invisible): table per timepoint with n_detected, n_full_grid,
      recall (and n_detected_total = all sites it calls); snapshot_invisible = 1 - best recall.
    """
    full = calls["+".join(TIMEPOINTS)]
    rows = []
    for timepoint in TIMEPOINTS:
        hit = calls[timepoint]
        rows.append({"timepoint": timepoint, "n_detected_total": int(hit.sum()),
                     "n_detected_of_full_grid": int((hit & full).sum()), "n_full_grid": int(full.sum()),
                     "recall": float((hit & full).sum() / max(full.sum(), 1))})
    table = pd.DataFrame(rows)
    return table, 1.0 - table["recall"].max()


def saturation_k(summary: pd.DataFrame,
                 fraction: float = 0.9,) -> tuple[int, str]:
    """
    Smallest subset size whose best subset recovers >= fraction of the full-grid count.

    Args:
      summary: per_k_summary output.
      fraction: Required fraction.

    Returns:
      Tuple (k, best subset name).
    """
    full = summary["best"].iloc[-1]
    for k, row in summary.iterrows():
        if row["best"] >= fraction * full:
            return int(k), row["best_subset"]
    return int(summary.index[-1]), summary["best_subset"].iloc[-1]


def divergence_timing(p_up: pd.DataFrame,
                      p_down: pd.DataFrame,
                      emergent: pd.Series,
                      fdr_cut: float = 0.1,) -> tuple[pd.DataFrame, pd.Series]:
    """
    At which timepoints each full-grid emergent site is outside the envelope.

    Timepoint t counts for a site when its own p(t), Bonferroni-charged as in the full-grid test
    (x 2·5), is at or below the full-grid BH threshold — i.e. that timepoint alone would have made
    the site significant at the grid-wide cut-off.

    Args:
      p_up: Upward IUT p-values.
      p_down: Downward IUT p-values.
      emergent: Boolean Series, full-grid emergent sites.
      fdr_cut: BH threshold used for the full grid.

    Returns:
      Tuple (outside, combinations): outside = boolean DataFrame (emergent sites x timepoints);
      combinations = counts of each combination of outside timepoints, most common first.
    """
    p, _ = subset_site_pvalues(p_up,
                               p_down,
                               TIMEPOINTS,)
    fdr = bh(p)
    threshold = p[fdr < fdr_cut].max() if (fdr < fdr_cut).any() else 0.0
    local = np.minimum(p_up, p_down) * 2 * len(TIMEPOINTS)
    outside = (local <= threshold).loc[emergent[emergent].index]
    combos = outside.apply(lambda r: "+".join(t for t in TIMEPOINTS if r[t]) or "(none alone)", axis=1)
    return outside, combos.value_counts()


def minimal_detecting_k(calls: pd.DataFrame,) -> pd.Series:
    """
    For each site, the smallest subset size that detects it (NaN if none does).

    Args:
      calls: subset_discoveries calls.

    Returns:
      Series indexed by site.
    """
    k_of = {name: len(name.split("+")) for name in calls.columns}
    out = pd.Series(np.nan, index=calls.index)
    for name in sorted(calls.columns, key=lambda n: k_of[n]):
        new = calls[name] & out.isna()
        out[new] = k_of[name]
    return out


def run_settings_grid(contrasts: pd.DataFrame,
                      fdr_cuts: Sequence[float] = (0.05, 0.1),
                      min_deltas: Sequence[float] = (0.0, 0.3),
                      centers: Sequence[bool] = (True, False),) -> tuple[pd.DataFrame, dict]:
    """
    Analysis 1 under every combination of FDR cut, minimum effect and centring.

    Args:
      contrasts: load_envelope_contrasts output.
      fdr_cuts: BH thresholds.
      min_deltas: Minimum centred differences.
      centers: Centring on / off.

    Returns:
      Tuple (long table of subset_discoveries with the setting columns, dict setting ->
      {'table', 'calls', 'p_up', 'p_down', 'diffs'}).
    """
    results, tables = {}, []
    for center in centers:
        diffs = envelope_differences(contrasts,
                                     center=center,)
        for min_delta in min_deltas:
            p_up, p_down = envelope_pvalues(diffs,
                                            min_delta=min_delta,)
            for fdr_cut in fdr_cuts:
                table, calls = subset_discoveries(p_up,
                                                  p_down,
                                                  fdr_cut=fdr_cut,)
                key = (fdr_cut, min_delta, center)
                results[key] = {"table": table, "calls": calls, "p_up": p_up, "p_down": p_down, "diffs": diffs}
                tables.append(table.assign(FDR_CUT=fdr_cut, MIN_DELTA=min_delta, CENTER_CONTRASTS=center))
    return pd.concat(tables, ignore_index=True), results


# ═════════════════════════════════════════════════════════════════════════════════════════
# 3. Analysis 2 — fixed-target, cross-plex
# ═════════════════════════════════════════════════════════════════════════════════════════

def cross_plex_splits() -> List[tuple]:
    """
    The six directed splits: each pairing of the four plexes, in both directions.

    Args:
      None.

    Returns:
      List of (name, input_plexes, target_plexes), e.g. ('12->34', ('r1','r2'), ('r3','r4')).
    """
    out = []
    for half_a, half_b in SPLITS:
        for h_in, h_out in ((half_a, half_b), (half_b, half_a)):
            name = f"{''.join(r[1] for r in h_in)}->{''.join(r[1] for r in h_out)}"
            out.append((name, h_in, h_out))
    return out


def half_mean(rep_fc: Dict[str, pd.DataFrame],
              plexes: Sequence[str],) -> pd.DataFrame:
    """
    Mean of the plex-level fold changes over a set of plexes (a missing plex is skipped).

    Args:
      rep_fc: replicate_fold_changes output (replicate -> sites x timepoints).
      plexes: Plexes to average.

    Returns:
      DataFrame sites x timepoints.
    """
    stacked = np.stack([rep_fc[r].to_numpy() for r in plexes])
    with np.errstate(all="ignore"):
        mean = np.nanmean(stacked, axis=0)
    return pd.DataFrame(mean, index=rep_fc[plexes[0]].index, columns=rep_fc[plexes[0]].columns)


def fixed_target_r2(rep_fc: Dict[str, Dict[str, pd.DataFrame]],
                    groups: np.ndarray,
                    folds: np.ndarray,
                    subsets: Optional[Sequence[tuple]] = None,
                    xgb_sets: bool = True,
                    seed: int = 42,
                    verbose: bool = True,) -> pd.DataFrame:
    """
    Out-of-fold R² for predicting EGFnINS at one timepoint from EGF / INS at a set of timepoints,
    with inputs and target taken from DIFFERENT plexes.

    For each of the six directed splits, inputs = half-mean EGF and INS plex-level FC over the
    input plexes, target = half-mean EGFnINS FC over the other two plexes; the two sides share no
    starve channel. Ridge (fit_predict_ridge: scaler + nested grouped alpha search) for every
    target timepoint x input subset; XGBoost (fit_predict_xgb with max_depth fixed at 3) for the
    snapshot {t}, the full grid and the full grid minus t. Sites with a NaN input or target in a
    split are left out of that split. Outer folds are the step-1 grouped folds.

    Args:
      rep_fc: {condition: replicate_fold_changes(...)} for EGF, INS and EGFnINS (same site order).
      groups: Protein group per site (step-1 order).
      folds: Step-1 outer fold per site.
      subsets: Input subsets (default: all 31).
      xgb_sets: Also run the three XGBoost input sets.
      seed: Seed for XGBoost / inner splits.
      verbose: Print progress per split.

    Returns:
      DataFrame with split, target, subset, k, contains_target, model, r2, n_sites.
    """
    subsets = all_subsets() if subsets is None else subsets
    rows = []
    for name, h_in, h_out in cross_plex_splits():
        x_egf = half_mean(rep_fc["EGF"], h_in)
        x_ins = half_mean(rep_fc["INS"], h_in)
        y_all = half_mean(rep_fc["EGFnINS"], h_out)
        ok = x_egf.notna().all(axis=1) & x_ins.notna().all(axis=1) & y_all.notna().all(axis=1)
        ok = ok.to_numpy()
        g, f = groups[ok], folds[ok]
        for target in TIMEPOINTS:
            y = y_all[target].to_numpy()[ok]
            sst = np.sum((y - y.mean()) ** 2)
            plans = [("Ridge", s) for s in subsets]
            if xgb_sets:
                full = tuple(TIMEPOINTS)
                plans += [("XGBoost", (target,)), ("XGBoost", full),
                          ("XGBoost", tuple(t for t in TIMEPOINTS if t != target))]
            for model, subset in plans:
                X = np.column_stack([x_egf[list(subset)].to_numpy()[ok], x_ins[list(subset)].to_numpy()[ok]])
                pred = np.full(len(y), np.nan)
                for k in np.unique(f):
                    tr, te = f != k, f == k
                    if model == "Ridge":
                        p, _ = fit_predict_ridge(X[tr],
                                                 y[tr, None],
                                                 g[tr],
                                                 X[te],)
                    else:
                        p, _ = fit_predict_xgb(X[tr],
                                               y[tr, None],
                                               g[tr],
                                               X[te],
                                               seed=seed,
                                               depths=(3,),)
                    pred[te] = np.ravel(p)
                rows.append({"split": name, "target": target, "subset": "+".join(subset), "k": len(subset),
                             "contains_target": target in subset, "model": model,
                             "r2": float(1 - np.sum((y - pred) ** 2) / sst), "n_sites": int(ok.sum())})
        if verbose:
            print(f"  split {name}: {int(ok.sum())} sites")
    return pd.DataFrame(rows)


def split_ceilings(noise_ceiling_table: pd.DataFrame,) -> pd.DataFrame:
    """
    Split ceiling R² per target timepoint and split: the half-vs-half correlation r_half.

    The target in Analysis 2 is a 2-plex half-mean, not the 4-plex mean, so its reliability is the
    correlation between two independent 2-plex half-means — r_half itself, without the
    Spearman-Brown step-up used for the 4-plex ceiling in step 1.

    Args:
      noise_ceiling_table: Step-1 noise_ceiling.tsv (split, timepoint, r_half, ...).

    Returns:
      DataFrame split (directed name) x target timepoint -> ceiling, plus the mean per target.
    """
    base = noise_ceiling_table[noise_ceiling_table["timepoint"] != "pooled"]
    rows = []
    for name, h_in, h_out in cross_plex_splits():
        pairing = sorted([''.join(r[1] for r in h_in), ''.join(r[1] for r in h_out)])
        key = f"{pairing[0]}|{pairing[1]}"
        for _, r in base[base["split"] == key].iterrows():
            rows.append({"split": name, "target": str(r["timepoint"]), "ceiling": float(r["r_half"])})
    return pd.DataFrame(rows)


def context_gain(r2: pd.DataFrame,
                 ceilings: pd.DataFrame,) -> pd.DataFrame:
    """
    Temporal-context gain and interpolation per target timepoint and model.

    gain = R²(full) - R²(snapshot {t}); headroom_fraction = gain / (ceiling - R²(snapshot));
    interpolation_gap = R²(full minus t) - R²(snapshot {t}). Computed per split, then mean / SD.

    Args:
      r2: fixed_target_r2 output.
      ceilings: split_ceilings output.

    Returns:
      DataFrame per (model, target) with mean and SD of r2_snapshot, r2_full, r2_full_minus_t,
      gain, headroom_fraction, interpolation_gap, ceiling.
    """
    full = "+".join(TIMEPOINTS)
    rows = []
    for (model, target, split), block in r2.groupby(["model", "target", "split"]):
        by = block.set_index("subset")["r2"]
        minus = "+".join(t for t in TIMEPOINTS if t != target)
        if target not in by or full not in by:
            continue
        ceiling = ceilings[(ceilings["split"] == split) & (ceilings["target"] == target)]["ceiling"].iloc[0]
        snap, whole = by[target], by[full]
        rows.append({"model": model, "target": target, "split": split, "r2_snapshot": snap, "r2_full": whole,
                     "r2_full_minus_t": by.get(minus, np.nan), "ceiling": ceiling, "gain": whole - snap,
                     "headroom_fraction": (whole - snap) / (ceiling - snap) if ceiling > snap else np.nan,
                     "interpolation_gap": by.get(minus, np.nan) - snap})
    per_split = pd.DataFrame(rows).drop(columns="split")
    agg = per_split.groupby(["model", "target"], sort=False).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


# ═════════════════════════════════════════════════════════════════════════════════════════
# 4. Figures
# ═════════════════════════════════════════════════════════════════════════════════════════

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


def plot_discoveries_vs_k(summary: pd.DataFrame,
                          title: str = "",
                          ax=None,
                          path: Optional[Path] = None,):
    """
    Figure 1: emergent sites vs number of timepoints (best / mean / worst subset).

    Args:
      summary: per_k_summary output.
      title: Panel title.
      ax: Optional axes (for the sensitivity grid).
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.3))
    k = summary.index.to_numpy()
    ax.fill_between(k, summary["worst"], summary["best"], color="#93c5fd", alpha=0.4, label="worst-best subset")
    ax.plot(k, summary["best"], marker="o", color="#1d4ed8", label="best subset")
    ax.plot(k, summary["mean"], marker="s", ls="--", color="#2563eb", label="mean subset")
    ax.plot(k, summary["worst"], marker="v", ls=":", color="#60a5fa", label="worst subset")
    for kk, row in summary.iterrows():
        ax.annotate("{" + row["best_subset"].replace("+", ",") + "}", (kk, row["best"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7)
    ax.set_xticks(k)
    ax.set_xlabel("number of timepoints available (k)")
    ax.set_ylabel("emergent sites")
    ax.set_title(title or "Emergent sites vs temporal resolution")
    ax.legend(fontsize=7, loc="lower right")
    fig = fig or ax.figure
    _save(fig, path)
    return fig


def plot_all_subsets(table: pd.DataFrame,
                     path: Optional[Path] = None,):
    """
    Figure 2: all 31 subsets ranked, coloured by size.

    Args:
      table: subset_discoveries table.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    ranked = table.sort_values("n_emergent", ascending=False)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, 5))
    fig, ax = plt.subplots(figsize=(13, 4.3))
    ax.bar(range(len(ranked)), ranked["n_emergent"], color=[colors[k - 1] for k in ranked["k"]])
    ax.set_xticks(range(len(ranked)), ["{" + s.replace("+", ",") + "}" for s in ranked["subset"]], rotation=75,
                  fontsize=7)
    for k in range(1, 6):
        ax.bar(0, 0, color=colors[k - 1], label=f"k = {k}")
    ax.set_ylabel("emergent sites")
    ax.legend(fontsize=8)
    ax.set_title("All 31 timepoint subsets, ranked")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_snapshot_recall(recall: pd.DataFrame,
                         path: Optional[Path] = None,):
    """
    Figure 3: fraction of full-grid emergent sites found at each single timepoint.

    Args:
      recall: snapshot_recall table.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(len(recall)), 100 * recall["recall"], color="#2563eb")
    for i, row in recall.reset_index(drop=True).iterrows():
        ax.text(i, 100 * row["recall"] + 1.5, f"{100 * row['recall']:.0f}%\n({row['n_detected_of_full_grid']})",
                ha="center", fontsize=8)
    ax.axhline(100, color="black", ls="--", lw=1)
    ax.set_xticks(range(len(recall)), [f"{t} min" for t in recall["timepoint"]])
    ax.set_ylabel("% of full-grid emergent sites detected")
    ax.set_ylim(0, 112)
    ax.set_title("Snapshot recall")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_divergence_timing(outside: pd.DataFrame,
                           combos: pd.Series,
                           top: int = 15,
                           path: Optional[Path] = None,):
    """
    Figure 4: per-timepoint counts and an UpSet-style view of the combinations.

    Args:
      outside: divergence_timing outside matrix.
      combos: divergence_timing combination counts.
      top: Number of combinations shown.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 3], height_ratios=[3, 1.4], hspace=0.05, wspace=0.25)
    ax_bar = fig.add_subplot(grid[:, 0])
    counts = outside.sum()
    ax_bar.barh(range(len(TIMEPOINTS)), counts.to_numpy(), color="#2563eb")
    ax_bar.set_yticks(range(len(TIMEPOINTS)), [f"{t} min" for t in TIMEPOINTS])
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("emergent sites outside at t")
    ax_top = fig.add_subplot(grid[0, 1])
    ax_dot = fig.add_subplot(grid[1, 1], sharex=ax_top)
    shown = combos.head(top)
    ax_top.bar(range(len(shown)), shown.to_numpy(), color="#1f2937")
    for i, v in enumerate(shown.to_numpy()):
        ax_top.text(i, v, str(v), ha="center", va="bottom", fontsize=7)
    ax_top.set_ylabel("sites")
    ax_top.tick_params(labelbottom=False)
    for i, combo in enumerate(shown.index):
        members = combo.split("+")
        ys = [j for j, t in enumerate(TIMEPOINTS) if t in members]
        ax_dot.scatter([i] * len(TIMEPOINTS), range(len(TIMEPOINTS)), color="#e5e7eb", s=30)
        if ys:
            ax_dot.scatter([i] * len(ys), ys, color="#1f2937", s=30)
            ax_dot.plot([i, i], [min(ys), max(ys)], color="#1f2937", lw=1.5)
    ax_dot.set_yticks(range(len(TIMEPOINTS)), [f"{t}" for t in TIMEPOINTS])
    ax_dot.invert_yaxis()
    ax_dot.set_xticks([])
    fig.suptitle("Where full-grid emergent sites leave the envelope")
    _save(fig, path)
    return fig


def plot_envelope_examples(sites: Sequence[str],
                           profiles: pd.DataFrame,
                           rep_fc: Dict[str, Dict[str, pd.DataFrame]],
                           labels: Optional[pd.Series] = None,
                           title: str = "",
                           path: Optional[Path] = None,):
    """
    Figure 5: EGF, INS and EGFnINS profiles with plex-level points for selected sites.

    Args:
      sites: Sites to show (up to 8 are drawn).
      profiles: DataFrame indexed by site with WT_log2:FC_{cond}_{t} columns.
      rep_fc: {condition: replicate_fold_changes(...)}.
      labels: Optional per-site panel title.
      title: Figure title.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    sites = list(sites)[:8]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.4), sharex=True, squeeze=False)
    x = np.arange(len(TIMEPOINTS) + 1)
    colors = {"EGF": "#2563eb", "INS": "#f59e0b", "EGFnINS": "#111827"}
    for ax, site in zip(axes.ravel(), sites):
        for condition, color in colors.items():
            y = [0.0] + [profiles.loc[site, f"WT_log2:FC_{condition}_{t}"] for t in TIMEPOINTS]
            ax.plot(x, y, marker="o", ms=3, color=color, lw=2 if condition == "EGFnINS" else 1.2, label=condition)
            for rep in rep_fc[condition].values():
                ax.scatter(x[1:], rep.loc[site].to_numpy(), s=6, color=color, alpha=0.35)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(labels.loc[site] if labels is not None else site, fontsize=8)
    for ax in axes.ravel()[len(sites):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xticks(x, ["starve"] + list(TIMEPOINTS))
    axes[0, 0].legend(fontsize=7)
    fig.supylabel("log2 FC vs starve")
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_subset_r2(r2: pd.DataFrame,
                   ceilings: pd.DataFrame,
                   path: Optional[Path] = None,):
    """
    Figure 7: per target timepoint, Ridge R² for all 31 input subsets.

    Args:
      r2: fixed_target_r2 output.
      ceilings: split_ceilings output.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    ridge = r2[r2["model"] == "Ridge"].groupby(["target", "subset", "k", "contains_target"])["r2"].agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, len(TIMEPOINTS), figsize=(18, 4.2), sharey=True)
    full = "+".join(TIMEPOINTS)
    for ax, target in zip(axes, TIMEPOINTS):
        block = ridge[ridge["target"] == target].sort_values("mean")
        x = np.arange(len(block))
        colors = np.where(block["contains_target"], "#2563eb", "#f59e0b")
        ax.bar(x, block["mean"], yerr=block["std"], color=colors, capsize=1.5, error_kw={"lw": 0.6})
        for i, s in enumerate(block["subset"]):
            if s in (target, full):
                ax.bar(i, block["mean"].iloc[i], color="none", edgecolor="black", lw=1.6)
                ax.text(i, block["mean"].iloc[i] + 0.02, "snapshot" if s == target else "full", ha="center",
                        rotation=90, fontsize=7, va="bottom")
        ceil = ceilings[ceilings["target"] == target]["ceiling"].mean()
        ax.axhline(ceil, color="black", ls="--", lw=1)
        ax.set_title(f"target EGFnINS {target} min")
        ax.set_xticks([])
        ax.set_xlabel("31 input subsets, ranked")
    axes[0].set_ylabel("cross-plex OOF R² (Ridge)")
    axes[0].bar(0, 0, color="#2563eb", label="subset contains t")
    axes[0].bar(0, 0, color="#f59e0b", label="subset without t")
    axes[0].plot([], [], color="black", ls="--", label="split ceiling")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_context_gain(gain: pd.DataFrame,
                      path: Optional[Path] = None,):
    """
    Figure 8: temporal-context gain per target timepoint, Ridge and XGBoost.

    Args:
      gain: context_gain output.
      path: Optional PNG path.

    Returns:
      The figure.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    models = list(dict.fromkeys(gain["model"]))
    width = 0.8 / len(models)
    x = np.arange(len(TIMEPOINTS))
    for i, model in enumerate(models):
        block = gain[gain["model"] == model].set_index("target").loc[list(TIMEPOINTS)]
        off = (i - (len(models) - 1) / 2) * width
        axes[0].bar(x + off, block["gain_mean"], width, yerr=block["gain_std"], capsize=3, label=model)
        axes[1].bar(x + off, block["interpolation_gap_mean"], width, yerr=block["interpolation_gap_std"], capsize=3,
                    label=model)
    for ax, title in zip(axes, ("gain = R²(full) − R²(snapshot {t})",
                                "interpolation = R²(full minus t) − R²(snapshot {t})")):
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(x, [f"{t} min" for t in TIMEPOINTS])
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("ΔR² (mean ± SD over 6 splits)")
    fig.tight_layout()
    _save(fig, path)
    return fig

"""
Noise-aware clustering of phosphosite temporal profiles.

WHY THIS MODULE EXISTS
----------------------
The clustering used elsewhere in this project treats a site's `log2:FC` profile as if every
timepoint were measured equally well, and judges the result with silhouette / inertia, which
`notebooks/03_clustering/clustering_method_decision.md` already showed are ~75% reproducible on a
structureless null. On `hme1_diaPASEF` (WT, EGF) that is not a small problem: the per-timepoint
signal-to-noise ratio of the fold change varies **18-fold** across the time course, and the
measurement errors of different timepoints are **correlated** (they share the starve baseline), so
plain Euclidean distance lets the noisiest coordinate dominate the geometry.

This module provides the three things that follow from taking the noise seriously:

1. **A measurement-error model estimated at the replicate level** (`replicate_fold_changes`,
   `decompose_noise`). The fold change is formed *within* a replicate, so the estimate is paired,
   and the variance is split into a global run x timepoint offset (which shifts every site equally
   and therefore cannot blur cluster structure) and the site-specific part (which can).

2. **Representations that use that model** — whitening by the noise covariance
   (`whitening_matrix`, `whiten`), so Euclidean distance in the new coordinates *is* the
   Mahalanobis distance with respect to measurement error, and multivariate empirical-Bayes
   shrinkage (`shrink_profiles`), which pulls poorly measured sites toward the population.

3. **An evaluation that cannot be fooled by noise** (`split_replicate_profiles`,
   `reproducibility_scan`, `prediction_strength`, `matched_null_folds`). Clusterings are scored by
   whether an independent set of replicates of the *same sites* reproduces the same partition, and
   the score is read against a null that has the same signal and noise covariance but no clusters.

Everything here works on a plain (n_sites, n_timepoints) array, so it is independent of the
clustering algorithm. Nothing in this module writes to the DataFrame or changes the existing
pipeline.

THE MODEL
---------
For site i, replicate r, timepoint t, the replicate-level log fold change is

    FC[r, i, t] = signal[i, t] + run[r, t] + noise[r, i, t]

* `signal[i, t]` is what clustering is supposed to recover.
* `run[r, t]` is a per-injection, per-timepoint offset (loading, batch). It is identical for every
  site, so it moves the whole cloud and never separates or merges clusters. Averaging over
  replicates shrinks it; centring the data removes it entirely.
* `noise[r, i, t]` is site-specific measurement error, with covariance `Sigma_1` across timepoints.
  This is the only term that blurs cluster structure. The profile that is clustered is the mean
  over R replicates, so its error covariance is `Sigma_1 / R`.

Conflating the second and third terms — which a per-site SD does, because a run offset looks like
replicate scatter — overstates the noise substantially (on hme1_diaPASEF by a factor of ~2.5).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from src.column_spec import ColumnSpec


# =============================================================================
# 1. The measurement-error model
# =============================================================================
def replicate_fold_changes(df: pd.DataFrame,
                           cell_line: str = "WT",
                           condition: str = "_EGF_",
                           replicates: Sequence[str] = ("r1", "r2", "r3",),
                           reference: str = "starve",
                           data_type: str = "raw:abs",
                           timepoints: Optional[Sequence[str]] = None,
                           complete_only: bool = True,):
    """
    Build per-replicate log2 fold changes, paired within each replicate.

    The pipeline's `log2:FC` is mean_r(log2 x_rt) - mean_r(log2 x_r,starve). When every replicate
    is observed that is algebraically identical to mean_r[ log2 x_rt - log2 x_r,starve ], i.e. to
    the mean of the *within-replicate* fold changes computed here. Forming the difference inside
    the replicate is what makes the noise estimate paired: anything common to a replicate (loading,
    injection-to-injection gain) cancels before the variance is taken.

    Args:
        df: DataFrame following the project naming convention, carrying the per-replicate
            `{cell_line}_{data_type}_{condition}_{timepoint}_{replicate}` columns.
        cell_line: cell-line prefix, e.g. "WT".
        condition: condition token with underscores, e.g. "_EGF_".
        replicates: replicate suffixes to use, in order.
        reference: timepoint the fold change is taken against (the project's baseline is "starve").
        data_type: replicate-level data type to read; "raw:abs" is log2-transformed here (zeros and
            negatives become NaN), "log2:abs" is used as is.
        timepoints: timepoint labels to keep, in the order they should appear. None = every
            timepoint present except `reference` and "full", sorted numerically.
        complete_only: if True, keep only sites observed in every replicate at every timepoint
            *and* at the reference. The noise decomposition needs complete rows; the returned
            `keep` mask says which rows of `df` survived.

    Returns:
        Tuple (fc, times, keep):
            fc: (n_replicates, n_kept_sites, n_timepoints) array of log2 fold changes.
            times: list of timepoint labels matching axis 2.
            keep: boolean mask of length len(df), True for the rows present in `fc`.
    """
    cols = ColumnSpec.select(df,
                             cell_lines=[cell_line],
                             data_type=data_type,
                             conditions=[condition],
                             exclude_full=True,)
    if not cols:
        raise ValueError(f"replicate_fold_changes: no '{data_type}' columns for "
                         f"cell_line={cell_line!r}, condition={condition!r}.")

    def _label(col: str,) -> str:
        """
        Timepoint field of a replicate column name.

        Args:
            col: column name, e.g. 'WT_raw:abs_EGF_15_r2'.

        Returns:
            The timepoint label, e.g. '15'.
        """
        return col.split("_")[3]

    present = []
    for col in cols:
        lab = _label(col,)
        if lab not in present:
            present.append(lab,)

    if timepoints is None:
        stim = [t for t in present if t not in (reference, "full",)]
        timepoints = sorted(stim, key=lambda t: float(t),)
    timepoints = list(timepoints,)

    def _values(tp: str,
                rep: str,) -> np.ndarray:
        """
        log2 intensities of one timepoint x replicate column.

        Args:
            tp: timepoint label.
            rep: replicate suffix, e.g. 'r1'.

        Returns:
            (n_sites,) float array, NaN where the value is missing or non-positive.
        """
        col = f"{cell_line}_{data_type}_{condition.strip('_')}_{tp}_{rep}"
        if col not in df.columns:
            raise KeyError(f"replicate_fold_changes: expected column {col!r} is not in the frame.")
        vals = df[col].to_numpy(dtype=float,)
        if data_type.startswith("raw",):
            vals = np.where(vals > 0, vals, np.nan,)
            vals = np.log2(vals,)
        return vals

    per_rep = []
    for rep in replicates:
        base = _values(reference, rep,)
        per_rep.append(np.stack([_values(tp, rep,) - base for tp in timepoints], axis=1,),)
    fc = np.stack(per_rep, axis=0,)                       # (R, n_sites, T)

    if complete_only:
        keep = ~np.isnan(fc,).any(axis=(0, 2,),)
        fc = fc[:, keep, :]
    else:
        keep = np.ones(fc.shape[1], dtype=bool,)
    return fc, timepoints, keep


def decompose_noise(fc: np.ndarray,
                    remove_run_effect: bool = True,) -> Dict[str, np.ndarray]:
    """
    Split the replicate-level variance into global run offsets, site-specific noise and signal.

    Two-way decomposition of `FC[r, i, t] = signal[i, t] + run[r, t] + noise[r, i, t]`:
    the within-site deviation from the replicate mean is averaged over sites to estimate
    `run[r, t]`, and what is left is the site-specific measurement error. The distinction is the
    whole point of this function — a run offset inflates any per-site replicate SD but shifts every
    site identically, so it cannot separate or merge clusters, whereas site-specific error can.

    The signal covariance is obtained by subtracting the error covariance of the replicate mean
    from the observed between-site covariance (a method-of-moments estimate; it is not guaranteed
    positive semi-definite and is projected onto the PSD cone, which is reported in `signal_clipped`).

    Args:
        fc: (n_replicates, n_sites, n_timepoints) array from `replicate_fold_changes`, complete
            (no NaN).
        remove_run_effect: if False, the run offsets are left in the residual, reproducing the
            naive per-site SD estimate. Use it only to demonstrate the size of the difference.

    Returns:
        dict with
            run_offsets: (n_replicates, n_timepoints) estimated global offsets.
            noise_single: (T, T) site-specific error covariance of ONE replicate.
            noise_mean: (T, T) error covariance of the mean over the replicates given.
            total: (T, T) observed between-site covariance of the mean profiles.
            signal: (T, T) PSD-projected signal covariance (total - noise_mean).
            signal_raw: (T, T) the same before PSD projection.
            snr: (T,) per-timepoint signal variance / noise variance.
            signal_clipped: float, the negative eigenvalue mass removed by the PSD projection.
            n_sites, n_replicates: ints.
    """
    if np.isnan(fc,).any():
        raise ValueError("decompose_noise: `fc` must be complete; call replicate_fold_changes "
                         "with complete_only=True.")
    n_rep, n_sites, n_time = fc.shape
    if n_rep < 2:
        raise ValueError("decompose_noise: at least 2 replicates are needed to estimate noise.")

    mean = fc.mean(axis=0,)                                # (n_sites, T) = the clustered profile
    dev = fc - mean                                        # within-site replicate deviations
    run = dev.mean(axis=1, keepdims=True,)                 # (R, 1, T) global run x timepoint offset
    residual = dev - run if remove_run_effect else dev

    noise_single = np.einsum("rif,rig->fg", residual, residual,) / (n_sites * (n_rep - 1))
    noise_mean = noise_single / n_rep

    centred = mean - mean.mean(axis=0, keepdims=True,)
    total = centred.T @ centred / (n_sites - 1)

    signal_raw = total - noise_mean
    evals, evecs = np.linalg.eigh(signal_raw,)
    clipped = float(-evals[evals < 0].sum(),) if (evals < 0).any() else 0.0
    signal = (evecs * np.clip(evals, 0.0, None,)) @ evecs.T

    with np.errstate(divide="ignore", invalid="ignore",):
        snr = np.diag(signal_raw,) / np.diag(noise_mean,)

    return {"run_offsets": run[:, 0, :],
            "noise_single": noise_single,
            "noise_mean": noise_mean,
            "total": total,
            "signal": signal,
            "signal_raw": signal_raw,
            "snr": snr,
            "signal_clipped": clipped,
            "n_sites": n_sites,
            "n_replicates": n_rep,}


def noise_report(model: Dict[str, np.ndarray],
                 times: Sequence[str],) -> pd.DataFrame:
    """
    Per-timepoint table of the variance decomposition, for reading and for the thesis.

    Args:
        model: the dict returned by `decompose_noise`.
        times: timepoint labels matching the covariance axes.

    Returns:
        pd.DataFrame with one row per timepoint: observed variance of the clustered profile,
        site-specific noise variance of the mean, signal variance, SNR, and the noise SD (the
        measurement error of a single site's plotted value).
    """
    return pd.DataFrame({"timepoint": list(times,),
                         "observed_var": np.diag(model["total"],),
                         "noise_var": np.diag(model["noise_mean"],),
                         "signal_var": np.diag(model["signal_raw"],),
                         "snr": model["snr"],
                         "noise_sd": np.sqrt(np.diag(model["noise_mean"],),),},)


# =============================================================================
# 2. Representations built from the noise model
# =============================================================================
def whitening_matrix(noise_cov: np.ndarray,
                     signal_cov: Optional[np.ndarray] = None,
                     n_components: Optional[int] = None,
                     min_eigenvalue: float = 1.0,) -> np.ndarray:
    """
    Linear map after which Euclidean distance equals Mahalanobis distance w.r.t. measurement error.

    With `W = Sigma_noise^{-1/2}`, the transformed profiles `y = x W` have isotropic unit-variance
    measurement error, so every timepoint contributes to the distance in proportion to how well it
    is *measured*, not to how large it happens to be. A timepoint whose fold changes are pure noise
    stops driving the geometry; correlated errors (here, the shared starve baseline) are decorrelated
    rather than double-counted, which a per-timepoint 1/SD weight cannot do.

    Optionally the map also projects onto the signal-bearing directions. In the whitened basis the
    eigenvalues of the total covariance are in units of "noise variances": a direction with
    eigenvalue 1 is pure noise, and directions above `min_eigenvalue` carry signal. Dropping the
    rest is a denoising step, not a cosmetic one.

    Args:
        noise_cov: (T, T) measurement-error covariance of the *clustered* profile, i.e.
            `decompose_noise(...)["noise_mean"]`.
        signal_cov: (T, T) total or signal covariance used to rank directions. Required when
            `n_components` is given or `min_eigenvalue` is used; pass `model["total"]`.
        n_components: keep exactly this many whitened directions (highest eigenvalue first).
            None = keep every direction whose eigenvalue exceeds `min_eigenvalue`, or all of them
            when `signal_cov` is None.
        min_eigenvalue: eigenvalue cut in noise units (1.0 = the noise level itself).

    Returns:
        (T, q) array `W` with q <= T. Apply it with `whiten(X, W)`.
    """
    evals, evecs = np.linalg.eigh(noise_cov,)
    floor = max(float(evals.max(),) * 1e-8, 1e-12,)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.clip(evals, floor, None,),),) @ evecs.T

    if signal_cov is None:
        return inv_sqrt

    projected = inv_sqrt.T @ signal_cov @ inv_sqrt
    p_evals, p_evecs = np.linalg.eigh(projected,)
    order = np.argsort(p_evals,)[::-1]
    p_evals, p_evecs = p_evals[order], p_evecs[:, order]

    if n_components is None:
        q = int(max(2, (p_evals > min_eigenvalue).sum(),),)
    else:
        q = int(n_components,)
    return inv_sqrt @ p_evecs[:, :q]


def whiten(X: np.ndarray,
           W: np.ndarray,) -> np.ndarray:
    """
    Apply a whitening / projection matrix to a profile matrix.

    Args:
        X: (n_sites, T) profile matrix.
        W: (T, q) matrix from `whitening_matrix`.

    Returns:
        (n_sites, q) transformed profiles.
    """
    return np.asarray(X, dtype=float,) @ W


def shrink_profiles(X: np.ndarray,
                    signal_cov: np.ndarray,
                    noise_cov: np.ndarray,) -> np.ndarray:
    """
    Multivariate empirical-Bayes (Wiener) shrinkage of each profile toward the population mean.

    The posterior mean of the true profile under `x ~ N(mu_true, Sigma_noise)` and
    `mu_true ~ N(mu_pop, Sigma_signal)` is

        x_shrunk = mu_pop + Sigma_signal (Sigma_signal + Sigma_noise)^-1 (x - mu_pop)

    i.e. each *direction* of the profile space is pulled toward the population mean in proportion to
    how much of its variance is noise. Directions that are mostly signal are left almost untouched;
    directions that are mostly noise are almost entirely removed. This is the same idea as limma's
    variance moderation, applied to the profile rather than to the variance, and it is the honest
    alternative to simply clustering the raw values: sites measured badly stop being scattered into
    their own clusters.

    Unlike whitening, shrinkage keeps the original units, so the shrunk profiles can be plotted on
    the same axes as `log2:FC`.

    Args:
        X: (n_sites, T) profile matrix (the clustered `log2:FC`).
        signal_cov: (T, T) signal covariance, e.g. `decompose_noise(...)["signal"]`.
        noise_cov: (T, T) measurement-error covariance of the same profiles.

    Returns:
        (n_sites, T) shrunken profiles, in the units of X.
    """
    X = np.asarray(X, dtype=float,)
    mu = np.nanmean(X, axis=0, keepdims=True,)
    gain = signal_cov @ np.linalg.inv(signal_cov + noise_cov,)
    return mu + (X - mu) @ gain.T


def zscore_profiles(X: np.ndarray,
                    min_sd: float = 1e-8,) -> np.ndarray:
    """
    Standardise every profile to mean 0, SD 1 across its own timepoints (shape without amplitude).

    Included as a comparison representation because it is what the project's `log2:zscore` columns
    hold, and because amplitude-free shape is a defensible target in its own right. Note that it is
    *not* noise-aware: a flat, badly measured site is inflated to unit SD exactly like a real one.

    Args:
        X: (n_sites, T) profile matrix.
        min_sd: SD floor; rows below it are returned as zeros rather than amplified.

    Returns:
        (n_sites, T) standardised profiles.
    """
    X = np.asarray(X, dtype=float,)
    mu = X.mean(axis=1, keepdims=True,)
    sd = X.std(axis=1, ddof=0, keepdims=True,)
    out = np.where(sd > min_sd, (X - mu) / np.where(sd > min_sd, sd, 1.0,), 0.0,)
    return out


def center_timepoint_medians(X: np.ndarray,) -> np.ndarray:
    """
    Subtract each timepoint's median across sites — the sample-loading correction.

    On `hme1_diaPASEF` the starve runs sit ~0.2-0.5 log2 above the stimulated ones in overall
    intensity, so **every** fold change inherits a negative offset: the median site reads
    -0.22 (2 min) to -0.71 (90 min) across all 71087 sites in the table, which no biology explains.
    Left in, that offset makes every cluster mean look like a down-regulation and pushes most sites
    past any amplitude filter for a reason that has nothing to do with EGF.

    It does NOT change a k-means or Gaussian-mixture partition (subtracting a constant vector
    translates every site and every centroid equally — the notebook verifies this on the
    reproducibility scan), so this is a correction for *interpretation* and for anything
    threshold-based, not a way to make clusters agree better.

    ⚠ Median centring assumes most sites do not change in the same direction at a given timepoint.
    That is the standard assumption behind sample-median normalisation and it is the same one
    `notebooks/02_qc/WT_datasets_profile_correlation.ipynb` already makes; it cannot distinguish a
    loading difference from a genuine global change in phosphorylation.

    Args:
        X: (n_sites, T) profile matrix.

    Returns:
        (n_sites, T) profiles with each column's median removed.
    """
    X = np.asarray(X, dtype=float,)
    return X - np.nanmedian(X, axis=0, keepdims=True,)


def build_representation(X: np.ndarray,
                         name: str,
                         model: Dict[str, np.ndarray],
                         n_replicates: int,
                         whitener: Optional[np.ndarray] = None,) -> np.ndarray:
    """
    Produce one of the comparable representations of a profile matrix.

    Args:
        X: (n_sites, T) profile matrix — the mean over whichever replicates the caller used.
        name: "FC" (raw log2 fold change), "zscore" (amplitude-free shape), "whitened"
            (noise-whitened, the noise-aware metric) or "shrunk" (Wiener-shrunk, original units).
            Any of them may carry the prefix "centred_" (e.g. "centred_shrunk"), which applies
            `center_timepoint_medians` first — see that function for why this dataset needs it.
        model: the dict from `decompose_noise`, providing the signal and noise covariances.
        n_replicates: how many replicates `X` was averaged over. The measurement error of the mean
            is `noise_single / n_replicates`, so this scales the shrinkage; it does not change the
            whitened partition (a scalar factor on the metric).
        whitener: precomputed (T, q) matrix for name="whitened". None = built here from
            `model["noise_mean"]` and `model["total"]`.

    Returns:
        (n_sites, q) array ready to be clustered.
    """
    X = np.asarray(X, dtype=float,)
    if name.startswith("centred_",) or name == "centred":
        X = center_timepoint_medians(X,)
        name = name[len("centred_",):] if name != "centred" else "FC"
    if name == "FC":
        return X
    if name == "zscore":
        return zscore_profiles(X,)
    if name == "whitened":
        if whitener is None:
            whitener = whitening_matrix(model["noise_mean"],
                                        signal_cov=model["total"],)
        return whiten(X, whitener,)
    if name == "shrunk":
        return shrink_profiles(X,
                               signal_cov=model["signal"],
                               noise_cov=model["noise_single"] / float(n_replicates,),)
    raise ValueError(f"build_representation: unknown representation {name!r}.")


def gmm_model_selection(X: np.ndarray,
                        k_values: Sequence[int],
                        random_state: int = 0,
                        n_init: int = 5,) -> pd.DataFrame:
    """
    BIC and ICL of a Gaussian mixture across k — the likelihood-based view of "how many clusters".

    BIC scores how well the mixture *describes the density*, and on a continuum it keeps improving
    as components are added, because more components describe a smooth cloud better. ICL (Biernacki
    2000) subtracts the entropy of the assignment probabilities, so it only rewards components that
    the data can actually tell apart:

        ICL = BIC + 2 * sum_i sum_k tau_ik log tau_ik

    A BIC that falls forever while ICL turns over early is the signature of a continuum being
    described rather than groups being found — which is exactly the question this project has to
    answer honestly. Read it alongside the replicate-reproducibility scan, not instead of it.

    Args:
        X: (n_sites, q) feature matrix.
        k_values: numbers of components to score.
        random_state: seed.
        n_init: restarts per fit.

    Returns:
        pd.DataFrame with columns k, bic, icl, entropy, largest_frac.
    """
    rows = []
    for k in k_values:
        est = GaussianMixture(n_components=int(k,),
                              covariance_type="full",
                              n_init=n_init,
                              reg_covar=1e-4,
                              random_state=random_state,).fit(X,)
        tau = est.predict_proba(X,)
        entropy = float(-(tau * np.log(np.clip(tau, 1e-300, None,),)).sum(),)
        bic = float(est.bic(X,),)
        counts = np.bincount(est.predict(X,), minlength=int(k,),)
        rows.append({"k": int(k,),
                     "bic": bic,
                     "icl": bic + 2.0 * entropy,
                     "entropy": entropy,
                     "largest_frac": float(counts.max() / counts.sum(),),},)
    return pd.DataFrame(rows,)


# =============================================================================
# 3. Clustering back-ends (thin wrappers with a common interface)
# =============================================================================
def fit_clustering(X: np.ndarray,
                   algorithm: str,
                   k: int,
                   random_state: int = 0,
                   n_init: int = 10,):
    """
    Fit one clustering and return labels plus centroids, whatever the algorithm.

    A common interface is needed because the evaluation below has to transfer a partition to an
    independent measurement of the same sites, which requires centroids even for algorithms that do
    not produce them natively.

    Args:
        X: (n_sites, q) feature matrix.
        algorithm: "kmeans", "gmm" (full-covariance Gaussian mixture, soft) or "ward"
            (agglomerative, Euclidean).
        k: number of clusters.
        random_state: seed for the stochastic algorithms.
        n_init: restarts for kmeans / gmm.

    Returns:
        Tuple (labels, centroids, model):
            labels: (n_sites,) int array.
            centroids: (k, q) cluster means (for "gmm", the component means).
            model: the fitted estimator, or None for "ward".
    """
    X = np.asarray(X, dtype=float,)
    if algorithm == "kmeans":
        est = KMeans(n_clusters=k,
                     n_init=n_init,
                     random_state=random_state,).fit(X,)
        return est.labels_, est.cluster_centers_, est
    if algorithm == "gmm":
        est = GaussianMixture(n_components=k,
                              covariance_type="full",
                              n_init=max(1, n_init // 5,),
                              reg_covar=1e-4,
                              random_state=random_state,).fit(X,)
        return est.predict(X,), est.means_, est
    if algorithm == "ward":
        labels = AgglomerativeClustering(n_clusters=k,
                                         linkage="ward",).fit_predict(X,)
        centroids = np.vstack([X[labels == c].mean(axis=0,) for c in range(k,)],)
        return labels, centroids, None
    raise ValueError(f"fit_clustering: unknown algorithm {algorithm!r}.")


def assign_to_centroids(X: np.ndarray,
                        centroids: np.ndarray,) -> np.ndarray:
    """
    Nearest-centroid assignment (Euclidean) of a feature matrix.

    Args:
        X: (n_sites, q) feature matrix.
        centroids: (k, q) centroids.

    Returns:
        (n_sites,) int array of assigned cluster indices.
    """
    d = np.linalg.norm(np.asarray(X, dtype=float,)[:, None, :] - centroids[None, :, :], axis=2,)
    return np.argmin(d, axis=1,)


# =============================================================================
# 4. Evaluation: does an independent measurement reproduce the partition?
# =============================================================================
def split_replicate_profiles(fc: np.ndarray,
                             fold: int,) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Two profile estimates of the SAME sites from disjoint replicate sets.

    With R replicates, fold f holds out replicate f as estimate A and averages the remaining R-1 as
    estimate B. The two estimates share the biology exactly and share no measurement error at all,
    which is what makes the comparison a clean test of reproducibility rather than of fit.

    Args:
        fc: (n_replicates, n_sites, T) replicate-level fold changes.
        fold: index of the replicate used as estimate A (0-based).

    Returns:
        Tuple (X_a, X_b, n_a, n_b): the two (n_sites, T) profile matrices and the number of
        replicates averaged into each.
    """
    n_rep = fc.shape[0]
    if not 0 <= fold < n_rep:
        raise ValueError(f"split_replicate_profiles: fold must be in [0, {n_rep}), got {fold}.")
    other = [r for r in range(n_rep,) if r != fold]
    return fc[fold], fc[other].mean(axis=0,), 1, len(other,)


def prediction_strength(X_test: np.ndarray,
                        labels_test: np.ndarray,
                        centroids_train: np.ndarray,) -> Tuple[float, float]:
    """
    Prediction strength of a partition (Tibshirani & Walther 2005), on a replicate split.

    For each cluster of the test partition, the fraction of its site *pairs* that the training
    centroids also place together. The statistic is the minimum over clusters, so it asks whether
    **every** cluster survives re-measurement, not whether the average one does. The conventional
    reading is that the largest k with prediction strength >= 0.8 is the largest number of clusters
    the data supports; the mean over clusters is returned as well because the minimum is dominated
    by the smallest cluster whenever one is tiny.

    Args:
        X_test: (n_sites, q) features of the held-out measurement.
        labels_test: (n_sites,) partition obtained from the held-out measurement.
        centroids_train: (k, q) centroids obtained from the independent measurement.

    Returns:
        Tuple (minimum, mean) of the per-cluster co-membership fractions. Clusters with fewer than
        2 members are skipped; if no cluster qualifies, (nan, nan) is returned.
    """
    transferred = assign_to_centroids(X_test, centroids_train,)
    scores = []
    for c in np.unique(labels_test,):
        members = transferred[labels_test == c]
        n = members.size
        if n < 2:
            continue
        counts = np.bincount(members,)
        same_pairs = float((counts * (counts - 1)).sum(),)
        scores.append(same_pairs / (n * (n - 1)),)
    if not scores:
        return float("nan",), float("nan",)
    return float(np.min(scores,),), float(np.mean(scores,),)


def matched_null_folds(model: Dict[str, np.ndarray],
                       n_sites: int,
                       n_replicates: int,
                       random_state: int = 0,) -> np.ndarray:
    """
    Simulate a dataset with the same signal and noise covariance but NO cluster structure.

    The null draws one true profile per site from `N(0, Sigma_signal)` — a continuum, not groups —
    and then draws `n_replicates` independent measurements of it with covariance `Sigma_noise`.
    Because each simulated site keeps a fixed true profile across replicates, the null is
    *reproducible*: an analysis of it will still find that the same sites land near each other in
    two independent measurements. That is exactly the point. Any reproducibility a real clustering
    shows is only evidence of clusters if it exceeds this curve, and a continuum alone can produce
    a surprisingly high adjusted Rand index.

    Args:
        model: the dict from `decompose_noise` (uses `signal` and `noise_single`).
        n_sites: number of sites to simulate.
        n_replicates: number of replicates to simulate.
        random_state: seed.

    Returns:
        (n_replicates, n_sites, T) array in the same shape and units as `replicate_fold_changes`.
    """
    rng = np.random.default_rng(random_state,)
    n_time = model["signal"].shape[0]
    truth = rng.multivariate_normal(np.zeros(n_time,), model["signal"], size=n_sites,)
    draws = rng.multivariate_normal(np.zeros(n_time,), model["noise_single"],
                                    size=(n_replicates, n_sites,),)
    return truth[None, :, :] + draws


def reproducibility_scan(fc: np.ndarray,
                         model: Dict[str, np.ndarray],
                         k_values: Sequence[int],
                         representations: Sequence[str] = ("FC", "zscore", "whitened", "shrunk",),
                         algorithms: Sequence[str] = ("kmeans", "gmm",),
                         folds: Optional[Sequence[int]] = None,
                         random_state: int = 0,
                         n_init: int = 10,
                         verbose: bool = True,) -> pd.DataFrame:
    """
    Score every (representation, algorithm, k) by whether independent replicates agree.

    For each fold, the same sites are clustered twice — once from the held-out replicate, once from
    the mean of the others — and the two partitions are compared. Nothing here looks at within-
    cluster compactness, so a clustering cannot win by carving a noise cloud finely: silhouette and
    inertia always improve when the noise is split, and the adjusted Rand index between independent
    measurements does not.

    Args:
        fc: (n_replicates, n_sites, T) replicate-level fold changes, complete.
        model: the dict from `decompose_noise`, used to build the noise-aware representations.
        k_values: numbers of clusters to test.
        representations: any of "FC", "zscore", "whitened", "shrunk".
        algorithms: any of "kmeans", "gmm", "ward".
        folds: which replicate indices to hold out; None = every replicate in turn.
        random_state: seed passed to the clustering back-ends.
        n_init: restarts per fit.
        verbose: print progress per (representation, algorithm).

    Returns:
        pd.DataFrame with one row per (representation, algorithm, k), averaged over folds:
            ari: adjusted Rand index between the two independent partitions.
            ps_min / ps_mean: prediction strength (minimum and mean over clusters).
            ari_sd: spread of the ARI across folds.
            largest_frac: fraction of sites in the biggest cluster (from the full-data fit).
            n_effective: number of non-empty clusters (full-data fit).
    """
    n_rep = fc.shape[0]
    folds = list(range(n_rep,)) if folds is None else list(folds,)
    whitener = whitening_matrix(model["noise_mean"],
                                signal_cov=model["total"],)
    full_mean = fc.mean(axis=0,)
    rows = []

    for rep_name in representations:
        for algo in algorithms:
            if verbose:
                print(f"  {rep_name:>9} x {algo:<7}", end="", flush=True,)
            for k in k_values:
                aris, ps_mins, ps_means = [], [], []
                for fold in folds:
                    X_a, X_b, n_a, n_b = split_replicate_profiles(fc, fold,)
                    Ya = build_representation(X_a, rep_name, model, n_a, whitener,)
                    Yb = build_representation(X_b, rep_name, model, n_b, whitener,)
                    la, ca, _ = fit_clustering(Ya, algo, k, random_state, n_init,)
                    lb, cb, _ = fit_clustering(Yb, algo, k, random_state, n_init,)
                    aris.append(adjusted_rand_score(la, lb,),)
                    lo, hi = prediction_strength(Yb, lb, ca,)
                    ps_mins.append(lo,)
                    ps_means.append(hi,)

                Y_full = build_representation(full_mean, rep_name, model, n_rep, whitener,)
                l_full, _, _ = fit_clustering(Y_full, algo, k, random_state, n_init,)
                counts = np.bincount(l_full, minlength=k,)

                rows.append({"representation": rep_name,
                             "algorithm": algo,
                             "k": int(k,),
                             "ari": float(np.mean(aris,),),
                             "ari_sd": float(np.std(aris,),),
                             "ps_min": float(np.nanmean(ps_mins,),),
                             "ps_mean": float(np.nanmean(ps_means,),),
                             "largest_frac": float(counts.max() / counts.sum(),),
                             "n_effective": int((counts > 0).sum(),),},)
            if verbose:
                print("  done", flush=True,)
    return pd.DataFrame(rows,)


# =============================================================================
# 5. Final model: soft labels and per-site confidence
# =============================================================================
def assignment_confidence(X: np.ndarray,
                          model,
                          algorithm: str,) -> np.ndarray:
    """
    Per-site confidence of the final assignment, on a scale that means the same for both back-ends.

    For a Gaussian mixture this is the posterior probability of the assigned component — a genuine
    probability, which is the reason to prefer the mixture when a third of the variance is noise.
    For k-means there is no probability, so the silhouette-free analogue is used: the relative
    margin `(d2 - d1) / d2` between the nearest and second-nearest centroid, which is 0 on a
    boundary and approaches 1 for an unambiguous site.

    Args:
        X: (n_sites, q) feature matrix the model was fitted on.
        model: fitted estimator from `fit_clustering` (GaussianMixture or KMeans).
        algorithm: "gmm" or "kmeans".

    Returns:
        (n_sites,) float array in [0, 1]; higher is more confident.
    """
    X = np.asarray(X, dtype=float,)
    if algorithm == "gmm":
        return model.predict_proba(X,).max(axis=1,)
    d = np.sort(np.linalg.norm(X[:, None, :] - model.cluster_centers_[None, :, :], axis=2,), axis=1,)
    with np.errstate(divide="ignore", invalid="ignore",):
        return np.where(d[:, 1] > 0, (d[:, 1] - d[:, 0]) / d[:, 1], 0.0,)


def cluster_profile_table(X_units: np.ndarray,
                          labels: np.ndarray,
                          times: Sequence[str],
                          noise_sd: Optional[np.ndarray] = None,) -> pd.DataFrame:
    """
    Mean profile of every cluster, with the standard error of that mean.

    Reported in the ORIGINAL units (log2:FC), whatever space the clustering was performed in, so
    the clusters can be read biologically. The per-cluster standard error is the one that matters
    for a claim about a cluster: with n members it is roughly `noise_sd / sqrt(n)`, which is why
    cluster-level statements survive on this dataset while per-site ones do not.

    Args:
        X_units: (n_sites, T) profiles in log2:FC units.
        labels: (n_sites,) cluster labels.
        times: timepoint labels.
        noise_sd: (T,) measurement SD of a single site's profile value, from the noise model. If
            given, an extra column reports `noise_sd / sqrt(n_members)` per cluster.

    Returns:
        pd.DataFrame in long form: cluster, n, timepoint, mean, sem_empirical, sem_measurement.
    """
    rows = []
    for c in np.unique(labels,):
        members = X_units[labels == c]
        n = members.shape[0]
        mean = members.mean(axis=0,)
        sem = members.std(axis=0, ddof=1,) / np.sqrt(n,) if n > 1 else np.full(mean.shape, np.nan,)
        for j, t in enumerate(times,):
            rows.append({"cluster": int(c,),
                         "n": int(n,),
                         "timepoint": t,
                         "mean": float(mean[j],),
                         "sem_empirical": float(sem[j],),
                         "sem_measurement": (float(noise_sd[j] / np.sqrt(n,),)
                                             if noise_sd is not None else np.nan),},)
    return pd.DataFrame(rows,)


# =============================================================================
# 6. Did the dynamics change? A per-site test between two cell lines
# =============================================================================
def per_site_noise_scale(fc: np.ndarray,
                         noise_single: np.ndarray,
                         prior_df: float = 2.0,) -> np.ndarray:
    """
    Per-site variance inflation factor, moderated toward the population noise level.

    `decompose_noise` returns one covariance for every site, but sites are not measured equally
    well: a low-intensity peptide scatters more than an abundant one. This estimates a single
    multiplicative factor `v_i` per site, so that site i's error covariance is `v_i * Sigma`.

    It is estimated by whitening each site's replicate residuals with the pooled covariance and
    averaging their squares: under a correct model the whitened residuals have unit variance, so
    `v_i` is 1 on average and larger for a noisy site. With R replicates and T timepoints the
    estimate carries (R-1)*T degrees of freedom — 14 here, which is enough to be useful and still
    noisy, hence the limma-style moderation toward 1:

        v = (prior_df * 1 + d * v_hat) / (prior_df + d),    d = (R - 1) * T

    Args:
        fc: (n_replicates, n_sites, T) replicate-level fold changes, complete.
        noise_single: (T, T) pooled one-replicate error covariance from `decompose_noise`.
        prior_df: weight of the prior (v = 1) in pseudo-degrees-of-freedom. 0 disables moderation.

    Returns:
        (n_sites,) array of moderated variance inflation factors, all > 0.
    """
    n_rep, n_sites, n_time = fc.shape
    mean = fc.mean(axis=0,)
    dev = fc - mean
    residual = dev - dev.mean(axis=1, keepdims=True,)

    evals, evecs = np.linalg.eigh(noise_single,)
    floor = max(float(evals.max(),) * 1e-8, 1e-12,)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.clip(evals, floor, None,),),) @ evecs.T

    z = np.einsum("rif,fg->rig", residual, inv_sqrt,)
    d = (n_rep - 1) * n_time
    v_hat = (z ** 2).sum(axis=(0, 2,),) / d
    return (prior_df * 1.0 + d * v_hat) / (prior_df + d)


def cell_line_profiles(df: pd.DataFrame,
                       cell_line: str,
                       condition: str = "_EGF_",
                       replicates: Sequence[str] = ("r1", "r2", "r3",),
                       center: bool = True,
                       prior_df: float = 2.0,) -> Dict[str, np.ndarray]:
    """
    Everything needed to compare one cell line's dynamics with another's.

    Returns full-length arrays (one row per row of `df`, NaN where the site was not observed in all
    replicates), so two cell lines can be compared by row without any index juggling.

    On centring: each cell line is measured in its own runs with its own loading, and section 8.2 of
    the notebook shows those offsets are 0.2-0.5 log2 on this dataset. Left in, they would make
    *every* site differ between any two cell lines. Centring each cell line on its own per-timepoint
    medians removes that — at the price of also removing a genuinely global difference, e.g. a mutant
    whose whole phosphoproteome response is uniformly blunted. The median shift that was removed is
    returned in `median_shift` so that cost is visible rather than hidden.

    Args:
        df: the frame carrying the per-replicate raw:abs columns.
        cell_line: cell-line prefix, e.g. "BRAFS151A1".
        condition: condition token, e.g. "_EGF_".
        replicates: replicate suffixes.
        center: subtract this cell line's own per-timepoint medians (recommended, see above).
        prior_df: moderation weight for the per-site noise scale.

    Returns:
        dict with
            profile: (n_rows, T) mean log2 fold change, NaN where incomplete.
            noise_single: (T, T) one-replicate error covariance.
            noise_mean: (T, T) error covariance of the mean over `replicates`.
            scale: (n_rows,) moderated per-site variance inflation factor, NaN where incomplete.
            median_shift: (T,) the per-timepoint medians removed by centring (zeros if center=False).
            keep: (n_rows,) boolean, True where the site was complete in every replicate.
            times: list of timepoint labels.
            model: the full dict from `decompose_noise`.
    """
    fc, times, keep = replicate_fold_changes(df,
                                             cell_line=cell_line,
                                             condition=condition,
                                             replicates=replicates,
                                             complete_only=True,)
    model = decompose_noise(fc,)
    scale_kept = per_site_noise_scale(fc, model["noise_single"], prior_df=prior_df,)

    n_rows, n_time = len(df,), len(times,)
    profile = np.full((n_rows, n_time,), np.nan,)
    profile[keep] = fc.mean(axis=0,)
    scale = np.full(n_rows, np.nan,)
    scale[keep] = scale_kept

    shift = np.zeros(n_time,)
    if center:
        shift = np.nanmedian(profile, axis=0,)
        profile = profile - shift

    return {"profile": profile,
            "noise_single": model["noise_single"],
            "noise_mean": model["noise_mean"],
            "scale": scale,
            "median_shift": shift,
            "keep": keep,
            "times": times,
            "model": model,}


def profile_change_test(line_a: Dict[str, np.ndarray],
                        line_b: Dict[str, np.ndarray],
                        use_site_scale: bool = True,) -> pd.DataFrame:
    """
    Per-site Mahalanobis distance between two cell lines' temporal profiles.

    For each site measured in both lines,

        d2 = (x_a - x_b)' (v_a Sigma_a + v_b Sigma_b)^-1 (x_a - x_b)

    where `Sigma` is the measurement-error covariance of that line's replicate mean and `v` its
    per-site variance inflation. The statistic asks the question the mutant work actually needs —
    *did this site's time course change by more than the two measurements' own error?* — without
    quantising anything, so it does not inherit the 38-66 % null cluster-switching rate measured in
    `clustering_method_decision.md`.

    Under "no difference" d2 is approximately chi-square with T degrees of freedom, but **that
    reference is not to be trusted here**: it assumes the only difference between two cell lines is
    measurement error, when in reality they are separate cultures processed in separate runs. Use
    `calibrated_change_pvalues` with a same-genotype pair instead.

    Args:
        line_a: dict from `cell_line_profiles`.
        line_b: dict from `cell_line_profiles`, same `df` and same timepoints.
        use_site_scale: apply the per-site variance inflation factors. False pools every site.

    Returns:
        pd.DataFrame with one row per site of the original frame:
            d2: the statistic, NaN where either line was incomplete.
            df_chi2: degrees of freedom (number of timepoints).
            max_abs_diff: largest |difference| across timepoints, in log2 units — the effect size,
                which d2 deliberately does not carry.
            peak_timepoint: the timepoint at which that largest difference occurs.
    """
    if line_a["times"] != line_b["times"]:
        raise ValueError("profile_change_test: the two cell lines have different timepoints.")

    diff = line_a["profile"] - line_b["profile"]
    n_rows, n_time = diff.shape
    ok = ~np.isnan(diff,).any(axis=1,)

    sa = line_a["scale"] if use_site_scale else np.ones(n_rows,)
    sb = line_b["scale"] if use_site_scale else np.ones(n_rows,)
    sa = np.where(np.isfinite(sa,), sa, 1.0,)
    sb = np.where(np.isfinite(sb,), sb, 1.0,)

    covs = (sa[ok, None, None] * line_a["noise_mean"][None, :, :]
            + sb[ok, None, None] * line_b["noise_mean"][None, :, :])
    delta = diff[ok][:, :, None]
    solved = np.linalg.solve(covs, delta,)
    d2_ok = np.einsum("nij,nij->n", delta, solved,)

    d2 = np.full(n_rows, np.nan,)
    d2[ok] = d2_ok

    idx = np.full(n_rows, -1, dtype=int,)
    idx[ok] = np.argmax(np.abs(diff[ok],), axis=1,)
    max_abs = np.full(n_rows, np.nan,)
    max_abs[ok] = np.abs(diff[ok],)[np.arange(ok.sum(),), idx[ok]]
    signed = np.full(n_rows, np.nan,)
    signed[ok] = diff[ok][np.arange(ok.sum(),), idx[ok]]

    return pd.DataFrame({"d2": d2,
                         "df_chi2": n_time,
                         "max_abs_diff": max_abs,
                         "signed_diff_at_peak": signed,
                         "peak_timepoint": [line_a["times"][i] if i >= 0 else None for i in idx],},)


def inflation_factor(d2: np.ndarray,
                     df_chi2: int,) -> float:
    """
    Global over-dispersion of a change statistic, as median(d2) / median(chi2_df).

    The same idea as genomic control in GWAS. Two cell lines compared here differ by more than
    measurement error — separate cultures, separate harvests, separate injection batches — and that
    surplus inflates **every** site's statistic, not a subset. The factor measures it at the median,
    where a handful of genuinely changed sites cannot move it.

    It matters for comparability: on hme1_diaPASEF the per-cell-line noise traces span 0.43 to 0.96,
    so a mutant whose own runs were cleaner produces systematically larger d2 against WT than a noisy
    one does, for purely technical reasons. Without dividing by this factor the calibration from one
    pair cannot be applied to another.

    ⚠ It also removes a genuinely global biological effect — a mutant whose entire phosphoproteome
    response is uniformly blunted has a large factor, and dividing by it hides exactly that. Report
    the factor itself (the notebook does) rather than only its effect: a value near 1 says two lines
    differ only site-by-site, a large value says something moved everywhere.

    Args:
        d2: (n_sites,) change statistics, NaN allowed.
        df_chi2: degrees of freedom of the reference chi-square (the number of timepoints).

    Returns:
        float factor, 1.0 when the statistic already matches its chi-square reference.
    """
    from scipy.stats import chi2 as _chi2
    med = float(np.nanmedian(d2,),)
    return med / float(_chi2.ppf(0.5, df_chi2,),)


def calibrated_change_pvalues(d2: np.ndarray,
                              d2_calibration: np.ndarray,
                              df_chi2: Optional[int] = None,
                              correct_inflation: bool = True,) -> pd.DataFrame:
    """
    Turn the change statistic into p-values, calibrated on a same-genotype comparison.

    Two references are produced and they disagree by a lot, which is the point of the exercise:

    * **theoretical** — the chi-square tail. It assumes two cell lines differ only by measurement
      error, which ignores that they are separate cultures grown, harvested and injected separately.
      It is reported so the size of that assumption is visible, never as the answer.
    * **calibrated** — the empirical tail of `d2_calibration`, which comes from a pair that has the
      **same genotype** and therefore differs by everything *except* the mutation: culture, harvest,
      run order, and any remaining batch structure. A site only counts as changed if it exceeds what
      that pair produces.

    ⚠ The calibration is a *lower bound* on the null if the two calibration samples share a clone:
    it then captures culture and run variation but not clone-to-clone genetic drift, which every
    WT-vs-mutant comparison also contains.

    ⚠ **Resolution limit.** An empirical p-value cannot fall below `1 / (n_calibration + 1)`, so with
    a few thousand calibration sites the smallest attainable p is ~3e-4 and BH can only reach small
    q-values when enough sites pile up at that floor. Fitting a parametric tail to the calibration
    would remove the limit but is **not** done here, and deliberately: on this dataset a scaled
    chi-square matches the calibration's bulk (median, 90th percentile) and then *under*-predicts its
    far tail (99.9th percentile 30.9 fitted versus 38.7 observed, maximum 34.8 versus 46.1), so the
    extrapolation would manufacture significance exactly where the real null is heaviest.

    Args:
        d2: (n_sites,) statistics to test, NaN allowed.
        d2_calibration: (m_sites,) statistics from the same-genotype comparison.
        df_chi2: degrees of freedom for the theoretical reference; None skips it and also disables
            `correct_inflation`, which needs it.
        correct_inflation: divide both the test and the calibration statistics by their own
            `inflation_factor` first, so the comparison is about the tail rather than about each
            pair's overall dispersion. See that function for what this gives up.

    Returns:
        pd.DataFrame with p_calibrated, q_calibrated (BH), and — if `df_chi2` is given —
        p_theoretical and q_theoretical. NaN rows are carried through untested. The factors that
        were applied are attached as `df.attrs["lambda_test"]` and `df.attrs["lambda_calibration"]`.
    """
    from scipy.stats import chi2 as _chi2
    from statsmodels.stats.multitest import multipletests

    d2 = np.asarray(d2, dtype=float,)
    cal = np.asarray(d2_calibration, dtype=float,)
    d2_raw = d2.copy()          # the theoretical column stays the NAIVE test, for contrast

    lam_test, lam_cal = 1.0, 1.0
    if correct_inflation and df_chi2 is not None:
        lam_test = inflation_factor(d2, df_chi2,)
        lam_cal = inflation_factor(cal, df_chi2,)
        d2 = d2 / lam_test
        cal = cal / lam_cal

    ref = np.sort(cal[~np.isnan(cal,)],)
    ok = ~np.isnan(d2,)

    out = pd.DataFrame(index=np.arange(len(d2,),), dtype=float,)
    p_cal = np.full(len(d2,), np.nan,)
    # P(calibration >= observed), with the usual +1 so a p-value is never exactly 0.
    p_cal[ok] = (len(ref,) - np.searchsorted(ref, d2[ok], side="left",) + 1.0) / (len(ref,) + 1.0)
    out["p_calibrated"] = p_cal
    q = np.full(len(d2,), np.nan,)
    if ok.any():
        q[ok] = multipletests(p_cal[ok], method="fdr_bh",)[1]
    out["q_calibrated"] = q

    if df_chi2 is not None:
        p_th = np.full(len(d2,), np.nan,)
        p_th[ok] = _chi2.sf(d2_raw[ok], df_chi2,)
        out["p_theoretical"] = p_th
        q_th = np.full(len(d2,), np.nan,)
        if ok.any():
            q_th[ok] = multipletests(p_th[ok], method="fdr_bh",)[1]
        out["q_theoretical"] = q_th

    out.attrs["lambda_test"] = lam_test
    out.attrs["lambda_calibration"] = lam_cal
    return out

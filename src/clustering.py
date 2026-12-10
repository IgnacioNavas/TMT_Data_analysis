from typing import Any

from numpy import ndarray, dtype

from src.column_spec import ColumnSpec

import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib_venn import venn2
from src.transformations import parse_columns

from tslearn.clustering import TimeSeriesKMeans, KernelKMeans, KShape
from tslearn.metrics import cdist_dtw
import tslearn as tsl

from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform, pdist

#---------------------
# Helper fucntions
#---------------------
def reshape_df(df,
               time_series,
               dimensions,
               len_time_serie,
               stoichiometry=None,
               labels="site",
               transpose=False,
               verbose=None,
               ):
    '''
    Reshape dataframe so it is multivariate format. Return the dataframe in numpy format so can be used, and list with the names of myseries
    Args:
        df: dataframe
        time_series: list with the column names for the time series to be selected
        dimensions: list with the dimensions of the time series to be selected (if conditions EGF and INS  are used then these will be 2 dimensions)
        len_time_serie: length of the time series. Used for transposing the matrix if needed
        stoichiometry: dictionary with the stoichiometry of the time series to be used. this can be used to modify weights of the conditons or cell lines when clustering
        labels: column name for the labels of the time series
        transpose: false or true. For some algorithms changes the perception the clustering method sees the time series data. Needs to be true to change stoichometry
    '''
    sub_df = df[time_series].copy()
    mySeries = sub_df.to_numpy()
    namesofMySeries = df[labels]

    multivariate_shape = (len(df), dimensions, len_time_serie)
    if verbose == True and transpose == False:
        print(f"Reshaping dataframe to shape {multivariate_shape}")

    multivariate_df = np.reshape(mySeries, multivariate_shape)
    if transpose == True:
        multivariate_df = multivariate_df.transpose(0, 2, 1)
        if verbose == True:
            print(f"Reshaping dataframe to shape {multivariate_df.shape}")
            # After transpose: (n_samples, len_time_serie, dimensions) → (5000, 6, 3)

    # --- Stoichiometry reweighting --- by defaulft : {"_EGF_": 1, "_INS_": 1, "_EGFnINS_": 1}
    # Requires transpose=True so that axis 2 is the conditions dimension.
    if stoichiometry is not None:
        if not transpose:
            raise ValueError("stoichiometry requires transpose=True (axis 2 must be the conditions dimension)")
        representative_cols = time_series[::len_time_serie]

        # Build multiplier list: one integer per condition (axis=2 slice)
        condition_multipliers = []
        for col in representative_cols:
            multiplier = 1  # default if no key matches
            for substring, mult in stoichiometry.items():
                if substring in col:
                    multiplier = mult
                    break
            condition_multipliers.append(multiplier)

        if verbose:
            print(f"Conditions detected:   {list(representative_cols)}")
            print(f"Stoichiometry applied: {condition_multipliers}")

        # Repeat each condition slice along axis=2 according to its multiplier.
        # multivariate_df shape after transpose: (n_samples, len_time_serie, n_conditions)
        repeated_slices = []
        for cond_idx, multiplier in enumerate(condition_multipliers):
            slice_ = multivariate_df[:, :, cond_idx]  # shape: (n_samples, len_time_serie)
            slice_ = slice_[:, :, np.newaxis]  # shape: (n_samples, len_time_serie, 1)
            repeated_slices.append(np.repeat(slice_, multiplier, axis=2))

        multivariate_df = np.concatenate(repeated_slices, axis=2)
        # Final shape: (5000, 6, sum(multipliers)) e.g. (5000, 6, 4)

        if verbose:
            print(f"Shape after stoichiometry reweighting: {multivariate_df.shape}")

    return multivariate_df, namesofMySeries

#----------------------
# Clustering
#----------------------
def tslearn_clustering_KMeans(df_to_cluster: object,
                              data_type: object,
                              condition_for_clustering: object = None,
                              cell_lines: object = None,
                              exclude_full: object = False,
                              df_dimensions: object = None,
                              time_series_length: object = None,
                              stoichiometry: object = None,
                              cluster_column_name: object = "",
                              number_of_clusters: object = 10,
                              max_iterations: object = 1000,
                              n_init: object = 5,
                              metric: object = 'euclidean',
                              random_state: object = 0,
                              transpose: object = False,
                              testing: object = False,
                              barycenter_calculations: object = False,
                              verbose: object = True,
                              ):
    """
    Does unsupervised clustering of a time series dataset using KMeans algorithm from tslearn.

    Args:
        df_to_cluster (object): dataframe to cluster
        data_type: type of data used to cluster - log2:FC, raw:mean ( it hase to be data not dependent on replicates)
        condition_for_clustering: experimental condition of the data to use for the clustering
        cell_lines: list of cell lines to cluster
        exclude_full: whether to exclude full cell lines from clustering
        stoichiometry: by default it is 1. I alows to change weight of cell lines or conditions in the clustering
        cluster_column_name: name the column holding the cluster labels in the results will take
        number_of_clusters: number of clusters to generate
        max_iterations: maximum number of iterations
        n_init: number of iterations to run
        metric: metric used to calculate distances between time series. Use suclidean since our time series are already aligned
        random_state : random seed for reproducibility
        df_dimensions: list with the dimensions of the time series to be selected (if conditions EGF and INS  are used then these will be 2 dimensions)
        time_series_length: length of the time series to use
        transpose: false or true. For some algorithms changes the perception the clustering method sees the time series data. Needs to be true to change stoichometry
        testing: option that allows to return more parameters of the clusters
        barycenter_calculations:
    """

    if condition_for_clustering is None:
        condition_for_clustering = []
    if cell_lines is None:
        cell_lines = []
    if df_dimensions is None:
        raise ValueError("df_dimensions is required")
    if time_series_length is None:
        raise ValueError("time_series_length is required")

    column_selection = ColumnSpec.select(df_to_cluster, cell_lines=cell_lines, data_type=data_type, conditions=condition_for_clustering, exclude_full=exclude_full)

    if verbose == True:
        print(f"Column selection: {column_selection}\n")

    multivariate_df, names_of_myseries = reshape_df(df=df_to_cluster,
                                                    time_series=column_selection,
                                                    dimensions=df_dimensions,
                                                    len_time_serie=time_series_length,
                                                    stoichiometry=stoichiometry,
                                                    transpose=transpose,
                                                    labels="site",
                                                    verbose=verbose,
                                                    )

    if verbose == True:
        print(f"\nThe size of the dataset is {multivariate_df.shape}")
        print(f"Example:\n{multivariate_df[0]}")

    clustering = TimeSeriesKMeans(n_clusters=number_of_clusters,
                                  max_iter=max_iterations,
                                  n_init=n_init,
                                  metric=metric,
                                  max_iter_barycenter=1000,
                                  verbose=verbose,
                                  random_state=random_state).fit(multivariate_df)
    df_to_cluster[f"{cluster_column_name}"] = clustering.labels_

    if testing == True:
        if barycenter_calculations == True:
            barycenters_distances = TimeSeriesKMeans(n_clusters=number_of_clusters,
                                                     max_iter=max_iterations,
                                                     n_init=n_init,
                                                     metric=metric,
                                                     max_iter_barycenter=1000,
                                                     verbose=verbose,
                                                     random_state=random_state).fit_transform(multivariate_df) #replaced fit_transform with transform
            return df_to_cluster, clustering, multivariate_df, barycenters_distances
        else:
            return df_to_cluster, clustering, multivariate_df
    else:
        return df_to_cluster


def tslearn_clustering_KShape(df_to_cluster,
                              data_type,
                              condition_for_clustering=None,
                              cell_lines=None,
                              exclude_full=False,
                              df_dimensions=None,
                              time_series_length=None,
                              stoichiometry=None,
                              cluster_column_name="",
                              number_of_clusters=10,
                              n_init=5,
                              max_iterations=1000,
                              random_state=0,
                              transpose=False,
                              testing=False,
                              verbose=True,
                              ):
    """
    Does unsupervised clustering of a time series dataset using KShape algorithm from tslearn. Doesn't have amplitude into account

    Args:
        df_to_cluster (object): dataframe to cluster
        data_type: type of data used to cluster - log2:FC, raw:mean ( it hase to be data not dependent on replicates)
        condition_for_clustering: experimental condition of the data to use for the clustering
        cell_lines: list of cell lines to cluster
        exclude_full: whether to exclude full cell lines from clustering
        stoichiometry: by default it is 1. I alows to change weight of cell lines or conditions in the clustering
        cluster_column_name: name the column holding the cluster labels in the results will take
        number_of_clusters: number of clusters to generate
        max_iterations: maximum number of iterations
        n_init: number of iterations to run
        metric: metric used to calculate distances between time series. Use suclidean since our time series are already aligned
        random_state : random seed for reproducibility
        df_dimensions: list with the dimensions of the time series to be selected (if conditions EGF and INS  are used then these will be 2 dimensions)
        time_series_length: length of the time series to use
        transpose: false or true. For some algorithms changes the perception the clustering method sees the time series data. Needs to be true to change stoichometry
        testing: option that allows to return more parameters of the clusters
    """

    if condition_for_clustering is None:
        condition_for_clustering = []
    if cell_lines is None:
        cell_lines = []
    if df_dimensions is None:
        raise ValueError("df_dimensions is required")
    if time_series_length is None:
        raise ValueError("time_series_length is required")

    column_selection = ColumnSpec.select(df_to_cluster, cell_lines=cell_lines, data_type=data_type, conditions=condition_for_clustering, exclude_full=exclude_full)
    if verbose == True:
        print(f"Column selection: {column_selection}\n")

    multivariate_df, names_of_myseries = reshape_df(df=df_to_cluster,
                                                    time_series=column_selection,
                                                    dimensions=df_dimensions,
                                                    len_time_serie=time_series_length,
                                                    stoichiometry=stoichiometry,
                                                    transpose=transpose,
                                                    labels="site",
                                                    verbose=verbose)

    if verbose == True:
        print(f"\nThe size of the dataset is {multivariate_df.shape}")

    clustering = KShape(n_clusters=number_of_clusters,
                        max_iter=max_iterations,
                        n_init=n_init,
                        verbose=verbose,
                        random_state=random_state).fit(multivariate_df)

    df_to_cluster[f"{cluster_column_name}"] = clustering.labels_

    if testing == True:
        return df_to_cluster, clustering, multivariate_df
    else:
        return df_to_cluster


def kernnel_clustering(df_to_cluster,
                       data_type="log2:FC",
                       condition_for_clustering=None,
                       cell_lines=None,
                       exclude_full=True,
                       stoichiometry=None,
                       transpose=True,
                       df_dimensions=None,
                       time_series_length=None,
                       cluster_column_name="",
                       n_clusters=25,
                       seed=0,
                       n_init=20,
                       kernel="gak",
                       kernel_params=None,
                       testing=False,
                       verbose=True,
                       ):
    """
    Does unsupervised clustering of a time series dataset using Kernel algorithm from tslearn.

    Args:
        df_to_cluster (object): dataframe to cluster
        data_type: type of data used to cluster - log2:FC, raw:mean ( it hase to be data not dependent on replicates)
        condition_for_clustering: experimental condition of the data to use for the clustering
        cell_lines: list of cell lines to cluster
        exclude_full: whether to exclude full cell lines from clustering
        stoichiometry: by default it is 1. I alows to change weight of cell lines or conditions in the clustering
        cluster_column_name: name the column holding the cluster labels in the results will take
        number_of_clusters: number of clusters to generate
        max_iterations: maximum number of iterations
        n_init: number of iterations to run
        metric: metric used to calculate distances between time series. Use suclidean since our time series are already aligned
        random_state : random seed for reproducibility
        df_dimensions: list with the dimensions of the time series to be selected (if conditions EGF and INS  are used then these will be 2 dimensions)
        time_series_length: length of the time series to use
        transpose: false or true. For some algorithms changes the perception the clustering method sees the time series data. Needs to be true to change stoichometry
        testing: option that allows to return more parameters of the clusters
    """

    if condition_for_clustering is None:
        condition_for_clustering = []
    if cell_lines is None:
        cell_lines = []
    if kernel_params is None:
        kernel_params = {"sigma": "auto"}
    if df_dimensions is None:
        raise ValueError("df_dimensions is required")
    if time_series_length is None:
        raise ValueError("time_series_length is required")

    column_selection = ColumnSpec.select(df_to_cluster, cell_lines=cell_lines, data_type=data_type, conditions=condition_for_clustering, exclude_full=exclude_full)

    if verbose == True:
        print(f"Column selection: {column_selection}\n")

    multivariate_df, names_of_myseries = reshape_df(df=df_to_cluster,
                                                    time_series=column_selection,
                                                    labels="site",
                                                    dimensions=df_dimensions,
                                                    len_time_serie=time_series_length,
                                                    stoichiometry=stoichiometry,
                                                    transpose=transpose,
                                                    verbose=verbose)

    if verbose == True:
        print(f"\nThe size of the dataset is {multivariate_df.shape}")
        print(f"Example:\n{multivariate_df[0]}")

    clustering_gak_km = KernelKMeans(n_clusters=n_clusters,
                                     kernel=kernel,
                                     kernel_params=kernel_params,
                                     n_init=n_init,
                                     verbose=verbose,
                                     random_state=seed).fit(multivariate_df)

    df_to_cluster[f"{cluster_column_name}"] = clustering_gak_km.labels_

    if testing == True:
        return df_to_cluster, clustering_gak_km, multivariate_df
    else:
        return df_to_cluster


def hdbscan_clustering(df_to_cluster,
                       data_type,
                       condition_for_clustering=None,
                       cell_lines=None,
                       exclude_full=True,
                       cluster_column_name="HDBSCAN",
                       min_cluster_size=10,
                       min_samples=5,
                       metric="euclidean",
                       scale=False,
                       verbose=True,
                       ):
    """
    NOT A GOOD CLUSTERING METHOD

    Cluster phosphosites using HDBSCAN on their flat time-series feature vector.

    Unlike the tslearn-based functions, HDBSCAN does not require specifying the
    number of clusters in advance.  It finds dense regions automatically and marks
    low-density sites as noise (label -1).

    The feature matrix is built by selecting columns with ColumnSpec.select() and
    filling missing values with 0 (no change from starve).  Optionally, features
    can be standardised with StandardScaler before clustering.

    Note — limitations relevant to this project:
      * HDBSCAN operates on the flat feature vector with euclidean distance.
        DTW (used by KMeans) is not supported natively and would require a
        precomputed distance matrix, which cannot then be used to assign new sites.
      * Noise sites (label -1) cannot be used for classifier training.
      * There are no cluster_centers_, so the hierarchy and assignment-confidence
        analyses available for KMeans are not applicable here.

    Best used as an exploratory/validation tool alongside KMeans, not as the
    primary clustering method when a downstream classifier is needed.

    Args:
        df_to_cluster: DataFrame following the project naming convention.
        data_type: data-type string, e.g. "log2:FC".
        condition_for_clustering: list of condition substrings, e.g. ["_EGF_", "_INS_"].
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        exclude_full: if True, exclude the 'full' timepoint (default True).
        cluster_column_name: column name to store cluster labels in df (default "HDBSCAN").
        min_cluster_size: minimum number of sites to form a cluster (default 10).
                          Acts as an implicit control on the number of clusters —
                          larger values produce fewer, broader clusters.
        min_samples: number of samples in a neighbourhood to be considered a core point
                     (default 5).  Higher values make the algorithm more conservative,
                     classifying more sites as noise.
        metric: distance metric passed to HDBSCAN (default "euclidean").
        scale: if True, standardise features with StandardScaler before clustering
               (default False, since log2:FC values are already on a comparable scale).
        verbose: if True, print column selection, cluster count, and noise count.

    Returns:
        df_to_cluster: input DataFrame with two new columns:
            * cluster_column_name — integer cluster labels (-1 = noise).
            * cluster_column_name + ":prob" — soft membership probability (0–1)
              from HDBSCAN; noise sites have probability 0.
        clusterer: fitted hdbscan.HDBSCAN object.
    """
    import hdbscan
    from sklearn.preprocessing import StandardScaler

    if condition_for_clustering is None:
        condition_for_clustering = []
    if cell_lines is None:
        cell_lines = []

    cols = ColumnSpec.select(
        df_to_cluster,
        cell_lines=cell_lines,
        data_type=data_type,
        conditions=condition_for_clustering,
        exclude_full=exclude_full,
        exclude_replicate_cols=True,
    )
    if not cols:
        raise ValueError(
            f"No columns found for cell_lines={cell_lines}, "
            f"conditions={condition_for_clustering}, data_type={data_type!r}."
        )

    if verbose:
        print(f"Column selection ({len(cols)}): {cols}\n")

    X = df_to_cluster[cols].fillna(0).values

    if scale:
        X = StandardScaler().fit_transform(X)
        if verbose:
            print("Features standardised with StandardScaler.")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size = min_cluster_size,
        min_samples      = min_samples,
        metric           = metric,
    ).fit(X)

    df_to_cluster[cluster_column_name]          = clusterer.labels_
    df_to_cluster[cluster_column_name + ":prob"] = clusterer.probabilities_

    if verbose:
        n_noise    = (clusterer.labels_ == -1).sum()
        n_clusters = len(set(clusterer.labels_)) - (1 if -1 in clusterer.labels_ else 0)
        print(f"Clusters found : {n_clusters}")
        print(f"Noise sites    : {n_noise} ({n_noise / len(clusterer.labels_) * 100:.1f}%)")

    return df_to_cluster, clusterer


# =============================================================================
# Cluster quality / similarity metrics
# =============================================================================

def _resolve_clustering_columns(df,
                                cell_lines,
                                conditions,
                                data_type,
                                exclude_full):
    """
    Return (col_selection, n_timepoints, n_dims) derived from ColumnSpec.

    n_dims  = number of (cell_line × condition) combinations present in col_selection.
    n_timepoints = number of timepoints per combination (assumed equal across all).
    """
    cols = ColumnSpec.select(
        df,
        cell_lines=cell_lines,
        data_type=data_type,
        conditions=conditions,
        exclude_full=exclude_full,
        exclude_replicate_cols=True,
    )
    if not cols:
        raise ValueError(
            f"No columns found for cell_lines={cell_lines}, conditions={conditions}, "
            f"data_type={data_type!r}. Check naming convention and available columns."
        )
    n_dims = len(cell_lines) * len(conditions)
    n_timepoints = len(cols) // n_dims
    return cols, n_timepoints, n_dims


def cluster_similarity_cdist_dtw( # Time series are aligned, could use euclidean distances: lighter computation
    df,
    cell_lines,
    conditions,
    data_type="log2:FC",
    cluster_column_name="",
    exclude_full=True,
    summary="mean",
    transpose=True, # True by default
    verbose=False,
):
    """
    Mean or median DTW distance between sites within each cluster (full multivariate time series).

    A lower value means sites within a cluster are more similar to each other.

    Args:
        df: DataFrame following the project naming convention, with a cluster column.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string, e.g. "log2:FC" (default "log2:FC").
        cluster_column_name: name of the column holding cluster labels.
        exclude_full: if True, exclude the 'full' timepoint (default True).
        summary: 'mean' (default) or 'median' applied to the upper-triangle of the distance matrix.
        transpose: if True (default), reshape to (n_samples, n_timepoints, n_conditions).
        verbose: if True, print reshape info.

    Returns:
        dict mapping cluster label → scalar DTW distance.
    """
    if summary not in ("mean", "median"):
        raise ValueError(f"summary must be 'mean' or 'median', got {summary!r}")

    cols, n_timepoints, n_dims = _resolve_clustering_columns(
        df, cell_lines, conditions, data_type, exclude_full
    )

    cluster_metric = {}
    for cluster in sorted(df[cluster_column_name].unique()):
        if cluster == 999:
            continue
        sub = df.loc[df[cluster_column_name] == cluster]
        X, _ = reshape_df(df=sub,
                          time_series=cols,
                          dimensions=n_dims,
                          len_time_serie=n_timepoints,
                          transpose=transpose, # True by default
                          verbose=verbose,
        )
        D = cdist_dtw(dataset1=X)
        tri = D[np.triu_indices_from(D, k=1)]
        cluster_metric[cluster] = float(np.mean(tri) if summary == "mean" else np.median(tri))

    return cluster_metric


def _mean_dtw_per_condition( # Time series are aligned, could use euclidean distances: lighter computation
        X_time_cond,
        conditions
        ):
    """
    Compute mean DTW distance per condition for a single cluster.

    Args:
        X_time_cond: array of shape (n_sites, n_timepoints, n_conditions) with transpose=True.
        conditions: list of condition labels matching the last axis of X_time_cond.

    Returns:
        dict mapping condition label → mean DTW scalar.
    """
    out = {}
    for i, cond in enumerate(conditions):
        Xc = X_time_cond[:, :, i][:, :, None]
        D = cdist_dtw(Xc)
        out[cond] = float(np.mean(D[np.triu_indices_from(D, k=1)]))
    return out


def _mean_distance_per_condition( # Time series are aligned, could use euclidean distances: lighter computation
        X_time_cond,
        conditions,
        metric="euclidean",
        ):
    """
    Compute the mean pairwise distance between sites, per condition, for one cluster.

    Generalises _mean_dtw_per_condition() to support either DTW (time-warping,
    sensitive to profile shape with misaligned timing) or plain Euclidean distance
    (point-by-point; appropriate when all sites share the same fixed timepoints,
    which is the case in this project). Euclidean is also far cheaper to compute.

    Args:
        X_time_cond: array of shape (n_sites, n_timepoints, n_conditions) with transpose=True.
        conditions: list of condition labels matching the last axis of X_time_cond.
        metric: "dtw" (default) or "euclidean".

    Returns:
        dict mapping condition label → mean pairwise distance (NaN if <2 sites).
    """
    out = {}
    for i, cond in enumerate(conditions):
        Xc = X_time_cond[:, :, i]  # (n_sites, n_timepoints)
        if metric == "dtw":
            D = cdist_dtw(Xc[:, :, None])
            tri = D[np.triu_indices_from(D, k=1)]
        elif metric == "euclidean":
            # pdist returns the condensed upper-triangle of pairwise distances directly
            tri = pdist(Xc, metric="euclidean")
        else:
            raise ValueError(f"metric must be 'dtw' or 'euclidean', got {metric!r}")
        out[cond] = float(np.mean(tri)) if len(tri) else float("nan")
    return out


def cluster_similarity_per_condition(df,
                                     cell_lines,
                                     conditions,
                                     data_type="log2:FC",
                                     cluster_column_name="",
                                     exclude_full=True,
                                     transpose=True,
                                     metric="euclidean",
                                     verbose=False,):
    """
    Mean within-cluster pairwise distance per condition for each cluster.

    Lower values mean a cluster's sites follow more similar temporal profiles for
    that condition. Use `metric` to choose how distance is measured.

    Args:
        df: DataFrame following the project naming convention, with a cluster column.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string, e.g. "log2:FC" (default "log2:FC").
        cluster_column_name: name of the column holding cluster labels.
        exclude_full: if True, exclude the 'full' timepoint (default True).
        transpose: if True (default), reshape to (n_samples, n_timepoints, n_conditions).
        metric: "dtw" (default, time-warping) or "euclidean" (point-by-point;
                appropriate here since all sites share the same fixed timepoints,
                and much faster).
        verbose: if True, print reshape info.

    Returns:
        dict mapping cluster label → {condition_label: mean_distance_scalar}.
    """
    cols, n_timepoints, n_dims = _resolve_clustering_columns(
        df, cell_lines, conditions, data_type, exclude_full
    )
    cond_labels = [c.strip("_") for c in conditions]

    cluster_metric = {}
    for cluster in sorted(df[cluster_column_name].unique()):
        if cluster == 999:
            continue
        sub = df.loc[df[cluster_column_name] == cluster]
        X, _ = reshape_df(df=sub,
                          time_series=cols,
                          dimensions=n_dims,
                          len_time_serie=n_timepoints,
                          transpose=transpose,
                          verbose=verbose,)
        cluster_metric[cluster] = _mean_distance_per_condition(X, cond_labels, metric=metric)

    return cluster_metric


def timepoint_pairwise_distances_within_condition(X_time_cond,
                                                  conditions,
                                                  summary="mean"):
    """
    Mean or median pairwise distance between sites at each individual timepoint, per condition.

    Args:
        X_time_cond: array of shape (n_sites, n_timepoints, n_conditions) with transpose=True.
        conditions: list of condition labels matching the last axis of X_time_cond.
        summary: 'mean' (default) or 'median' applied to upper-triangle distances per timepoint.

    Returns:
        dict mapping condition label → np.ndarray of shape (n_timepoints,).
    """
    if summary not in ("mean", "median"):
        raise ValueError(f"summary must be 'mean' or 'median', got {summary!r}")

    X = np.asarray(X_time_cond)
    n, T, C = X.shape
    results = {}

    for c, cond in enumerate(conditions):
        M = X[:, :, c]
        summary_t = np.full(T, np.nan, dtype=float)
        if n >= 2:
            iu = np.triu_indices(n, k=1)
            for t in range(T):
                v = M[:, t][:, None]
                Dt = np.abs(v - v.T)
                tri = Dt[iu]
                summary_t[t] = float(np.mean(tri) if summary == "mean" else np.median(tri))
        results[cond] = summary_t

    return results


def cluster_similarity_per_condition_per_timepoint(df,
                                                   cell_lines,
                                                   conditions,
                                                   data_type="log2:FC",
                                                   cluster_column_name="",
                                                   exclude_full=True,
                                                   summary="mean",
                                                   transpose=True,
                                                   verbose=False,):
    """
    Mean pairwise distance per condition and per timepoint for each cluster.

    Args:
        df: DataFrame following the project naming convention, with a cluster column.
        cell_lines: list of cell-line prefixes, e.g. ["WT"].
        conditions: list of condition substrings, e.g. ["_EGF_", "_INS_", "_EGFnINS_"].
        data_type: data-type string, e.g. "log2:FC" (default "log2:FC").
        cluster_column_name: name of the column holding cluster labels.
        exclude_full: if True, exclude the 'full' timepoint (default True).
        summary: 'mean' (default) or 'median' applied at each timepoint.
        transpose: if True (default), reshape to (n_samples, n_timepoints, n_conditions).
        verbose: if True, print reshape info.

    Returns:
        dict mapping cluster label → {condition_label: np.ndarray of shape (n_timepoints,)}.
    """
    cols, n_timepoints, n_dims = _resolve_clustering_columns(
        df, cell_lines, conditions, data_type, exclude_full
    )
    cond_labels = [c.strip("_") for c in conditions]

    cluster_metric = {}
    for cluster in sorted(df[cluster_column_name].unique()):
        if cluster == 999:
            continue
        sub = df.loc[df[cluster_column_name] == cluster]
        X, _ = reshape_df(df=sub,
                          time_series=cols,
                          dimensions=n_dims,
                          len_time_serie=n_timepoints,
                          transpose=transpose,
                          verbose=verbose,)
        cluster_metric[cluster] = timepoint_pairwise_distances_within_condition(X,
                                                                                cond_labels,
                                                                                summary=summary)

    return cluster_metric


def combine_conditions(scores_per_cluster,
                       how="mean",
                       cond_order=("EGF", "INS", "EGFnINS")):
    """
    Collapse per-condition cluster scores into a single scalar per cluster.

    Args:
        scores_per_cluster: dict mapping cluster → {condition: scalar}, as returned by
                            cluster_similarity_per_condition.
        how: 'mean' (default), 'median', or 'max'.
        cond_order: tuple of condition labels to include (default all three stimulations).

    Returns:
        dict mapping cluster label → scalar.
    """
    if how not in ("mean", "median", "max"):
        raise ValueError(f"how must be 'mean', 'median', or 'max', got {how!r}")
    combined = {}
    for k, d in scores_per_cluster.items():
        vals = np.array([d[c] for c in cond_order if c in d], dtype=float)
        if how == "mean":
            combined[k] = float(np.nanmean(vals))
        elif how == "max":
            combined[k] = float(np.nanmax(vals))
        else:
            combined[k] = float(np.nanmedian(vals))
    return combined

def compute_centroid_linkage(centers,
                             method="weighted",
                             metric="euclidean",):
    """
    Hierarchically cluster the KMeans cluster centroids that have already been computed.

    Takes the cluster_centers_ array from a fitted TimeSeriesKMeans model
    (shape: n_clusters × n_timepoints × n_conditions), computes the pairwise distance
    between centroids, and returns a linkage matrix that can be passed straight to
    scipy dendrogram or plot_cluster_hierarchy(). This is the cheap "coarse-to-fine"
    view: KMeans decides the partition, the tree only imposes an order on the k
    centroids, so nothing is re-clustered at site level.

    WHY EUCLIDEAN IS THE DEFAULT (it used to be DTW). Two independent reasons, both from
    `notebooks/03_clustering/clustering_method_decision.md`:

      1. All sites share the same fixed timepoints, so the series are already aligned.
         DTW then buys nothing — worse, it *warps time*, and in this experiment the
         timing of the response IS the signal being measured. Two centroids that peak at
         2 min and at 15 min are biologically different; DTW is designed to call them
         similar.
      2. DTW is not a metric (it violates the triangle inequality), so 'ward',
         'centroid' and 'median' linkage are mathematically undefined on a DTW distance
         matrix — scipy will still return a number, which is worse than an error.

    Euclidean on the flattened centroid also matches the objective KMeans itself
    minimised, so the tree and the partition are measuring the same thing.

    Args:
        centers: np.ndarray of shape (n_clusters, n_timepoints, n_conditions) —
                 the cluster_centers_ attribute of a fitted TimeSeriesKMeans model.
                 A 2-D (n_clusters, n_timepoints) array is accepted as the
                 single-condition case.
        method: linkage method passed to scipy.cluster.hierarchy.linkage.
                Options: 'single', 'complete', 'average', 'weighted' (default),
                'centroid', 'median', 'ward'.
        metric: 'euclidean' (default) or 'dtw'. Only use 'dtw' with a linkage method
                that does not assume a metric space ('single', 'complete', 'average',
                'weighted'), and only with a reason to warp time.

    Returns:
        Z: np.ndarray — linkage matrix of shape (n_clusters-1, 4), as returned
           by scipy.cluster.hierarchy.linkage.
        dist_matrix: np.ndarray of shape (n_clusters, n_clusters) — full pairwise
                     distance matrix between cluster centroids.
    """
    centers = np.asarray(centers)
    if centers.ndim == 2:
        centers = centers[:, :, None]

    if metric == "dtw":
        if method in ("ward", "centroid", "median",):
            warnings.warn(f"compute_centroid_linkage: linkage method '{method}' assumes a "
                          f"Euclidean metric space, but DTW is not a metric (it violates the "
                          f"triangle inequality). The result is not well defined. Use "
                          f"metric='euclidean' or a method in "
                          f"('single', 'complete', 'average', 'weighted').")
        dist_matrix = cdist_dtw(centers)
    elif metric == "euclidean":
        # Flatten (timepoints × conditions) per centroid; Euclidean on the flattened
        # vector is exactly the multivariate Euclidean distance between the centroids.
        flat = centers.reshape(centers.shape[0], -1,)
        dist_matrix = squareform(pdist(flat, metric="euclidean",))
    else:
        raise ValueError(f"compute_centroid_linkage: unknown metric '{metric}' "
                         f"(expected 'euclidean' or 'dtw').")

    condensed = squareform(dist_matrix)
    Z         = linkage(condensed, method=method)
    return Z, dist_matrix


def get_site_centroid_distances(df_clustered,
                                barycenters,
                                site,
                                cluster_col,
                                site_col="site",):
    """
    Return the distance-to-centroid vector and assigned cluster for a single phosphosite.

    Looks up the site by name in `site_col`, finds its integer position in df_clustered,
    and retrieves the corresponding row from the barycenters matrix.  Use this to
    understand why a site was assigned to its cluster — the assigned cluster should have
    the lowest distance in the returned array.

    Args:
        df_clustered: DataFrame with a site identifier column and a cluster label column,
                      as returned by tslearn_clustering_KMeans(..., testing=True).
        barycenters: np.ndarray of shape (n_sites, n_clusters) — distance-to-centroid
                     matrix from fit_transform(), as returned when barycenter_calculations=True.
        site: site identifier string to look up (e.g. 'EGFR_HUMAN-Y1068y').
        cluster_col: name of the cluster label column in df_clustered
                     (e.g. 'KMeans_15clusters').
        site_col: name of the site identifier column (default 'site').

    Returns:
        distances: np.ndarray of shape (n_clusters,) — DTW distance from this site to
                   each cluster centroid.
        assigned_cluster: the cluster label assigned to this site.
        row_position: integer row position in df_clustered (and barycenters).
    """
    mask = df_clustered[site_col] == site
    if not mask.any():
        raise ValueError(f"Site '{site}' not found in column '{site_col}'.")

    row_position  = df_clustered.index.get_loc(df_clustered.index[mask][0])
    distances     = barycenters[row_position]
    assigned_cluster = df_clustered.loc[df_clustered.index[mask][0], cluster_col]
    return distances, assigned_cluster, row_position


# =============================================================================
# Consensus / stability of a clustering
# =============================================================================
def consensus_stability(df,
                        cluster_fn,
                        n_runs=20,
                        bootstrap=False,
                        bootstrap_frac=0.8,
                        replace=False,
                        compute_coassociation=True,
                        max_sites_for_coassociation=6000,
                        reference_run=0,
                        reference_labels=None,
                        random_state=0,
                        verbose=True,):
    """
    Measure how reproducible a clustering is, and score each site's reliability.

    WHY THIS EXISTS
    ---------------
    Every clustering method here (KMeans, KShape, KernelKMeans, HDBSCAN, the
    adaptive divisive+agglomerative method) is stochastic: change the random seed
    (or perturb the input slightly) and some sites move between clusters. Before
    those cluster labels are used as ground truth to train a classifier and
    transfer it to the mutant datasets, we need to know WHICH assignments are
    trustworthy and which are coin-flips. Inertia / silhouette tell you how tight
    the clusters look in one run; they do NOT tell you whether you'd get the same
    clusters again. Stability does — and it is the single most useful reliability
    check for this project's workflow, because a label that flips between runs
    will only inject noise into the downstream classifier.

    WHAT IT DOES
    ------------
    Runs `cluster_fn` `n_runs` times with different random seeds (optionally on
    bootstrap resamples of the sites), then quantifies agreement two ways:

      * GLOBAL stability — the mean Adjusted Rand Index (ARI) between every pair
        of runs. ARI is 1.0 for identical partitions and ~0 for random ones, and
        is invariant to cluster-label permutation, so it is a clean "how
        reproducible is the whole clustering" number. This never needs the
        O(n^2) co-association matrix, so it always runs.

      * PER-SITE stability — from the co-association (consensus) matrix: the
        fraction of runs in which each pair of sites lands in the same cluster.
        Each site's stability is the average co-association with the other
        members of a reference cluster (Monti et al. "cluster consensus"). A site
        near 1.0 reliably travels with the same neighbours; a site near 0 is on a
        cluster boundary and its label should be treated with low confidence.
        This is O(n^2) in memory, so it is only computed when the number of sites
        is <= `max_sites_for_coassociation` (cluster on the *filtered* set).

    HOW TO USE IT (method-agnostic)
    -------------------------------
    Pass a small wrapper that runs your chosen method for a given seed and
    returns a 1-D label array aligned with the rows of `df`:

        def cluster_fn(d, seed):
            d2, model, X = tslearn_clustering_KMeans(
                d.copy(), data_type="log2:FC", condition_for_clustering=["_EGF_"],
                cell_lines=["WT"], number_of_clusters=15, df_dimensions=1,
                time_series_length=6, cluster_column_name="_tmp",
                random_state=seed, verbose=False, testing=True)
            return d2["_tmp"].values

        stab = consensus_stability(df_filtered, cluster_fn, n_runs=20)
        print(stab["mean_ari"])                       # global reproducibility
        df_filtered["stability"] = stab["per_site_stability"]

    The exact same call works for any method (adaptive, kernel, KShape, ...): only
    the wrapper changes. Compare methods by their `mean_ari` and per-site scores
    on identical data — this is the "same footing" comparison.

    Args:
        df: DataFrame to cluster (already filtered). Sites are its rows.
        cluster_fn: callable(sub_df, seed) -> 1-D array of integer labels with one
            entry per row of `sub_df`. Must be deterministic given the seed.
        n_runs: number of clustering repetitions (default 20).
        bootstrap: if True, each run clusters a random subset of the sites
            (assesses robustness to the sample, not just the seed). If False
            (default), every run uses all sites and only the seed varies.
        bootstrap_frac: fraction of sites sampled per run when bootstrap=True
            (default 0.8).
        replace: whether bootstrap sampling is with replacement (default False;
            note that with replacement, duplicate rows are collapsed here so each
            site appears at most once per run).
        compute_coassociation: if True (default), compute the per-site stability
            (needs the O(n^2) matrix; skipped with a message if n is too large).
        max_sites_for_coassociation: skip the co-association matrix above this many
            sites to avoid large memory use (default 6000 -> ~2 x 144 MB).
        reference_run: index of the run whose partition defines each site's
            "cluster" for the per-site score (default 0). Ignored if
            `reference_labels` is given.
        reference_labels: optional full-length array of labels (one per row of df)
            to use as the reference partition instead of a run — useful in
            bootstrap mode, where a single deterministic clustering covers all
            sites while individual runs do not.
        random_state: seed for the seed-generator and the bootstrap sampler
            (default 0) so the whole stability analysis is itself reproducible.
        verbose: if True, print progress and the headline numbers.

    Returns:
        dict with keys:
            "mean_ari": float — mean pairwise ARI across runs (global stability).
            "std_ari": float — standard deviation of the pairwise ARIs.
            "ari_pairwise": np.ndarray — all pairwise ARI values.
            "per_site_stability": pd.Series aligned to df.index, or None if the
                co-association matrix was skipped. Values in [0, 1] (NaN for sites
                absent from the reference partition).
            "mean_site_stability": float or None — mean of per_site_stability.
            "consensus_matrix": np.ndarray (n x n) of co-association fractions, or
                None if skipped. Mostly for plotting / consensus reclustering.
            "labels_per_run": np.ndarray (n_runs x n), with -1 marking sites absent
                from a run (only possible under bootstrap).
    """
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(random_state)
    n = len(df)
    idx_all = np.arange(n)

    # -1 marks "this site was not part of this run" (only happens with bootstrap)
    full_labels = np.full((n_runs, n), -1, dtype=int)

    for r in range(n_runs):
        seed = int(rng.integers(0, 2 ** 31 - 1))
        if bootstrap:
            m = int(round(bootstrap_frac * n))
            sample_idx = np.unique(rng.choice(idx_all, size=m, replace=replace))
            sub = df.iloc[sample_idx]
            labs = np.asarray(cluster_fn(sub, seed))
            full_labels[r, sample_idx] = labs
        else:
            labs = np.asarray(cluster_fn(df, seed))
            full_labels[r, :] = labs
        if verbose:
            print(f"  run {r + 1}/{n_runs} done (seed={seed})")

    # --- Global stability: mean pairwise ARI over the shared sites of each pair ---
    ari_values = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            mask = (full_labels[i] >= 0) & (full_labels[j] >= 0)
            if mask.sum() >= 2:
                ari_values.append(adjusted_rand_score(full_labels[i][mask],
                                                      full_labels[j][mask]))
    ari_values = np.asarray(ari_values, dtype=float)
    mean_ari = float(np.mean(ari_values)) if len(ari_values) else float("nan")
    std_ari = float(np.std(ari_values)) if len(ari_values) else float("nan")

    # --- Per-site stability via the co-association (consensus) matrix ---
    per_site = None
    mean_site_stability = None
    consensus_matrix = None

    if compute_coassociation and n <= max_sites_for_coassociation:
        co = np.zeros((n, n), dtype=np.int32)    # times pair co-clustered
        pair = np.zeros((n, n), dtype=np.int32)  # times pair both present
        for r in range(n_runs):
            present = full_labels[r] >= 0
            pmask = present[:, None] & present[None, :]
            pair += pmask
            same = (full_labels[r][:, None] == full_labels[r][None, :]) & pmask
            co += same
        with np.errstate(invalid="ignore", divide="ignore"):
            consensus_matrix = np.where(pair > 0, co / pair, np.nan)

        # Reference partition: an explicit labelling, else a chosen run.
        if reference_labels is not None:
            ref = np.asarray(reference_labels)
        else:
            ref = full_labels[reference_run]

        per_site_arr = np.full(n, np.nan)
        for i in range(n):
            if ref[i] < 0:
                continue
            mates = np.where(ref == ref[i])[0]
            mates = mates[mates != i]
            if len(mates) == 0:
                continue
            per_site_arr[i] = np.nanmean(consensus_matrix[i, mates])
        per_site = pd.Series(per_site_arr, index=df.index)
        mean_site_stability = float(np.nanmean(per_site_arr))
    elif compute_coassociation and verbose:
        print(f"  Skipping co-association matrix: {n} sites > "
              f"max_sites_for_coassociation={max_sites_for_coassociation}. "
              f"Global ARI still computed.")

    if verbose:
        print(f"\nMean pairwise ARI: {mean_ari:.3f} +/- {std_ari:.3f}")
        if mean_site_stability is not None:
            print(f"Mean per-site stability: {mean_site_stability:.3f}")

    return {"mean_ari": mean_ari,
            "std_ari": std_ari,
            "ari_pairwise": ari_values,
            "per_site_stability": per_site,
            "mean_site_stability": mean_site_stability,
            "consensus_matrix": consensus_matrix,
            "labels_per_run": full_labels,}



# =============================================================================
# Fuzzy c-means (2026-10-14) — used by notebooks/03_clustering/Fuzzy_cmeans_clustering.ipynb
# =============================================================================
#
# Fuzzy c-means (Bezdek 1981) minimises J_m = sum_i sum_k u_ik^m ||x_i - v_k||^2 subject to
# sum_k u_ik = 1. Every site gets a membership in every cluster instead of a single label, which
# suits this data: the response space was measured to be a CONTINUUM (clustering_method_decision.md
# §5), so a site between two prototypes should be scored as in-between, not forced to one side.
# The fuzzifier m > 1 sets how soft the partition is (m -> 1 is k-means; large m -> every
# membership 1/c). Implemented in numpy because scikit-fuzzy is not installed in the env.


def estimate_fuzzifier(n_samples: int,
                       n_dims: int,) -> float:
    """
    Data-driven fuzzifier m, from Schwämmle & Jensen (2010), Bioinformatics 26(22):2841-2848.

    The default m = 2 is too large for low-dimensional, noisy profiles: random data then still
    produce non-uniform memberships, i.e. fuzzy clusters in noise. The formula gives the
    smallest m at which a structureless data set of this size and dimension yields uniform
    memberships (the same estimate as Mfuzz's mestimate()).

    Args:
      n_samples: Number of sites N.
      n_dims: Number of features D (timepoints clustered).

    Returns:
      The estimated fuzzifier m.
    """
    n, d = float(n_samples), float(n_dims)
    return 1.0 + (1418.0 / n + 22.05) * d ** -2 + (12.33 / n + 0.243) * d ** (-0.0406 * np.log(n) - 0.1134)


def fcm_membership(X: np.ndarray,
                   centers: np.ndarray,
                   m: float = 2.0,) -> np.ndarray:
    """
    Fuzzy memberships of points to fixed centres (the FCM membership update).

    u_ik = 1 / sum_j (d_ik / d_ij)^(2/(m-1)). A point sitting exactly on a centre gets
    membership 1 there.

    Args:
      X: Data matrix, n_samples x n_features.
      centers: Cluster centres, n_clusters x n_features.
      m: Fuzzifier (> 1).

    Returns:
      Membership matrix n_samples x n_clusters, rows summing to 1.
    """
    from scipy.spatial.distance import cdist

    sq = np.fmax(cdist(X, centers, metric="sqeuclidean"), 1e-12)
    inv = sq ** (-1.0 / (m - 1.0))
    return inv / inv.sum(axis=1, keepdims=True)


def fuzzy_cmeans(X: np.ndarray,
                 n_clusters: int,
                 m: float = 2.0,
                 max_iter: int = 500,
                 tol: float = 1e-5,
                 n_init: int = 10,
                 random_state: int = 0,) -> dict:
    """
    Fuzzy c-means clustering with several k-means++ initialisations; the best objective wins.

    Args:
      X: Data matrix, n_samples x n_features (no NaN).
      n_clusters: Number of clusters c.
      m: Fuzzifier (> 1); see estimate_fuzzifier.
      max_iter: Maximum iterations per initialisation.
      tol: Stop when the largest membership change is below this.
      n_init: Number of initialisations.
      random_state: Seed for the initialisations.

    Returns:
      Dict with 'centers' (c x d), 'membership' (n x c), 'labels' (argmax membership, n),
      'objective' (J_m of the best run), 'n_iter', 'converged', 'm'.
    """
    from scipy.spatial.distance import cdist
    from sklearn.cluster import kmeans_plusplus

    X = np.asarray(X, dtype=float)
    if np.isnan(X).any():
        raise ValueError("X contains NaN; drop or impute incomplete profiles first.")
    rng = np.random.default_rng(random_state)
    best = None
    for _ in range(n_init):
        centers, _ = kmeans_plusplus(X, n_clusters, random_state=int(rng.integers(2**31 - 1)))
        u = fcm_membership(X, centers, m)
        converged = False
        for iteration in range(1, max_iter + 1):
            um = u ** m
            centers = (um.T @ X) / um.sum(axis=0)[:, None]
            u_new = fcm_membership(X, centers, m)
            delta = np.abs(u_new - u).max()
            u = u_new
            if delta < tol:
                converged = True
                break
        objective = float(((u ** m) * cdist(X, centers, metric="sqeuclidean")).sum())
        if best is None or objective < best["objective"]:
            best = {"centers": centers, "membership": u, "labels": u.argmax(axis=1),
                    "objective": objective, "n_iter": iteration, "converged": converged, "m": m}
    return best


def order_fuzzy_clusters(result: dict,) -> dict:
    """
    Renumber clusters by response shape so plots read in a stable order: by the timepoint of the
    centre's largest |value| (early first), then by the sign of that value (up before down),
    then by amplitude (largest first).

    Args:
      result: Output of fuzzy_cmeans (centre columns in temporal order).

    Returns:
      New dict with centers, membership columns and labels permuted; labels run 0..c-1.
    """
    centers = result["centers"]
    peak = np.abs(centers).argmax(axis=1)
    value = centers[np.arange(len(centers)), peak]
    order = sorted(range(len(centers)), key=lambda k: (peak[k], value[k] < 0, -abs(value[k])))
    out = dict(result)
    out["centers"] = centers[order]
    out["membership"] = result["membership"][:, order]
    out["labels"] = out["membership"].argmax(axis=1)
    return out


def fuzzy_validity_indices(X: np.ndarray,
                           membership: np.ndarray,
                           centers: np.ndarray,
                           m: float = 2.0,
                           silhouette_sample: int = 4000,
                           core_threshold: float = 0.5,
                           random_state: int = 0,) -> dict:
    """
    Partition-quality indices for a fuzzy partition.

    | index | range | better | reads as |
    |---|---|---|---|
    | partition coefficient PC = mean sum_k u^2 | [1/c, 1] | high | how crisp the memberships are |
    | normalised PC = (c PC - 1)/(c - 1) | [0, 1] | high | PC with the 1/c floor removed, comparable across c |
    | normalised partition entropy | [0, 1] | low | uncertainty of the memberships |
    | Xie-Beni = sum u^m d^2 / (n min_{j!=k} ||v_j - v_k||^2) | > 0 | low | compactness / separation |
    | silhouette (crisp labels) | [-1, 1] | high | geometric separation of the argmax partition |
    | fuzzy silhouette (Campello & Hruschka 2006) | [-1, 1] | high | silhouette weighted by (u_1st - u_2nd): confident sites count more |
    | mean max membership, core fraction | [0, 1] | high | share of sites clearly in one cluster |

    PC and entropy fall monotonically with c by construction, so compare them against a
    structureless null of the same c (fcm_kscan), never across c on their own.

    Args:
      X: Data matrix the partition was fitted on.
      membership: n x c memberships.
      centers: c x d centres.
      m: Fuzzifier used.
      silhouette_sample: Silhouettes are O(n^2); computed on this many random sites (None = all).
      core_threshold: A site is 'core' when its largest membership is >= this.
      random_state: Seed for the silhouette subsample.

    Returns:
      Dict of the indices above plus 'n_clusters'.
    """
    from scipy.spatial.distance import cdist, pdist
    from sklearn.metrics import silhouette_samples

    n, c = membership.shape
    pc = float((membership ** 2).sum(axis=1).mean())
    entropy = float(-(membership * np.log(np.fmax(membership, 1e-12))).sum(axis=1).mean())
    sq = cdist(X, centers, metric="sqeuclidean")
    separation = float(pdist(centers, metric="sqeuclidean").min()) if c > 1 else np.nan
    xie_beni = float(((membership ** m) * sq).sum() / (n * separation)) if c > 1 else np.nan

    labels = membership.argmax(axis=1)
    rng = np.random.default_rng(random_state)
    idx = np.arange(n) if silhouette_sample is None or n <= silhouette_sample else rng.choice(n, silhouette_sample, replace=False)
    sil, fuzzy_sil = np.nan, np.nan
    if len(np.unique(labels[idx])) > 1:
        s = silhouette_samples(X[idx], labels[idx])
        top2 = np.sort(membership[idx], axis=1)[:, -2:]
        weight = top2[:, 1] - top2[:, 0]
        sil = float(s.mean())
        fuzzy_sil = float((weight * s).sum() / weight.sum()) if weight.sum() > 0 else np.nan
    max_u = membership.max(axis=1)
    return {"n_clusters": c,
            "partition_coefficient": pc,
            "normalised_pc": (c * pc - 1) / (c - 1) if c > 1 else np.nan,
            "normalised_entropy": entropy / np.log(c) if c > 1 else np.nan,
            "xie_beni": xie_beni,
            "silhouette": sil,
            "fuzzy_silhouette": fuzzy_sil,
            "mean_max_membership": float(max_u.mean()),
            "core_fraction": float((max_u >= core_threshold).mean()),}


def gaussian_null_data(X: np.ndarray,
                       random_state: int = 0,) -> np.ndarray:
    """
    Structureless null with the same mean and covariance as X (a single Gaussian).

    It keeps everything a clustering index can be fooled by (dimension, scale, correlation
    between timepoints) and removes only the grouping, so index(data) - index(null) is the part
    of the score that reflects actual cluster structure.

    Args:
      X: Data matrix.
      random_state: Seed.

    Returns:
      Array of the same shape as X.
    """
    rng = np.random.default_rng(random_state)
    return rng.multivariate_normal(X.mean(axis=0), np.cov(X, rowvar=False), size=X.shape[0])


def fcm_kscan(X: np.ndarray,
              ks,
              m: float = 2.0,
              n_init: int = 5,
              n_seeds: int = 5,
              null: bool = True,
              silhouette_sample: int = 4000,
              random_state: int = 0,) -> pd.DataFrame:
    """
    Scan the number of clusters: validity indices, seed stability and a structureless null.

    Args:
      X: Data matrix.
      ks: Iterable of cluster numbers.
      m: Fuzzifier.
      n_init: Initialisations per fit.
      n_seeds: Independent fits per k for the stability estimate (mean pairwise ARI of the
        argmax labels; 1.0 = every seed finds the same partition).
      null: Also fit the Gaussian null (gaussian_null_data) at every k; its indices are added
        with a 'null_' prefix.
      silhouette_sample: Passed to fuzzy_validity_indices.
      random_state: Base seed.

    Returns:
      DataFrame, one row per k: the indices of fuzzy_validity_indices, 'objective',
      'stability_ari', and the null_ columns when null=True.
    """
    from itertools import combinations
    from sklearn.metrics import adjusted_rand_score

    X_null = gaussian_null_data(X, random_state) if null else None
    rows = []
    for k in ks:
        fits = [fuzzy_cmeans(X, k, m=m, n_init=n_init, random_state=random_state + s) for s in range(n_seeds)]
        best = min(fits, key=lambda f: f["objective"])
        row = fuzzy_validity_indices(X, best["membership"], best["centers"], m,
                                     silhouette_sample=silhouette_sample, random_state=random_state)
        row["objective"] = best["objective"]
        aris = [adjusted_rand_score(a["labels"], b["labels"]) for a, b in combinations(fits, 2)]
        row["stability_ari"] = float(np.mean(aris)) if aris else np.nan
        if null:
            fit = fuzzy_cmeans(X_null, k, m=m, n_init=n_init, random_state=random_state)
            for key, value in fuzzy_validity_indices(X_null, fit["membership"], fit["centers"], m,
                                                     silhouette_sample=silhouette_sample,
                                                     random_state=random_state).items():
                if key != "n_clusters":
                    row[f"null_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows).set_index("n_clusters")


def fcm_kscan_excess(scan: pd.DataFrame,
                     indices=("normalised_pc", "fuzzy_silhouette", "silhouette", "core_fraction"),) -> pd.DataFrame:
    """
    Data minus structureless null, per index and k: the part of each score due to cluster structure.

    Every index here improves for ANY data as the partition adapts to it, and PC / entropy move
    monotonically with c. The excess over a covariance-matched Gaussian is what distinguishes
    "these clusters exist" from "the algorithm cut a continuum".

    Args:
      scan: Output of fcm_kscan with null=True.
      indices: Indices to report (higher = better for all of these).

    Returns:
      DataFrame indexed by k with one '<index>_excess' column per index.
    """
    return pd.DataFrame({f"{i}_excess": scan[i] - scan[f"null_{i}"] for i in indices if f"null_{i}" in scan.columns})


def fcm_subsample_stability(X: np.ndarray,
                            reference: dict,
                            frac: float = 0.8,
                            n_rep: int = 20,
                            n_init: int = 5,
                            random_state: int = 0,) -> dict:
    """
    Subsampling stability of a fuzzy partition: refit on random subsets, map every site with the
    refitted centres, and compare with the reference partition.

    Two readouts: the ARI of the argmax labels per repetition (whole partition), and the
    clusterwise Jaccard of Hennig (2007) — for each reference cluster, the best Jaccard overlap
    with any refitted cluster, averaged over repetitions. Rule of thumb from Hennig: < 0.5
    dissolved, 0.6-0.75 pattern but uncertain membership, > 0.85 highly stable.

    Args:
      X: Data matrix.
      reference: The fuzzy_cmeans result being assessed.
      frac: Fraction of sites in each subsample.
      n_rep: Number of repetitions.
      n_init: Initialisations per refit.
      random_state: Seed.

    Returns:
      Dict with 'ari' (array, one per repetition) and 'cluster_jaccard' (DataFrame indexed by
      reference cluster: mean, min, max Jaccard).
    """
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(random_state)
    k = reference["centers"].shape[0]
    ref = reference["labels"]
    aris, jaccards = [], []
    for rep in range(n_rep):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        fit = fuzzy_cmeans(X[idx], k, m=reference["m"], n_init=n_init, random_state=random_state + rep + 1)
        labels = fcm_membership(X, fit["centers"], reference["m"]).argmax(axis=1)
        aris.append(adjusted_rand_score(ref, labels))
        row = []
        for cluster in range(k):
            a = ref == cluster
            row.append(max(((a & (labels == j)).sum() / max((a | (labels == j)).sum(), 1)) for j in range(k)))
        jaccards.append(row)
    jaccards = np.array(jaccards)
    table = pd.DataFrame({"mean": jaccards.mean(axis=0), "min": jaccards.min(axis=0), "max": jaccards.max(axis=0)},
                         index=pd.Index(range(k), name="cluster"))
    return {"ari": np.array(aris), "cluster_jaccard": table}

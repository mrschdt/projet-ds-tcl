"""Clustering helpers for the TCL tramway project (DBSCAN on a precomputed distance matrix).

Moved out of the main notebook so that notebooks 03 (models) and 04 (evaluation) share
the same code.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from plotting import plot_labelled_stations

__all__ = ["estimate_epsilon", "evaluate_clustering", "plot_dbscan_clusters"]


def estimate_epsilon(X, min_samples=5, plot=False):
    """Estimate the DBSCAN eps with the k-distance curve and a maximum-distance-to-chord elbow.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_samples)
        Precomputed distance matrix.
    min_samples : int, default=5
        The DBSCAN min_samples the estimate is made for.
    plot : bool, default=False
        Draw the k-distance curve and the detected elbow.

    Returns
    -------
    epsilon : float
    """
    X = np.asarray(X)

    # 1. k-distances. With metric="precomputed" the point itself is returned first, at
    #    distance 0, so the last of the min_samples columns is the k-distance we want.
    neighbours = NearestNeighbors(n_neighbors=min_samples, metric="precomputed").fit(X)
    distances, _ = neighbours.kneighbors(X)
    k_distances = np.sort(distances[:, -1])

    n_points = len(k_distances)
    indices = np.arange(n_points)

    # 2. the chord joining the two ends of the curve
    line_start = np.array([0.0, k_distances[0]])
    line_end = np.array([float(n_points - 1), k_distances[-1]])
    line_vec = line_end - line_start
    line_vec /= np.linalg.norm(line_vec)

    # 3. distance from each point of the curve to that chord
    vec_from_start = np.vstack([indices, k_distances]).T - line_start
    scalar_projection = vec_from_start @ line_vec
    projection = np.outer(scalar_projection, line_vec)
    distance_to_line = np.linalg.norm(vec_from_start - projection, axis=1)

    # 4. the elbow
    knee_index = int(np.argmax(distance_to_line))
    epsilon = float(k_distances[knee_index])

    if plot:
        plt.figure(figsize=(6, 4))
        plt.plot(indices, k_distances, label="k-distances")
        plt.axhline(epsilon, color="red", linestyle="--", label=f"eps = {epsilon:.3f}")
        plt.scatter([knee_index], [epsilon], color="red", zorder=5)
        plt.xlabel("Points, sorted by their k-distance")
        plt.ylabel(f"Distance to the {min_samples}-th neighbour")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return epsilon


def evaluate_clustering(X, labels, metric="euclidean"):
    """Evaluate a clustering with internal validation indices.

    Points labelled -1 (DBSCAN noise) are excluded before scoring.

    Parameters
    ----------
    X : array-like
        The (n_samples, n_features) data, or the (n_samples, n_samples) distance matrix
        when ``metric="precomputed"``.
    labels : array-like of shape (n_samples,)
        Cluster labels, -1 meaning noise.
    metric : {"euclidean", "precomputed"}, default="euclidean"
        How to read ``X``.

    Returns
    -------
    scores : dict
        Always 'n_clusters' and 'n_noise'; plus 'silhouette' and (only when
        metric != "precomputed") 'davies_bouldin' when at least two clusters remain.
    """
    labels = np.asarray(labels)
    X = np.asarray(X)

    is_noise = labels == -1
    n_clusters = len(set(labels[~is_noise].tolist()))
    scores = {"n_clusters": n_clusters, "n_noise": int(is_noise.sum())}

    if n_clusters < 2:
        return scores  # both indices are undefined with fewer than two clusters

    keep = ~is_noise
    X_kept = X[np.ix_(keep, keep)] if metric == "precomputed" else X[keep]
    labels_kept = labels[keep]

    scores["silhouette"] = round(float(silhouette_score(X_kept, labels_kept, metric=metric)), 3)
    if metric != "precomputed":
        # Davies-Bouldin is defined through centroids, so it needs the coordinates.
        scores["davies_bouldin"] = round(float(davies_bouldin_score(X_kept, labels_kept)), 3)

    return scores


def plot_dbscan_clusters(distance_matrix, station_coordinates, eps, min_samples, basemap=True):
    """Run DBSCAN on a precomputed distance matrix and map the resulting clusters.

    Parameters
    ----------
    distance_matrix : ndarray of shape (n_stations, n_stations)
    station_coordinates : GeoDataFrame
        Stations, **in the same order as the rows of the distance matrix**.
    eps, min_samples : DBSCAN parameters.
    basemap : bool, default=True
        Try to draw a background map.

    Returns
    -------
    stations : GeoDataFrame
        Copy of ``station_coordinates`` with an extra 'label' column.
    """
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")
    labels = dbscan.fit_predict(np.asarray(distance_matrix))

    stations = station_coordinates.copy()
    stations["label"] = labels

    n_clusters = len(set(labels) - {-1})
    plot_labelled_stations(
        stations,
        title=f"DBSCAN, eps = {eps:.3f}, min_samples = {min_samples} "
              f"({n_clusters} clusters, {int((labels == -1).sum())} noise)",
        basemap=basemap,
    )
    return stations

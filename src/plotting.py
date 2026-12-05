"""Plotting helpers for the TP 4 clustering practical (DS-PAP).

The functions in this module are provided so that the notebook can stay focused on
clustering rather than on Matplotlib boilerplate:

* ``plotting_k_mean``          : animation-like figure of the first K-means iterations.
* ``plotting_dbscan``          : animation-like figure of the DBSCAN expansion steps.
* ``cluster_visualisation``    : matrix view (days x hours) of a cluster label per hour.
* ``cluster_colors`` /
  ``cluster_legend``           : consistent colours for cluster labels, noise included.
* ``add_basemap_if_available`` : optional contextily background map.
* ``plot_labelled_stations``   : map of the Velo'v stations coloured by cluster label.

Tested with matplotlib 3.10, numpy 2.x, pandas 2.3 / 3.0, scikit-learn 1.7 / 1.8.
"""

from __future__ import annotations

import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from sklearn.datasets import make_blobs
from sklearn.neighbors import NearestNeighbors

__all__ = [
    "get_cmap",
    "cluster_colors",
    "cluster_legend",
    "cluster_visualisation",
    "plotting_dbscan",
    "plotting_k_mean",
    "add_basemap_if_available",
    "plot_labelled_stations",
]

#: Colour used for the DBSCAN noise label (-1).
NOISE_COLOR = (0.65, 0.65, 0.65, 1.0)

#: Categorical palette, in a fixed order validated for colour-vision deficiencies
#: (adjacent pairs). Used for up to eight clusters; beyond that a colormap takes over.
CATEGORICAL_PALETTE = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]


def get_cmap(name: str, n_colors: int | None = None):
    """Return a colormap, optionally resampled to ``n_colors`` discrete colours.

    ``matplotlib.cm.get_cmap`` was deprecated in Matplotlib 3.7 and removed in 3.9;
    this helper uses the current API and therefore works on every recent version.
    """
    cmap = matplotlib.colormaps[name]
    if n_colors is None:
        return cmap
    return cmap.resampled(max(int(n_colors), 1))


def cluster_colors(labels, cmap_name: str | None = None):
    """Map cluster labels to colours.

    Cluster labels do not have to start at 0 or be contiguous, and the DBSCAN noise
    label ``-1`` always receives the same neutral grey. Returning an explicit
    ``{label: colour}`` dictionary avoids the classic ``BoundaryNorm`` off-by-one
    problem that appears when a clustering happens to contain no noise points.

    Parameters
    ----------
    labels : array-like
        Cluster labels.
    cmap_name : str, optional
        Name of a qualitative Matplotlib colormap. By default the clusters take the
        colours of ``CATEGORICAL_PALETTE`` in order, and ``"tab20"`` is used only when
        there are more clusters than palette colours.

    Returns
    -------
    color_of : dict
        Mapping ``label -> RGBA colour``.
    unique_labels : list
        Sorted list of the distinct labels.
    """
    labels = np.asarray(labels)
    unique_labels = sorted({int(value) for value in labels.tolist()})
    real_labels = [value for value in unique_labels if value != -1]
    if cmap_name is None and len(real_labels) <= len(CATEGORICAL_PALETTE):
        color_of = {label: to_rgba(CATEGORICAL_PALETTE[index]) for index, label in enumerate(real_labels)}
    else:
        base = get_cmap(cmap_name or "tab20", len(real_labels))
        color_of = {label: base(index) for index, label in enumerate(real_labels)}
    if -1 in unique_labels:
        color_of[-1] = NOISE_COLOR
    return color_of, unique_labels


def cluster_legend(ax, color_of, title: str = "Cluster label", max_entries: int = 25):
    """Add a legend listing the cluster labels of ``color_of`` to ``ax``."""
    labels = sorted(color_of)
    truncated = len(labels) > max_entries
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_of[label],
            markersize=6,
            label="noise (-1)" if label == -1 else str(label),
        )
        for label in labels[:max_entries]
    ]
    if truncated:
        handles.append(
            plt.Line2D([0], [0], marker="", color="w", label=f"... (+{len(labels) - max_entries} more)")
        )
    ax.legend(
        handles=handles,
        title=title,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
        title_fontsize=9,
    )


def cluster_visualisation(pivoted_labels, cmap_name: str = "Spectral", figsize=(7, 7)):
    """Display a ``days x hours`` table of cluster labels as a colour matrix.

    Parameters
    ----------
    pivoted_labels : pandas.DataFrame
        Rows are dates, columns are hours, values are cluster labels.
    cmap_name : str, default="Spectral"
        Colormap used by ``matshow``.
    figsize : tuple, default=(7, 7)
        Figure size in inches.
    """
    table = pivoted_labels.sort_index()  # a sorted copy: the caller's frame is left untouched

    fig, ax = plt.subplots(figsize=figsize)
    image = ax.matshow(table.values, cmap=cmap_name)
    ax.xaxis.set_ticks_position("bottom")

    col_labels = list(table.columns)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(
        [col_labels[i] if i % 2 == 1 else "" for i in range(len(col_labels))], rotation=90
    )

    row_labels = list(table.index)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(
        [
            row_labels[i] if (i % 2 == 0 or i == len(row_labels) - 1) else ""
            for i in range(len(row_labels))
        ]
    )

    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Date")
    fig.colorbar(image, ax=ax, shrink=0.7, label="Cluster label")
    plt.tight_layout()
    plt.show()


def plotting_dbscan(eps=0.8, min_samples=5, seed=42, num_points=100, max_frames=None):
    """Illustrate how DBSCAN grows its clusters, one expansion step per panel.

    Three Gaussian blobs are generated, then a didactic (deliberately simplified)
    version of DBSCAN is run on them. Each panel shows the labels after one more
    expansion step: grey = not visited yet, black = noise, colours = clusters.

    Parameters
    ----------
    eps : float, default=0.8
        Neighbourhood radius.
    min_samples : int, default=5
        Number of points (the point itself included) needed to make a point a core point.
    seed : int, default=42
        Seed of the random generator, so that the figure is reproducible.
    num_points : int, default=100
        Number of points per blob.
    max_frames : int or None, default=None
        Maximum number of panels to draw. ``None`` draws every step, which can be slow.
    """
    rng = np.random.default_rng(seed)
    centers = [[0, 0], [2.5, 0], [1.3, 1.3]]
    data, _ = make_blobs(
        n_samples=num_points * len(centers),
        centers=centers,
        cluster_std=0.5,
        random_state=seed,
    )
    del rng  # make_blobs already carries the seed; kept explicit for readability

    # 0 = not visited, -1 = noise, >0 = cluster id
    labels = np.zeros(len(data), dtype=int)
    cluster_id = 0
    steps: list[tuple[np.ndarray, str]] = []
    cluster_colors_map: dict[int, tuple] = {}

    neighbourhoods = (
        NearestNeighbors(radius=eps).fit(data).radius_neighbors(data, return_distance=False)
    )

    for index in range(len(data)):
        if labels[index] != 0:
            continue

        neighbours = neighbourhoods[index]
        if len(neighbours) >= min_samples:
            cluster_id += 1
            cluster_colors_map[cluster_id] = plt.cm.tab10((cluster_id - 1) % 10)
            cluster_points = {index}
            to_expand = set(neighbours.tolist())
            labels[list(to_expand)] = cluster_id
            cluster_points.update(to_expand)
            steps.append((labels.copy(), f"Cluster {cluster_id}: seed neighbourhood"))

            iteration = 0
            while to_expand:
                current_points = to_expand.copy()
                to_expand.clear()
                iteration += 1
                for point in current_points:
                    if labels[point] != cluster_id:
                        continue
                    point_neighbours = neighbourhoods[point]
                    if len(point_neighbours) >= min_samples:  # only core points expand
                        unvisited = set(point_neighbours[labels[point_neighbours] == 0].tolist())
                        labels[list(unvisited)] = cluster_id
                        to_expand.update(unvisited)
                        cluster_points.update(unvisited)
                if to_expand:
                    steps.append((labels.copy(), f"Cluster {cluster_id}: expansion {iteration}"))
        else:
            labels[index] = -1  # not a core point and not reached yet -> noise for now

    # Points still at 0 were never visited (cannot happen here, kept for safety).
    labels[labels == 0] = -1
    steps.append((labels.copy(), "Final labelling"))

    n_steps = len(steps) if max_frames is None else min(len(steps), max_frames)
    n_cols = 5
    n_rows = (n_steps + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), squeeze=False)
    axes = axes.flatten()

    for panel, (labels_step, title) in enumerate(steps[:n_steps]):
        ax = axes[panel]
        colors = [
            to_rgba("black")
            if label == -1
            else (to_rgba("lightgrey") if label == 0 else cluster_colors_map[label])
            for label in labels_step
        ]
        ax.scatter(data[:, 0], data[:, 1], c=colors, s=10)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    for unused in range(n_steps, len(axes)):
        axes[unused].axis("off")

    fig.suptitle(f"DBSCAN step by step (eps={eps}, min_samples={min_samples})", y=1.0)
    plt.tight_layout()
    plt.show()


def plotting_k_mean(nb_centroids=4, seed=42, num_points=100):
    """Illustrate the first five K-means iterations on three Gaussian blobs.

    The initial centroids are taken to be the first ``nb_centroids`` data points, which
    all belong to the same blob. The figure therefore also shows how sensitive Lloyd's
    algorithm is to a poor initialisation - this is exactly what ``n_init`` and
    ``init="k-means++"`` are for in scikit-learn.

    Parameters
    ----------
    nb_centroids : int, default=4
        Number of centroids K.
    seed : int, default=42
        Seed of the random generator.
    num_points : int, default=100
        Number of points per blob.
    """
    if num_points < nb_centroids:
        raise ValueError(f"num_points ({num_points}) must be >= nb_centroids ({nb_centroids})")

    rng = np.random.default_rng(seed)
    cluster_centers = np.array([[0, 0], [4, 0], [2.5, 4]])
    data = np.vstack([rng.standard_normal((num_points, 2)) + center for center in cluster_centers])

    centroids = data[:nb_centroids, :].copy()

    n_iter = 5
    fig, axes = plt.subplots(1, n_iter, figsize=(3 * n_iter, 4))
    for step in range(n_iter):
        distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)

        axes[step].scatter(data[:, 0], data[:, 1], c=labels, cmap="tab10", vmin=0, vmax=9, s=10)
        axes[step].scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=120)
        axes[step].set_title("Initial assignment" if step == 0 else f"Iteration {step}")
        axes[step].set_xticks([])
        axes[step].set_yticks([])

        # Update the centroids; an empty cluster keeps its previous centroid.
        centroids = np.array(
            [
                data[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
                for k in range(nb_centroids)
            ]
        )

    fig.suptitle(f"K-means iterations (K={nb_centroids})", y=1.02)
    plt.tight_layout()
    plt.show()


#: Remembers whether tiles could be downloaded, so that a failing network is reported once.
_BASEMAP_STATE: dict[str, bool | None] = {"available": None}


def add_basemap_if_available(ax, crs, source=None, attribution_size=6) -> bool:
    """Add a contextily background map to ``ax``, or silently continue without one.

    Downloading map tiles requires an internet connection (and some providers now also
    require an API key). The practical must work offline, so a failure is reported once
    and the figure is drawn without a background.

    Returns
    -------
    bool
        ``True`` if a basemap was added.
    """
    if _BASEMAP_STATE["available"] is False:
        return False
    try:
        import contextily as ctx
    except ImportError:
        _BASEMAP_STATE["available"] = False
        print("[basemap] contextily is not installed - drawing without a background map.")
        return False

    if source is None:
        # OpenStreetMap.Mapnik needs no API key; CartoDB tiles now do.
        source = ctx.providers.OpenStreetMap.Mapnik
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ctx.add_basemap(ax, crs=crs, source=source, attribution_size=attribution_size)
    except Exception as exc:  # network error, HTTP error, missing API key...
        _BASEMAP_STATE["available"] = False
        print(f"[basemap] tiles unavailable ({type(exc).__name__}) - drawing without a background map.")
        return False
    _BASEMAP_STATE["available"] = True
    return True


def plot_labelled_stations(
    stations,
    label_column: str = "label",
    title: str = "",
    basemap: bool = True,
    markersize: int = 12,
    figsize=(7, 7),
    ax=None,
):
    """Plot the Velo'v stations coloured by cluster label.

    Parameters
    ----------
    stations : geopandas.GeoDataFrame
        Must contain ``label_column`` and either a geometry with a CRS, or the two
        columns ``longitude`` and ``latitude``.
    label_column : str, default="label"
        Column holding the cluster labels (``-1`` is understood as noise).
    title : str
        Figure title.
    basemap : bool, default=True
        Try to draw an OpenStreetMap background (ignored when tiles are unreachable).
    markersize : int, default=12
        Marker area.
    figsize : tuple, default=(7, 7)
        Figure size, ignored when ``ax`` is given.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    color_of, _ = cluster_colors(stations[label_column].values)
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=figsize)

    use_webmercator = basemap and getattr(stations, "crs", None) is not None
    if use_webmercator:
        projected = stations.to_crs(epsg=3857)
        x_values, y_values = projected.geometry.x, projected.geometry.y
        plot_crs = projected.crs
    else:
        x_values, y_values = stations["longitude"], stations["latitude"]
        plot_crs = None

    ax.scatter(
        x_values,
        y_values,
        c=[color_of[int(label)] for label in stations[label_column]],
        s=markersize,
    )
    if use_webmercator:
        add_basemap_if_available(ax, crs=plot_crs)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

    ax.set_title(title)
    cluster_legend(ax, color_of)
    if created:
        plt.tight_layout()
        plt.show()
    return ax

"""Small utilities for the TP 4 clustering practical (DS-PAP)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

__all__ = ["find_data_dir", "read_velov_trips", "sort_distance_and_stations"]


#: Files the practical expects to find under the Velo'v data directory.
EXPECTED_LAYOUT = """    <data directory>/
        VELO-LYON/
            Trajets VELOV 2019/VELOV_TRAJETS_2019_T1.csv
            locations/pvo_patrimoine_voirie.pvostationvelov.json"""


def find_data_dir(explicit: str | os.PathLike | None = None, start: str | os.PathLike | None = None) -> Path:
    """Locate the Velo'v data directory without hard-coding anyone's machine.

    The data files are too large to ship with the notebook, so they are looked up, in
    order, in:

    1. ``explicit``, when the argument is given;
    2. the ``VELOV_DATA_DIR`` environment variable;
    3. ``./data`` next to the notebook;
    4. ``../donnees`` (data kept beside the practical);
    5. ``../../../class_03_networks_and_spatial_data/tp3/donnees`` (course layout,
       the same archive already used in TP 3).

    Parameters
    ----------
    explicit : path-like, optional
        Directory to use instead of searching.
    start : path-like, optional
        Directory the relative candidates are resolved from. Defaults to the current
        working directory, which for a notebook is the directory it was opened in.

    Returns
    -------
    pathlib.Path
        The directory that contains the ``VELO-LYON`` folder.

    Raises
    ------
    FileNotFoundError
        If none of the candidates contains the expected layout.
    """
    base = Path(start).resolve() if start is not None else Path.cwd().resolve()

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    env_value = os.environ.get("VELOV_DATA_DIR")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates += [
        base / "data",
        base / ".." / "donnees",
        base / ".." / ".." / ".." / "class_03_networks_and_spatial_data" / "tp3" / "donnees",
    ]

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (resolved / "VELO-LYON").is_dir():
            return resolved

    searched = "\n".join(f"      - {candidate.expanduser().resolve()}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find the Velo'v data directory.\n"
        "Expected layout:\n"
        f"{EXPECTED_LAYOUT}\n"
        "Searched in:\n"
        f"{searched}\n"
        "Set the VELOV_DATA_DIR environment variable, or pass the directory explicitly:\n"
        '      DATA_DIR = find_data_dir("/path/to/donnees")'
    )


def read_velov_trips(csv_path: str | os.PathLike, verbose: bool = True) -> pd.DataFrame:
    """Read one quarterly Velo'v trip file into a DataFrame with short English names.

    The raw files are semicolon-separated, Latin-1 encoded, and their headers are long
    French labels; the six columns are renamed on the fly to
    ``id_sortie, Borne sortie, date_sortie, id_retour, Borne retour, date_retour``
    (the names used throughout the practical).

    Parameters
    ----------
    csv_path : path-like
        Path of one ``VELOV_TRAJETS_<year>_T<quarter>.csv`` file.
    verbose : bool, default=True
        Print the file being read and the resulting shape.

    Returns
    -------
    pandas.DataFrame
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Velo'v trip file not found: {csv_path}")
    if verbose:
        print(f"Reading {csv_path.name} ...")
    trips = pd.read_csv(
        csv_path,
        sep=";",
        encoding="ISO-8859-1",
        header=0,
        names=["id_sortie", "Borne sortie", "date_sortie", "id_retour", "Borne retour", "date_retour"],
    )
    if verbose:
        print(f"  -> {trips.shape[0]:,} trips, {trips.shape[1]} columns")
    return trips


def sort_distance_and_stations(df_distance, station_coordinates, id_column: str = "idstation"):
    """Restrict a distance matrix and a station table to their common stations.

    The distance matrix is built from the demand profiles, which only cover the stations
    that were used during the study period; the station table comes from the Velo'v
    inventory, which lists every station. Neither set contains the other, so both are
    reduced to their intersection and put in the *same order* - clustering a precomputed
    distance matrix and then attaching coordinates row by row is only correct when the
    two objects are aligned.

    Parameters
    ----------
    df_distance : pandas.DataFrame
        Square distance matrix indexed by station id on both axes. A leftover
        ``MultiIndex`` level (as produced by ``unstack``) is dropped automatically.
    station_coordinates : geopandas.GeoDataFrame
        Station table containing ``id_column``.
    id_column : str, default="idstation"
        Name of the station identifier column in ``station_coordinates``.

    Returns
    -------
    df_distance : pandas.DataFrame
        Square matrix restricted to the common stations, in the order of the returned
        station table.
    new_station_coordinates : geopandas.GeoDataFrame
        Station table restricted to the common stations.
    """
    df_distance = df_distance.copy()
    if isinstance(df_distance.index, pd.MultiIndex):
        df_distance.index = df_distance.index.droplevel(0)
    if isinstance(df_distance.columns, pd.MultiIndex):
        df_distance.columns = df_distance.columns.droplevel(0)

    if list(df_distance.index) != list(df_distance.columns):
        raise ValueError("df_distance must be a square matrix with identical index and columns")
    if id_column not in station_coordinates.columns:
        raise KeyError(f"'{id_column}' is missing from station_coordinates")

    profile_ids = set(df_distance.index)
    new_station_coordinates = station_coordinates[
        station_coordinates[id_column].isin(profile_ids)
    ].copy()
    kept_ids = new_station_coordinates[id_column].to_numpy()
    if len(kept_ids) == 0:
        raise ValueError(
            "No station is present both in the distance matrix and in the station table; "
            "check that the station identifiers have the same type on both sides."
        )

    df_distance = df_distance.loc[kept_ids, kept_ids]
    assert list(df_distance.index) == list(kept_ids), "distance matrix and stations are misaligned"
    return df_distance, new_station_coordinates

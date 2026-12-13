# MERci/acquisition/data_organization.py
"""
Build the MERlin ``data_organization_*.csv`` from a frame table and a
round–bit–color mapping.

The data-organization file tells MERlin where to find each bit's images:
which files to open, which frames correspond to each z-slice, and which
frame carries the fiducial (bead) reference.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd


# ── Public API ─────────────────────────────────────────────────────────────────

def create_data_organization(
    bits_frame_table:  Union[pd.DataFrame, Dict[int, pd.DataFrame]],
    cells_frame_table: pd.DataFrame,
    round_bit_color:   List[Tuple[int, int, int]],
    readouts:          pd.DataFrame,
    bits_series:       str,
    cells_series:      str,
    include_dapi:      bool = True,
    dapi_bit_number:   int  = 47,
    sequential_gene_names: Optional[Dict[int, str]] = None,
    readout_name_overrides: Optional[Dict[int, str]] = None,
    adaptors:          Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build the MERlin data-organization DataFrame.

    Parameters
    ----------
    bits_frame_table  : frame table for bits rounds (from ``metadata/frame-table-*.csv``):
                        one DataFrame shared by every round, or
                        ``{round_1indexed: DataFrame}`` when rounds were imaged
                        with different recipes (see
                        ``dave.round_frame_tables``, which reads them from
                        ``round_info.csv``). A round missing from the dict
                        raises.
    cells_frame_table : frame table for the cells round
    round_bit_color   : list of ``(round_1indexed, bit_number, color_nm)`` tuples.
                        ``bit_number`` is only a row identifier here — MERlin's
                        own ``DataOrganization`` never reads the ``bitNumber``
                        column (confirmed directly against its source: barcode
                        bit <-> data-channel matching goes entirely through
                        ``readoutName`` string equality against the codebook's
                        ``bit_names``). It doesn't need to be unused elsewhere
                        in ``readouts.csv``/any codebook unless this bit's
                        ``readoutName`` also comes from there (i.e. isn't in
                        ``readout_name_overrides``).
    readouts          : readouts.csv DataFrame; must have columns
                        ``"Bit number"`` and ``"Probe name"`` (e.g. ``"RS0015"``).
                        ``readoutName`` is built from the bare probe name, not
                        ``"Name"`` (which carries a ``bN-`` prefix, e.g.
                        ``"b1-RS0015"``) — MERlin's
                        ``DataOrganization.get_data_channel_for_bit`` matches
                        codebook bit names exactly and codebooks use the bare
                        name.
    bits_series       : series pattern for bits, e.g. ``"hal-mf3_01_{fov:03d}"``
    cells_series      : series pattern for cells, e.g. ``"hal-mf3-cells_{fov:03d}"``
    include_dapi      : whether to append a DAPI row from the cells frame table
    dapi_bit_number   : bit number assigned to DAPI (default 47)
    sequential_gene_names : optional ``{bit_number: gene_name}`` map for
                        sequential (non-barcode) bits — e.g. ``{17: "S100a9"}``.
                        Bits present in this map get that gene name as their
                        ``channelName`` (so downstream MERlin sequential-bit
                        tasks like ``SmfishSignal``/``SumSignal`` can reference
                        them by gene); any bit absent from the map (including
                        all bits when this is ``None``) keeps the default
                        ``bitNN`` channelName, unchanged from before.
    readout_name_overrides : optional ``{bit_number: probe_name}`` map — bits
                        present here get that literal string as their
                        ``readoutName`` instead of the ``readouts.csv``
                        bit-number lookup (e.g. an immuno channel physically
                        hybridized with an NDB-series adaptor rather than an
                        RS-series readout). Every override value must appear
                        in ``readouts["Probe name"]`` or ``adaptors["Name"]``
                        (see below) — this is a real-value check, not a
                        formatting one, to catch a typo'd/unregistered probe
                        name before it's written into a production config.
    adaptors          : optional second probe-name catalog (e.g.
                        ``data/ndb_adaptors.csv``, must have a ``"Name"``
                        column) — consulted only to validate
                        ``readout_name_overrides`` values that aren't in
                        ``readouts.csv`` (e.g. NDB-series adaptors, which
                        have no ``"Bit number"`` column of their own and so
                        can't be looked up positionally the way RS-series
                        readouts are).

    Returns
    -------
    pd.DataFrame with the 14 MERlin data-organization columns.
    """
    bits_image_type  = _series_to_image_type(bits_series)
    bits_regexp      = _series_to_regexp(bits_series)
    cells_image_type = _series_to_image_type(cells_series)
    cells_regexp     = _series_to_regexp(cells_series)
    per_round_tables = isinstance(bits_frame_table, dict)
    fid_frame_cells  = _fiducial_frame(cells_frame_table)

    readout_name_map = dict(
        zip(readouts["Bit number"].astype(int), readouts["Probe name"].astype(str))
    )

    if readout_name_overrides:
        known_names = set(readouts["Probe name"].astype(str))
        if adaptors is not None:
            known_names |= set(adaptors["Name"].astype(str))
        unknown = {bit: name for bit, name in readout_name_overrides.items()
                   if name not in known_names}
        if unknown:
            raise ValueError(
                f"readout_name_overrides has probe name(s) not found in "
                f"readouts.csv{'/adaptors' if adaptors is not None else ''}: "
                f"{unknown} -- check for a typo, or pass the right catalog "
                f"as `adaptors`."
            )

    rows: list[dict] = []

    for round_1idx, bit, color_nm in round_bit_color:
        if per_round_tables:
            if round_1idx not in bits_frame_table:
                raise KeyError(f"No frame table for round {round_1idx} "
                               f"(rounds with one: {sorted(bits_frame_table)}).")
            ft_bits = bits_frame_table[round_1idx]
        else:
            ft_bits = bits_frame_table
        readout_name = (readout_name_overrides or {}).get(bit, readout_name_map.get(bit))
        if readout_name is None:
            raise KeyError(
                f"No readout probe for bit {bit}: not in readouts.csv and no "
                f"readout_name_overrides entry given for it."
            )
        rows.append({
            "readoutName":         readout_name,
            "channelName":         (sequential_gene_names or {}).get(bit, f"bit{bit:02d}"),
            "imageType":           bits_image_type,
            "imageRegExp":         bits_regexp,
            "bitNumber":           bit,
            "imagingRound":        round_1idx,
            "color":               color_nm,
            "frame":               _frames_for_color(ft_bits, color_nm),
            "zPos":                _zpos_for_color(ft_bits, color_nm),
            "fiducialImageType":   bits_image_type,
            "fiducialRegExp":      bits_regexp,
            "fiducialImagingRound": round_1idx,
            "fiducialFrame":       _fiducial_frame(ft_bits),
            "fiducialColor":       488,
        })

    if include_dapi:
        rows.append({
            "readoutName":         "DAPI",
            "channelName":         "DAPI",
            "imageType":           cells_image_type,
            "imageRegExp":         cells_regexp,
            "bitNumber":           dapi_bit_number,
            "imagingRound":        -1,
            "color":               405,
            "frame":               _frames_for_color(cells_frame_table, 405),
            "zPos":                _zpos_for_color(cells_frame_table, 405),
            "fiducialImageType":   cells_image_type,
            "fiducialRegExp":      cells_regexp,
            "fiducialImagingRound": -1,
            "fiducialFrame":       fid_frame_cells,
            "fiducialColor":       488,
        })

    cols = [
        "readoutName", "channelName", "imageType", "imageRegExp",
        "bitNumber", "imagingRound", "color", "frame", "zPos",
        "fiducialImageType", "fiducialRegExp", "fiducialImagingRound",
        "fiducialFrame", "fiducialColor",
    ]
    return pd.DataFrame(rows, columns=cols)


# ── Internal helpers ────────────────────────────────────────────────────────────

def _frames_for_color(ft: pd.DataFrame, color_nm: int) -> list:
    """
    Row indices (= frame numbers) where ``color`` matches *color_nm*.

    Raises if nothing matches, rather than silently returning ``[]`` -- a bit
    with no frames means MERlin gets an empty ``frame``/``zPos`` for that row
    (real bug this caught: ``round_bit_color`` using a bit's dye/codebook
    label, e.g. 647, when the frame table itself was built with a different
    nominal excitation wavelength for that channel, e.g. 650 on MFX/ST2 --
    see ``configs.py``'s ``_COLOUR_TO_CHANNEL``).
    """
    idx = ft.index[ft["color"] == color_nm].tolist()
    if not idx:
        present = sorted(ft["color"].dropna().unique().tolist())
        raise ValueError(
            f"No frames with color={color_nm} in the frame table (colors "
            f"present: {present}) -- check round_bit_color against the "
            f"frame table's own nominal wavelengths for this microscope."
        )
    return idx


def _zpos_for_color(ft: pd.DataFrame, color_nm: int) -> list:
    """z values for *color_nm*'s rows, in frame order: MERlin pairs
    ``zPos[i]`` with ``frame[i]`` (and sorts z itself where it needs to)."""
    return ft.loc[ft["color"] == color_nm, "z"].tolist()


def _fiducial_frame(ft: pd.DataFrame) -> Union[int, List[int]]:
    """The 488-nm bead frame(s) MERlin registers on: every ``segment ==
    "bead"`` 488 frame, as a list when there are several (MERlin registers on
    their max projection; needs MERlin at or after merge 9095724), or a plain
    int for one. The 488 ``end`` frame is never included.
    Frame tables without a ``segment`` column: the first 488 frame at z == 0."""
    if "segment" in ft.columns:
        idx = ft.index[(ft["color"] == 488) & (ft["segment"] == "bead")]
        if len(idx) == 0:
            raise ValueError("No 488-nm bead frame (segment 'bead') found in frame table.")
        frames = [int(i) for i in idx]
        return frames if len(frames) > 1 else frames[0]
    mask = (ft["color"] == 488) & (ft["z"] == 0)
    idx  = ft.index[mask]
    if len(idx) == 0:
        raise ValueError("No 488-nm bead frame (z==0) found in frame table.")
    return int(idx[0])


def _series_to_image_type(series: str) -> str:
    """
    Extract the MERlin ``imageType`` from a series pattern.

    Strips the ``_{fov:…}`` suffix, then strips a trailing ``_\\d{2}``
    round-number segment if present.

    Examples
    --------
    ``"hal-mf3_01_{fov:03d}"``   → ``"hal-mf3"``
    ``"hal-mf3_cells_{fov:03d}"`` → ``"hal-mf3_cells"``
    """
    from .dave import series_to_movie_name
    return re.sub(r"_\d{2}$", "", series_to_movie_name(series))   # strip _01, _02, … if present


def _series_to_regexp(series: str) -> str:
    """
    Build the MERlin ``imageRegExp`` from a series pattern.

    If the series base (after stripping the ``_{fov:…}`` placeholder) still
    has a trailing ``_\\d+`` round segment, the regexp captures
    ``imagingRound`` before ``fov``.  Otherwise (e.g. cells) only ``fov``
    is captured.

    Examples
    --------
    ``"hal-mf3_01_{fov:03d}"``   →
        ``(?P<imageType>[\\w|-]+)_(?P<imagingRound>[\\w|-]+)_(?P<fov>[0-9]+)``
    ``"hal-mf3_cells_{fov:03d}"`` →
        ``(?P<imageType>[\\w|-]+)_(?P<fov>[0-9]+)``
    """
    base = re.sub(r"_\{[^}]+\}$", "", series)   # strip _{fov:03d}
    if re.search(r"_\d+$", base):
        return r"(?P<imageType>[\w|-]+)_(?P<imagingRound>[\w|-]+)_(?P<fov>[0-9]+)"
    return r"(?P<imageType>[\w|-]+)_(?P<fov>[0-9]+)"

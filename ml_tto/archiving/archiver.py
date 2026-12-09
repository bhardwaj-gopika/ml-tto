"""Area-based PV archiver.

Resolves one or more beamline areas (via :mod:`slac_db`) to a flat PV list,
optionally appends user-supplied extra PVs, then reads the PVs with
``epics.caget_many`` either once (:func:`snapshot`) or at a fixed cadence
(:func:`continuous`). Results land in a single HDF5 file following the
Cropp data-sharing standard v0.1.2
(https://github.com/ericcropp/Data_Sharing).

Rate limits (measured on LCLS GUN accessor set): cycle time is bounded
by ``caget_many`` at roughly **0.15 ms per PV**, giving a safe sustained
rate of ``1 / (0.0003 * N_PVs)`` Hz. Beam rate 120 Hz is unreachable --
use EPICS monitors for that. Achieved rate is written to
``run_information_notes.achieved_rate_hz`` in every output file.

Units note: ``@units`` is written as ``""`` because slac_db accessor rows
do not expose units uniformly. Post-process the file if units are needed.

How it works:

1. :func:`_resolve_plan` turns areas + extras into a :class:`_PVPlan`: PVs
   read on every sample (``always``) and, per screen, PVs read only while
   that screen is inserted (``gated``).
2. :func:`_read` performs one acquisition of a plan (status PVs first, then
   the gated PVs of inserted screens), retrying the whole acquisition while
   any PV fails and timestamping it. Screen images are reshaped from flat
   waveforms to 2D (:func:`_reshape_images`). :class:`_DeadPVs` stops
   reading PVs that keep failing.
3. :func:`_run` does the first read, then :func:`_archive_into` writes it
   as row 0 of a batch (one HDF5 group) and samples further rows. PVs
   missing on row 0 get no dataset in that batch.
4. In :func:`continuous`, a screen inserted mid-batch has no datasets yet,
   so the batch ends and the sample that saw the insertion starts a new
   batch (see :func:`_newly_inserted_screens`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Union

import h5py
import numpy as np
from tenacity import Retrying, retry_if_result, stop_after_attempt

_DATA_STANDARD_VERSION = "0.1.2"

# Attempts per acquisition before failed PVs are archived as NaN.
CAGET_ATTEMPTS = 3
# Consecutive failed acquisitions after which a PV is no longer read.
DROP_AFTER_FAILURES = 3

logger = logging.getLogger(__name__)


def _isotime() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .astimezone()
        .isoformat(timespec="microseconds")
    )


def _as_area_list(areas: Union[str, Iterable[str]]) -> list[str]:
    if isinstance(areas, str):
        return [areas]
    return list(areas)


# slac-db device type of screens (profile monitors), the accessor holding a
# screen's insertion state (e.g. ``OTRS:IN20:571:PNEUMATIC``), and the value
# it reads when the screen is in.
PROFILE_MONITOR_TYPE = "PROF"
SCREEN_STATUS_ACCESSOR = "target_control"
SCREEN_INSERTED = 1
# Screen accessors holding the flat image waveform and its size. For
# areaDetector cameras slac-db maps ``n_row`` to ``Image:ArraySize0_RBV``,
# which is the image width (columns), and ``n_col`` to ``ArraySize1_RBV``
# (rows).
SCREEN_IMAGE_ACCESSOR = "image"
SCREEN_ROWS_ACCESSOR = "n_row"
SCREEN_COLS_ACCESSOR = "n_col"


@dataclass
class _PVPlan:
    """PVs to read: ``always`` on every read, each ``gated`` group only while
    its screen status PV reads :data:`SCREEN_INSERTED`.

    ``gated`` is a list of ``(status_pv, [(pv, location), ...])``; the status
    PV itself is in ``always``. ``images`` maps a screen's flat image PV to
    the ``(rows_pv, cols_pv)`` it is reshaped with after each read.
    """

    always: list[tuple[str, str]]
    gated: list[tuple[str, list[tuple[str, str]]]] = field(default_factory=list)
    images: dict[str, tuple[str, str]] = field(default_factory=dict)

    def pv_loc(self) -> list[tuple[str, str]]:
        """Every ``(pv, location)`` in the plan, gated ones included."""
        return self.always + [p for _, members in self.gated for p in members]

    def restrict(self, keep: set[str]) -> _PVPlan:
        """Plan limited to the PVs in ``keep``.

        Screens left with no gated PVs are removed; status PVs stay in
        ``always`` only if they are in ``keep``.
        """
        gated = [(s, [p for p in m if p[0] in keep]) for s, m in self.gated]
        return _PVPlan(
            [p for p in self.always if p[0] in keep],
            [(s, m) for s, m in gated if m],
            self.images,
        )

    def without(self, drop: set[str]) -> _PVPlan:
        """Plan without the PVs in ``drop``."""
        return self.restrict({pv for pv, _ in self.pv_loc()} - drop)


class _DeadPVs:
    """PVs dropped after failing :data:`DROP_AFTER_FAILURES` acquisitions in a row.

    Dropped PVs are no longer read for the rest of the run, so they stop
    costing retries; their rows are left NaN.
    """

    def __init__(self):
        # PV -> number of consecutive acquisitions it failed (after retries)
        self._streak: dict[str, int] = {}
        self.dropped: set[str] = set()

    def update(self, pvs: list[str], values: list) -> None:
        """Record one acquisition: a success resets a PV's streak, a failure
        (``None``) extends it, and a long enough streak drops the PV."""
        newly = []
        for pv, v in zip(pvs, values):
            if v is not None:
                self._streak.pop(pv, None)
                continue
            self._streak[pv] = self._streak.get(pv, 0) + 1
            if self._streak[pv] >= DROP_AFTER_FAILURES:
                newly.append(pv)
        if newly:
            self.dropped.update(newly)
            logger.warning(
                "%d PV(s) failed %d acquisitions in a row; no longer reading: %s",
                len(newly),
                DROP_AFTER_FAILURES,
                newly,
            )


def _image_shape_pvs(accessors: dict[str, str]) -> tuple[str, str] | None:
    """``(rows_pv, cols_pv)`` giving a screen's image shape, or ``None`` if
    it has no image or size accessors."""
    rows = accessors.get(SCREEN_ROWS_ACCESSOR)
    cols = accessors.get(SCREEN_COLS_ACCESSOR)
    if SCREEN_IMAGE_ACCESSOR not in accessors or rows is None or cols is None:
        return None
    # areaDetector: ArraySize0 (slac-db's n_row) is the width, see above.
    if rows.endswith("ArraySize0_RBV"):
        rows, cols = cols, rows
    return rows, cols


def _reshape_images(plan: _PVPlan, pvs: list[str], values: list) -> list:
    """Reshape each flat screen image in ``values`` to ``(rows, cols)``, using
    the size PVs read in the same acquisition.

    An image whose size PVs weren't read or are invalid, or with fewer
    values than ``rows * cols``, is left flat with a warning; extra values
    (waveform padding) are dropped.
    """
    if not plan.images:
        return values
    index = {pv: i for i, pv in enumerate(pvs)}
    values = list(values)
    for image_pv, size_pvs in plan.images.items():
        i = index.get(image_pv)
        if i is None or values[i] is None:
            continue
        flat = np.ravel(values[i])
        try:
            shape = tuple(int(values[index[pv]]) for pv in size_pvs)
        except (KeyError, TypeError, ValueError, OverflowError):
            shape = None
        if shape is None or min(shape) <= 0 or flat.size < shape[0] * shape[1]:
            logger.warning(
                "Can't reshape %s (%d values) to image size %s from %s; archiving it flat",
                image_pv,
                flat.size,
                shape,
                size_pvs,
            )
            continue
        values[i] = flat[: shape[0] * shape[1]].reshape(shape)
    return values


def _resolve_plan(
    areas: Union[str, Iterable[str]],
    extra_pvs: Iterable[str],
    include_inactive: bool,
    model_pvs_only: bool = False,
    beampath: str | None = None,
    exclude_device_types: Iterable[str] = (),
    gate_screens: bool = True,
) -> _PVPlan:
    """Resolve areas + extras into a dedup :class:`_PVPlan`.

    First occurrence wins (preserves the area that introduced the PV).
    Extras are appended last with ``location=""``. With ``model_pvs_only``,
    area PVs are limited to the PVs from ``slac_model.live.get_model_pvs``.
    With ``gate_screens``, the PVs of profile monitors (slac-db type
    ``PROF``) other than ``target_control`` are only read while the screen
    is inserted (with ``model_pvs_only`` too, adding ``target_control`` to
    the screen's model PVs). Profile monitor images are reshaped from their ``n_row`` /
    ``n_col`` PVs (gated or not). Devices whose type is in
    ``exclude_device_types`` are skipped.
    """
    import slac_db.device as _sdb

    if model_pvs_only:
        from slac_model.live import get_model_pvs

    exclude = (
        [exclude_device_types]
        if isinstance(exclude_device_types, str)
        else list(exclude_device_types)
    )
    seen: dict[str, str] = {}

    def claim(pvs: Iterable[str], location: str) -> list[tuple[str, str]]:
        """``(pv, location)`` for the PVs not claimed yet, marking them claimed."""
        new = []
        for pv in pvs:
            if pv not in seen:
                seen[pv] = location
                new.append((pv, location))
        return new

    always: list[tuple[str, str]] = []
    gated: list[tuple[str, list[tuple[str, str]]]] = []
    images: dict[str, tuple[str, str]] = {}
    for area in _as_area_list(areas):
        excluded = set()
        if exclude:
            excluded = set(
                _sdb.get_devices(
                    area=area, device_type=exclude, include_inactive=include_inactive
                )
            )
        screens = set(
            _sdb.get_devices(
                area=area,
                device_type=PROFILE_MONITOR_TYPE,
                include_inactive=include_inactive,
            )
        )
        for device in _sdb.get_devices(area=area, include_inactive=include_inactive):
            if device in excluded:
                continue
            if model_pvs_only:
                pvs = list(get_model_pvs([device], beampath=beampath))
                if device not in screens:
                    always += claim(pvs, area)
                    continue
                # Screens still need their accessors for gating and reshaping.
                accessors = _sdb.get_all_accessors(device)
            else:
                accessors = _sdb.get_all_accessors(device)
                pvs = list(accessors.values())
            if device in screens:
                shape_pvs = _image_shape_pvs(accessors)
                if shape_pvs is not None and accessors[SCREEN_IMAGE_ACCESSOR] in pvs:
                    images.setdefault(accessors[SCREEN_IMAGE_ACCESSOR], shape_pvs)
            # Only screens with a status PV can be gated; everything else
            # (including screens without one) is read on every sample.
            status_pv = (
                accessors.get(SCREEN_STATUS_ACCESSOR)
                if gate_screens and device in screens
                else None
            )
            if status_pv is None:
                if gate_screens and device in screens:
                    logger.warning(
                        "Profile monitor %s has no %s accessor; archiving it ungated",
                        device,
                        SCREEN_STATUS_ACCESSOR,
                    )
                always += claim(pvs, area)
                continue
            # The status PV is always read (it decides whether the rest are),
            # also with ``model_pvs_only``.
            always += claim([status_pv], area)
            members = claim([pv for pv in pvs if pv != status_pv], area)
            if members:
                gated.append((status_pv, members))
    always += claim(extra_pvs, "")
    return _PVPlan(always, gated, images)


def build_pv_list(
    areas: Union[str, Iterable[str]],
    extra_pvs: Iterable[str] = (),
    include_inactive: bool = False,
    model_pvs_only: bool = False,
    beampath: str | None = None,
    exclude_device_types: Iterable[str] = (),
) -> list[tuple[str, str]]:
    """List every PV that may be archived for the given areas and extras.

    Screen-gated PVs (read only while their screen is inserted) are
    included. Each PV appears once, tagged with the first area that
    introduced it.

    Parameters
    ----------
    areas : str or iterable of str
        slac-db areas whose devices' PVs are listed (e.g. ``"GUN"``).
    extra_pvs : iterable of str, optional
        PVs listed after the areas' PVs, with ``location=""``.
    include_inactive : bool, default False
        Also list devices that slac-db marks inactive.
    model_pvs_only : bool, default False
        List only the PVs ``slac_model`` needs to build a LIVE model.
    beampath : str, optional
        ``"CU_HXR"`` or ``"CU_SXR"``; used with ``model_pvs_only`` to
        resolve klystron beamcodes.
    exclude_device_types : str or iterable of str, optional
        slac-db device types to leave out (e.g. ``["PROF"]``).

    Returns
    -------
    list of (str, str)
        ``(pv, location)`` pairs, where ``location`` is the slac-db area
        (``""`` for extras).
    """
    return _resolve_plan(
        areas,
        extra_pvs,
        include_inactive,
        model_pvs_only,
        beampath,
        exclude_device_types,
    ).pv_loc()


def _value_shape(v) -> tuple[int, ...]:
    if v is None:
        return ()
    arr = np.asarray(v)
    if arr.ndim == 0:
        return ()
    return arr.shape


def _nan_block(shape: tuple[int, ...]):
    if shape == ():
        return np.nan
    return np.full(shape, np.nan, dtype=np.float64)


def _is_string_value(v) -> bool:
    if isinstance(v, (bytes, str)):
        return True
    arr = np.asarray(v)
    return arr.dtype.kind in ("U", "S", "O")


def _coerce_string(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, str):
        return v
    return str(v)


def _new_batch_id(source: str) -> str:
    # uuid4 keeps IDs unique when several batches land in one file quickly.
    return hashlib.md5(f"{source}|{_isotime()}|{uuid.uuid4()}".encode()).hexdigest()


def _check_batch_id(root: h5py.Group | None, batch_id: str | None) -> None:
    """Fail early if a user-given ``batch_id`` can't name a new batch in ``root``
    (``None``: a new, empty file).

    The spec only requires IDs to be non-empty and unique within the file;
    the ID is also the batch's group name, so it can't contain ``/``.
    """
    if batch_id is None:
        return
    if not isinstance(batch_id, str) or not batch_id or "/" in batch_id:
        raise ValueError(f"batch_id must be a non-empty string without '/', got {batch_id!r}")
    if root is not None and (batch_id in root or batch_id in _root_ids(root)):
        raise ValueError(f"Batch {batch_id!r} already exists in {root.file.filename}")


def _json_default(o):
    if isinstance(o, (np.generic, np.ndarray)):
        return o.tolist()
    return str(o)


def _decode(s) -> str:
    return s.decode() if isinstance(s, bytes) else str(s)


def _check_root(root: h5py.Group) -> None:
    """Fail early if batches can't be appended to ``root`` (read-only file,
    or a different data-standard version)."""
    if root.file.mode == "r":
        raise ValueError("Target group's file is open read-only.")
    existing = root.attrs.get("Data_Standard_Version")
    if existing is not None and _decode(existing) != _DATA_STANDARD_VERSION:
        raise ValueError(
            f"Target group has Data_Standard_Version {_decode(existing)!r}; "
            f"this archiver writes {_DATA_STANDARD_VERSION!r}."
        )


def _root_ids(root: h5py.Group) -> list[str]:
    """Batch IDs listed in ``root``'s ``@IDs`` (the spec's batch index)."""
    raw = root.attrs.get("IDs")
    if raw is None:
        return []
    return [_decode(s) for s in np.atleast_1d(raw)]


def _register_batch(root: h5py.Group, batch_id: str) -> None:
    """Append ``batch_id`` to ``root``'s ``@IDs`` and stamp the spec version."""
    root.attrs["Data_Standard_Version"] = _DATA_STANDARD_VERSION
    root.attrs["IDs"] = np.array(
        _root_ids(root) + [batch_id], dtype=h5py.string_dtype("utf-8")
    )


def _restore_root(root: h5py.Group, had_version: bool, prior_ids: list[str] | None) -> None:
    """Undo :func:`_register_batch` (used when a batch is rolled back)."""
    if prior_ids is None:
        root.attrs.pop("IDs", None)
    else:
        root.attrs["IDs"] = np.array(prior_ids, dtype=h5py.string_dtype("utf-8"))
    if not had_version:
        root.attrs.pop("Data_Standard_Version", None)


def _write_batch_attrs(
    batch: h5py.Group,
    batch_id: str,
    n_samples: int,
    source: str,
    notes: str,
    metadata: dict | None,
    missing_pvs: list[str],
    requested_rate_hz: float | None,
    duration_s: float | None,
) -> None:
    """Write the spec's batch attributes; free-form run details (notes,
    metadata, missing PVs, rates) go as JSON in ``@run_information_notes``."""
    batch.attrs["Data_Standard_Version"] = _DATA_STANDARD_VERSION
    batch.attrs["ID"] = batch_id
    batch.attrs["batch_dims"] = np.array([n_samples], dtype=np.int64)
    batch.attrs["run_information_source"] = source
    batch.attrs["run_information_date"] = datetime.date.today().isoformat()

    note_payload = {"notes": notes}
    if metadata:
        note_payload["metadata"] = metadata
    if missing_pvs:
        note_payload["missing_pvs"] = missing_pvs
    if requested_rate_hz is not None:
        note_payload["requested_rate_hz"] = requested_rate_hz
    if duration_s is not None:
        note_payload["duration_s_requested"] = duration_s
    batch.attrs["run_information_notes"] = json.dumps(note_payload, default=_json_default)


def _create_pv_dataset(
    obs: h5py.Group,
    pv: str,
    location: str,
    n_samples: int,
    first_value,
) -> h5py.Dataset:
    """Create the ``(n_samples, *sample_shape)`` dataset for ``pv``.

    dtype and per-sample shape come from ``first_value`` (strings -> UTF-8,
    everything else -> float64; waveforms/images keep their shape). The
    first dimension can grow if more rows are written than preallocated.
    """
    if _is_string_value(first_value):
        sample_shape: tuple[int, ...] = ()
        dtype = h5py.string_dtype("utf-8")
        fillvalue = None
    else:
        sample_shape = _value_shape(first_value)
        dtype = np.float64
        # Rows never written (screen retracted, failed read) read back as NaN
        # and take no disk space.
        fillvalue = np.nan
    dset = obs.create_dataset(
        pv,
        shape=(n_samples, *sample_shape),
        maxshape=(None, *sample_shape),
        dtype=dtype,
        fillvalue=fillvalue,
    )
    dset.attrs["location"] = location
    dset.attrs["read_only"] = True
    dset.attrs["num_feature_dims"] = len(sample_shape)
    dset.attrs["units"] = ""
    if sample_shape:
        dset.attrs["bin_size"] = 1.0
        dset.attrs["offset"] = 0.0
    return dset


def _create_timestamp_dataset(obs: h5py.Group, n_samples: int) -> h5py.Dataset:
    dset = obs.create_dataset(
        "Timestamp",
        shape=(n_samples,),
        maxshape=(None,),
        dtype=h5py.string_dtype("utf-8"),
    )
    dset.attrs["read_only"] = True
    dset.attrs["num_feature_dims"] = 0
    dset.attrs["units"] = ""
    return dset


def _write_sample(
    datasets: dict[str, h5py.Dataset],
    ts_dset: h5py.Dataset,
    i: int,
    pvs: list[str],
    values: list,
    ts: str,
) -> None:
    """Write row ``i``: ``ts`` plus each PV's value into its dataset.

    PVs without a dataset are ignored. Failed reads (``None``) leave
    numeric rows at NaN and string rows empty; a value whose shape doesn't
    match the dataset is written as NaN with a warning.
    """
    if i >= ts_dset.shape[0]:
        ts_dset.resize((i + 1,))
        for d in datasets.values():
            d.resize((i + 1, *d.shape[1:]))

    ts_dset[i] = ts
    for pv, v in zip(pvs, values):
        if pv not in datasets:
            continue
        d = datasets[pv]
        if v is None:
            # Numeric rows are left at the NaN fill value
            if h5py.check_string_dtype(d.dtype) is not None:
                d[i] = ""
            continue
        if h5py.check_string_dtype(d.dtype) is not None:
            d[i] = _coerce_string(v)
            continue
        expected_shape = d.shape[1:]
        arr = np.asarray(v)
        if arr.shape != expected_shape:
            logger.warning(
                "PV %s returned shape %s, expected %s; writing NaN",
                pv,
                arr.shape,
                expected_shape,
            )
            d[i] = _nan_block(expected_shape)
        else:
            d[i] = arr


def _is_inserted(status) -> bool:
    """Whether a status PV value means inserted; failed reads mean not inserted."""
    try:
        return float(status) == SCREEN_INSERTED
    except (TypeError, ValueError):
        return False


def _caget(pvs: list[str], timeout: float) -> list:
    """``caget_many`` with ``timeout`` for both connecting and reading
    (pyepics would otherwise wait its 5 s default for a PV to connect).
    Failed PVs come back as ``None``."""
    from epics import caget_many

    if not pvs:
        return []
    return list(caget_many(pvs, timeout=timeout, connection_timeout=timeout))


def _read_once(plan: _PVPlan, timeout: float) -> tuple[list[str], list, str]:
    """One acquisition: ``plan.always``, then the gated PVs of inserted screens.

    The timestamp is taken just before reading, so it marks when this
    acquisition's values were read.
    """
    ts = _isotime()
    pvs = [pv for pv, _ in plan.always]
    values = _caget(pvs, timeout)
    # Screen status PVs are in ``always``; their values decide which gated
    # PVs to read in a second call.
    status = dict(zip(pvs, values))
    inserted = [
        pv
        for status_pv, members in plan.gated
        if _is_inserted(status.get(status_pv))
        for pv, _ in members
    ]
    if inserted:
        pvs = pvs + inserted
        values = values + _caget(inserted, timeout)
    return pvs, values, ts


def _read(
    plan: _PVPlan, timeout: float, dead: _DeadPVs | None = None
) -> tuple[list[str], list, str]:
    """Acquire ``plan``, retrying the full acquisition while any PV fails.

    Returns the PVs actually read (gated PVs of retracted screens and PVs
    in ``dead.dropped`` are left out), their values, and the timestamp taken
    at the start of the attempt the values come from. Screen images in
    ``plan.images`` come back reshaped to 2D. PVs still failing after
    :data:`CAGET_ATTEMPTS` attempts are returned as ``None`` (archived as
    NaN) with a warning, and counted towards ``dead``.
    """
    if dead is not None and dead.dropped:
        plan = plan.without(dead.dropped)
    # Retry the whole acquisition (not just the failed PVs) so all values
    # share one timestamp. When attempts run out, keep the last result
    # instead of raising.
    pvs, values, ts = Retrying(
        stop=stop_after_attempt(CAGET_ATTEMPTS),
        retry=retry_if_result(lambda r: any(v is None for v in r[1])),
        retry_error_callback=lambda state: state.outcome.result(),
    )(_read_once, plan, timeout)
    failed = [pv for pv, v in zip(pvs, values) if v is None]
    if failed:
        logger.warning(
            "%d PV(s) failed after %d attempts; archiving as NaN: %s",
            len(failed),
            CAGET_ATTEMPTS,
            failed,
        )
    if dead is not None:
        dead.update(pvs, values)
    return pvs, _reshape_images(plan, pvs, values), ts


def _split_first_read(pv_loc: list[tuple[str, str]], values: list) -> dict:
    """Split a batch's first read into the PVs that get datasets and the rest.

    PVs that returned None go to ``missing`` (no dataset: their shape and
    dtype are unknown). The result is passed straight to
    :func:`_archive_into` as keyword arguments.
    """
    kept_pv_loc = [(pv, loc) for (pv, loc), v in zip(pv_loc, values) if v is not None]
    if not kept_pv_loc:
        raise RuntimeError("All PVs returned None on first read; nothing to archive.")
    return dict(
        kept_pv_loc=kept_pv_loc,
        kept_values=[v for v in values if v is not None],
        missing=[pv for (pv, _), v in zip(pv_loc, values) if v is None],
    )


def _run(
    areas: Union[str, Iterable[str]],
    extra_pvs: Iterable[str],
    *,
    path: Union[str, Path, None],
    container: h5py.Group | None,
    n_samples: int,
    rate_hz: float | None,
    duration_s: float | None,
    run_source: str,
    notes: str,
    metadata: dict | None,
    caget_timeout: float,
    include_inactive: bool,
    model_pvs_only: bool,
    beampath: str | None,
    exclude_device_types: Iterable[str],
    gate_screens: bool,
    batch_id: str | None = None,
) -> Union[Path, h5py.Group]:
    """Shared engine of :func:`snapshot` and :func:`continuous`.

    Resolves the plan, does the first read, then writes ``n_samples`` rows
    (or until ``duration_s``) as one or more batches: into a new file at
    ``path`` (returns the path) or appended to ``container`` (returns the
    first new batch). A screen inserted mid-run splits the rows across
    batches; the batches together hold ``n_samples`` rows. ``batch_id``
    names the first batch; later ones get generated IDs.
    """
    if container is not None:
        _check_root(container)
    _check_batch_id(container, batch_id)
    plan = _resolve_plan(
        areas,
        extra_pvs,
        include_inactive,
        model_pvs_only,
        beampath,
        exclude_device_types,
        gate_screens,
    )
    if not plan.always:
        raise ValueError("No PVs resolved for the requested areas / extras.")
    deadline_mono = time.monotonic() + duration_s if duration_s is not None else None
    locations = dict(plan.pv_loc())
    # Polled even if missing on a batch's first read, so a screen that comes
    # back and is inserted still starts a new batch.
    status_pvs = {status_pv for status_pv, _ in plan.gated}
    dead = _DeadPVs()

    def first_read() -> tuple[dict, str]:
        """Read the full plan for the first batch's row 0."""
        pvs, values, ts = _read(plan, caget_timeout, dead)
        return _split_first_read([(pv, locations[pv]) for pv in pvs], values), ts

    def carry_over(detected: _Detected, missing: list[str]) -> tuple[dict, str]:
        """First row of the next batch: the sample that detected the insertion,
        plus the inserted screens' PVs, read now."""
        live = plan.without(dead.dropped)
        # The detecting sample only read the old batch's PVs; read the newly
        # inserted screens' gated PVs now and append them to it.
        enabled = _PVPlan(
            [p for s, members in live.gated if s in detected.inserted for p in members],
            images=live.images,
        )
        new_pvs, new_values, _ = _read(enabled, caget_timeout, dead)
        pvs = detected.pvs + new_pvs
        split = _split_first_read(
            [(pv, locations[pv]) for pv in pvs], detected.values + new_values
        )
        # PVs missing from the last batch are not read in this one either.
        read = set(pvs)
        split["missing"] = [pv for pv in missing if pv not in read] + split["missing"]
        return split, detected.ts

    # Read and validate before opening the destination, so a failed first
    # read leaves an existing file at ``path`` untouched.
    initial = first_read()

    def archive(root: h5py.Group, rollback_on_failure: bool) -> h5py.Group:
        """Write batches until done; a screen inserted mid-run starts a new one."""
        remaining = n_samples
        previous_batch = None
        first = None
        split, first_ts = initial
        # One iteration per batch: each ends when the rows run out, the
        # deadline passes, or a screen is newly inserted.
        while True:
            batch, detected = _archive_into(
                root,
                **split,
                # later rows read only PVs that got a dataset, plus status PVs
                plan=plan.restrict({pv for pv, _ in split["kept_pv_loc"]} | status_pvs),
                full_plan=plan,
                dead=dead,
                first_ts=first_ts,
                n_samples=remaining,
                rate_hz=rate_hz,
                duration_s=duration_s,
                deadline_mono=deadline_mono,
                previous_batch=previous_batch,
                batch_id=batch_id if first is None else None,
                run_source=run_source,
                notes=notes,
                metadata=metadata,
                caget_timeout=caget_timeout,
                rollback_on_failure=rollback_on_failure,
            )
            first = first if first is not None else batch
            remaining -= int(batch.attrs["batch_dims"][0])
            if detected is None or remaining <= 0:
                return first
            previous_batch = _decode(batch.attrs["ID"])
            split, first_ts = carry_over(detected, split["missing"])

    if container is not None:
        return archive(container, rollback_on_failure=True)

    path = Path(path)
    with h5py.File(path, "w") as f:
        archive(f, rollback_on_failure=False)
    return path


@dataclass
class _Detected:
    """Sample (not yet written) that saw screens ``inserted`` mid-batch."""

    pvs: list[str]
    values: list
    ts: str
    inserted: set[str]


def _inserted_screens(plan: _PVPlan, pvs: list[str], values: list) -> set[str]:
    """Status PVs of ``plan``'s screens that read inserted in ``values``."""
    status = dict(zip(pvs, values))
    return {s for s, _ in plan.gated if _is_inserted(status.get(s))}


def _newly_inserted_screens(
    full_plan: _PVPlan,
    attempted: set[str],
    archived: set[str],
    pvs: list[str],
    values: list,
) -> list[str]:
    """Status PVs of screens inserted since their gated PVs were last attempted.

    ``attempted`` holds the screens whose gated PVs were already read during
    their current insertion (and all failed, if they have no dataset); they
    don't count as new. It is updated in place: a screen reading retracted
    leaves it, so its next insertion is new; an unreadable status changes
    nothing.
    """
    status = dict(zip(pvs, values))
    new = []
    for status_pv, members in full_plan.gated:
        value = status.get(status_pv)
        if value is None:  # status unreadable: no information
            continue
        if not _is_inserted(value):
            attempted.discard(status_pv)
        # New only if this batch has neither read nor archived its PVs.
        elif status_pv not in attempted and not any(pv in archived for pv, _ in members):
            new.append(status_pv)
    return new


def _archive_into(
    root: h5py.Group,
    *,
    kept_pv_loc: list[tuple[str, str]],
    kept_values: list,
    plan: _PVPlan,
    first_ts: str,
    missing: list[str],
    n_samples: int,
    rate_hz: float | None,
    duration_s: float | None,
    run_source: str,
    notes: str,
    metadata: dict | None,
    caget_timeout: float,
    rollback_on_failure: bool,
    full_plan: _PVPlan | None = None,
    dead: _DeadPVs | None = None,
    deadline_mono: float | None = None,
    previous_batch: str | None = None,
    batch_id: str | None = None,
) -> tuple[h5py.Group, _Detected | None]:
    """Write one batch under ``root`` and register it in ``root``'s ``@IDs``.

    The batch is named ``batch_id`` (checked by :func:`_check_batch_id`), or
    a generated md5 ID if not given.

    The first row is ``kept_values``; later rows (``n_samples > 1``) re-read
    ``plan``, which should hold the kept PVs plus the screen status PVs
    (read without a dataset if missing on the first row), until ``n_samples`` rows
    or ``deadline_mono``, skipping PVs in ``dead.dropped``. If a screen in
    ``full_plan`` with PVs not yet dropped and without datasets in this
    batch is newly inserted (it was retracted or unreadable when its PVs
    were last attempted), the batch ends early without writing that sample.
    Returns the batch and, if it ended that way, the unwritten sample.

    With ``rollback_on_failure``, an exception before any row is committed
    deletes the batch and restores ``root``'s attrs, leaving it unchanged.
    """
    # Remember root's attrs so a failed batch can be rolled back.
    had_version = "Data_Standard_Version" in root.attrs
    prior_ids = _root_ids(root) if "IDs" in root.attrs else None
    _check_batch_id(root, batch_id)
    batch_id = batch_id or _new_batch_id(run_source)
    batch = root.create_group(batch_id)

    ts_dset: h5py.Dataset | None = None
    datasets: dict[str, h5py.Dataset] = {}
    rows_written = 0
    clean_exit = False
    detected = None
    try:
        _register_batch(root, batch_id)
        _write_batch_attrs(
            batch,
            batch_id=batch_id,
            n_samples=n_samples,
            source=run_source,
            notes=notes,
            metadata=metadata,
            missing_pvs=missing,
            requested_rate_hz=rate_hz,
            duration_s=duration_s,
        )
        if previous_batch is not None:
            _update_notes(batch, previous_batch=previous_batch)
        # Datasets are preallocated for n_samples rows and shrunk at the end
        # if fewer are written.
        obs = batch.create_group("observables")
        ts_dset = _create_timestamp_dataset(obs, n_samples)
        for (pv, loc), v in zip(kept_pv_loc, kept_values):
            datasets[pv] = _create_pv_dataset(obs, pv, loc, n_samples, v)

        kept_pvs = [pv for pv, _ in kept_pv_loc]
        # Screens inserted on the first row had their gated PVs attempted.
        attempted = (
            _inserted_screens(full_plan, kept_pvs, kept_values)
            if full_plan is not None
            else set()
        )
        start_mono = time.monotonic()
        _write_sample(datasets, ts_dset, 0, kept_pvs, kept_values, first_ts)
        rows_written = 1

        if n_samples > 1:
            # Rows are scheduled on a fixed grid (start + i * period), so a
            # slow read doesn't shift every later row.
            period = 1.0 / rate_hz if rate_hz else 0.0
            target = start_mono + period
            for i in range(1, n_samples):
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    break
                sleep_for = target - time.monotonic()
                if deadline_mono is not None:
                    sleep_for = min(sleep_for, deadline_mono - time.monotonic())
                if sleep_for > 0:
                    time.sleep(sleep_for)
                elif target < time.monotonic():
                    logger.warning(
                        "Sample %d slipped by %.3fs", i, time.monotonic() - target
                    )
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    break
                pvs, values, ts = _read(plan, caget_timeout, dead)
                if full_plan is not None:
                    # Screens whose PVs were all dropped can't start a batch.
                    live_plan = full_plan if dead is None else full_plan.without(dead.dropped)
                    inserted = _newly_inserted_screens(
                        live_plan, attempted, set(datasets), pvs, values
                    )
                    if inserted:
                        logger.info(
                            "Screens %s inserted; starting a new batch after %s",
                            inserted,
                            batch_id,
                        )
                        _update_notes(batch, ended_by="screen_inserted")
                        detected = _Detected(pvs, values, ts, set(inserted))
                        break
                _write_sample(datasets, ts_dset, i, pvs, values, ts)
                rows_written = i + 1
                target += period

        if rate_hz is not None and rows_written > 1:
            elapsed = time.monotonic() - start_mono
            achieved = (rows_written - 1) / elapsed if elapsed > 0 else float("nan")
            notes_payload = json.loads(batch.attrs["run_information_notes"])
            notes_payload["achieved_rate_hz"] = achieved
            batch.attrs["run_information_notes"] = json.dumps(notes_payload)
            if rate_hz and achieved < 0.8 * rate_hz:
                logger.warning(
                    "Achieved %.2f Hz vs requested %.2f Hz over %d PVs; "
                    "caget round-trip is the bottleneck",
                    achieved,
                    rate_hz,
                    len(kept_pvs),
                )
        clean_exit = True
    finally:
        # Nothing written: undo the batch entirely. Otherwise keep what was
        # written (also on Ctrl-C) and shrink datasets to it.
        if rollback_on_failure and not clean_exit and rows_written == 0:
            del root[batch_id]
            _restore_root(root, had_version, prior_ids)
        else:
            _truncate_to_written(
                batch, ts_dset, datasets, rows_written, n_samples, clean_exit
            )
    return batch, detected


def _update_notes(batch: h5py.Group, **entries) -> None:
    """Add ``entries`` to the batch's JSON ``@run_information_notes``."""
    payload = json.loads(batch.attrs["run_information_notes"])
    payload.update(entries)
    batch.attrs["run_information_notes"] = json.dumps(payload, default=_json_default)


def _truncate_to_written(
    batch: h5py.Group,
    ts_dset: h5py.Dataset | None,
    datasets: dict[str, h5py.Dataset],
    rows_written: int,
    requested: int,
    clean_exit: bool,
) -> None:
    """Shrink every dataset to the fully-written row count, update batch_dims.

    ``clean_exit`` distinguishes a normal end (count hit, or duration-mode
    deadline hit before the preallocated row count) from an exception
    bubbling through the try block. Only the latter sets ``interrupted``
    in the notes. No-op when ``ts_dset is None`` (dataset creation never
    ran) or when the preallocated size matches what was written.
    """
    if ts_dset is None or rows_written == requested:
        return
    ts_dset.resize((rows_written,))
    for d in datasets.values():
        d.resize((rows_written, *d.shape[1:]))
    batch.attrs["batch_dims"] = np.array([rows_written], dtype=np.int64)
    notes_payload = json.loads(batch.attrs["run_information_notes"])
    notes_payload["samples_written"] = rows_written
    notes_payload["samples_preallocated"] = requested
    if not clean_exit:
        notes_payload["interrupted"] = True
    batch.attrs["run_information_notes"] = json.dumps(notes_payload)
    if clean_exit:
        logger.info(
            "Archive batch ended before preallocated count (duration deadline "
            "or screen inserted): wrote %d of %d rows",
            rows_written,
            requested,
        )
    else:
        logger.warning(
            "Archive run interrupted: wrote %d of %d samples; truncated datasets",
            rows_written,
            requested,
        )


def _append_row_notes(batch: h5py.Group, notes: str, metadata: dict | None) -> None:
    """Record per-row ``notes``/``metadata`` under ``run_information_notes.snapshots``."""
    payload = json.loads(batch.attrs["run_information_notes"])
    row = {"notes": notes}
    if metadata:
        row["metadata"] = metadata
    payload.setdefault("snapshots", []).append(row)
    batch.attrs["run_information_notes"] = json.dumps(payload, default=_json_default)


def _batch_pvs(batch: h5py.Group) -> set[str]:
    return {name for name in batch["observables"] if name != "Timestamp"}


def _new_snapshot_batch(
    root: h5py.Group,
    pv_loc: list[tuple[str, str]],
    values: list,
    ts: str,
    *,
    run_source: str,
    caget_timeout: float,
    previous_batch: str | None = None,
    batch_id: str | None = None,
) -> h5py.Group:
    """Write ``values``, read at ``ts``, as a new one-row batch under ``root``
    (named ``batch_id`` if given)."""
    batch, _ = _archive_into(
        root,
        **_split_first_read(pv_loc, values),
        plan=_PVPlan([]),  # single row: never re-read
        first_ts=ts,
        n_samples=1,
        rate_hz=None,
        duration_s=None,
        run_source=run_source,
        notes="",
        metadata=None,
        caget_timeout=caget_timeout,
        rollback_on_failure=True,
        previous_batch=previous_batch,
        batch_id=batch_id,
    )
    return batch


def _append_row(
    batch: h5py.Group,
    pvs: list[str],
    values: list,
    ts: str,
    *,
    notes: str,
    metadata: dict | None,
) -> None:
    """Append ``values``, read at ``ts``, as a new row of ``batch``.

    PVs without a dataset in ``batch`` are ignored; failed reads are
    NaN/``""`` filled as in :func:`continuous`.
    """
    obs = batch["observables"]
    ts_dset = obs["Timestamp"]
    datasets = {name: d for name, d in obs.items() if name != "Timestamp"}
    i = ts_dset.shape[0]
    _write_sample(datasets, ts_dset, i, pvs, values, ts)
    batch.attrs["batch_dims"] = np.array([i + 1], dtype=np.int64)
    _append_row_notes(batch, notes, metadata)


def snapshot(
    areas: Union[str, Iterable[str]],
    extra_pvs: Iterable[str] = (),
    *,
    path: Union[str, Path, None] = None,
    group: h5py.Group | None = None,
    run_source: str = "LCLS",
    notes: str = "",
    metadata: dict | None = None,
    caget_timeout: float = 1.0,
    include_inactive: bool = False,
    model_pvs_only: bool = False,
    beampath: str | None = None,
    exclude_device_types: Iterable[str] = (),
    gate_screens: bool = True,
    batch_id: str | None = None,
) -> Union[Path, h5py.Group]:
    """Read every PV once and write a single-sample Cropp-spec batch.

    Parameters
    ----------
    areas : str or iterable of str
        slac-db areas whose devices' PVs are archived (e.g. ``"GUN"``).
    extra_pvs : iterable of str, optional
        PVs archived in addition to the areas' PVs, with ``location=""``.
    path : str or Path, optional
        New file to create (overwritten if it exists). Give exactly one of
        ``path`` and ``group``.
    group : h5py.Group, optional
        Open, writable ``h5py.File`` or ``h5py.Group`` to append a new batch
        to. It is treated as the spec root: its ``@IDs`` is extended and
        ``@Data_Standard_Version`` is set if absent. If the snapshot fails,
        ``group`` is left unchanged.
    run_source : str, default "LCLS"
        Written to the batch's ``@run_information_source``.
    notes : str, default ""
        Free-text notes, stored in ``run_information_notes["notes"]``.
    metadata : dict, optional
        JSON-serializable extras (numpy values are converted), stored in
        ``run_information_notes["metadata"]``.
    caget_timeout : float, default 1.0
        Seconds to connect and read per ``caget_many`` call. A read with
        failed PVs is retried up to ``CAGET_ATTEMPTS`` times; PVs still
        failing are listed in ``missing_pvs``.
    include_inactive : bool, default False
        Also archive devices that slac-db marks inactive.
    model_pvs_only : bool, default False
        Read only the PVs ``slac_model`` needs to build a LIVE model
        from each area (``extra_pvs`` are still added).
    beampath : str, optional
        ``"CU_HXR"`` or ``"CU_SXR"``; used with ``model_pvs_only`` to
        resolve klystron beamcodes. Without it, cavity devices are skipped (with a warning).
    exclude_device_types : str or iterable of str, optional
        slac-db device types not to archive (e.g. ``["PROF"]``).
    gate_screens : bool, default True
        Always read a profile monitor's ``target_control`` PV, and its other
        PVs (image, ...) only while ``target_control`` reads 1 (inserted).
    batch_id : str, optional
        Name of the batch (e.g. ``"background"``): its group name and
        ``@ID``, instead of a generated md5 ID. Must be non-empty, without
        ``/``, and not already used in the file.

    Returns
    -------
    Path or h5py.Group
        The file's ``Path`` when ``path`` is given, otherwise the new batch
        group.

    Raises
    ------
    ValueError
        If not exactly one of ``path`` / ``group`` is given, ``batch_id`` is
        invalid or taken, ``group`` is read-only or has a different
        ``@Data_Standard_Version``, or no PVs resolve. Raised before any PV
        is read.
    RuntimeError
        If every PV fails to read.
    """
    if (path is None) == (group is None):
        raise ValueError("Provide exactly one of path or group.")
    return _run(
        areas,
        extra_pvs,
        path=path,
        container=group,
        n_samples=1,
        rate_hz=None,
        duration_s=None,
        run_source=run_source,
        notes=notes,
        metadata=metadata,
        caget_timeout=caget_timeout,
        include_inactive=include_inactive,
        model_pvs_only=model_pvs_only,
        beampath=beampath,
        exclude_device_types=exclude_device_types,
        gate_screens=gate_screens,
        batch_id=batch_id,
    )


def continuous(
    areas: Union[str, Iterable[str]],
    extra_pvs: Iterable[str] = (),
    *,
    path: Union[str, Path],
    rate_hz: float = 1.0,
    n_samples: int | None = None,
    duration_s: float | None = None,
    run_source: str = "LCLS",
    notes: str = "",
    metadata: dict | None = None,
    caget_timeout: float = 1.0,
    include_inactive: bool = False,
    model_pvs_only: bool = False,
    beampath: str | None = None,
    exclude_device_types: Iterable[str] = (),
    gate_screens: bool = True,
    batch_id: str | None = None,
) -> Path:
    """Sample at ``rate_hz`` and accumulate into one Cropp-spec HDF5 file.

    Parameters
    ----------
    areas : str or iterable of str
        slac-db areas whose devices' PVs are archived (e.g. ``"GUN"``).
    extra_pvs : iterable of str, optional
        PVs archived in addition to the areas' PVs, with ``location=""``.
    path : str or Path
        New file to create (overwritten if it exists).
    rate_hz : float, default 1.0
        Target sampling rate. Cycle time scales at ~0.15 ms/PV, so the safe
        sustained rate is ~``1 / (0.0003 * N_PVs)`` Hz. The achieved rate is
        recorded in ``run_information_notes["achieved_rate_hz"]``.
    n_samples : int, optional
        Number of rows to take. Give exactly one of ``n_samples`` and
        ``duration_s``.
    duration_s : float, optional
        Sample for this many seconds.
    run_source : str, default "LCLS"
        Written to each batch's ``@run_information_source``.
    notes : str, default ""
        Free-text notes, stored in ``run_information_notes["notes"]``.
    metadata : dict, optional
        JSON-serializable extras (numpy values are converted), stored in
        ``run_information_notes["metadata"]``.
    caget_timeout : float, default 1.0
        Seconds to connect and read per ``caget_many`` call. A read with
        failed PVs is retried up to ``CAGET_ATTEMPTS`` times. PVs still
        failing on a batch's first row are listed in ``missing_pvs``; later
        failures are written as NaN. A PV failing ``DROP_AFTER_FAILURES``
        reads in a row is no longer read.
    include_inactive : bool, default False
        Also archive devices that slac-db marks inactive.
    model_pvs_only : bool, default False
        As in :func:`snapshot`.
    beampath : str, optional
        As in :func:`snapshot`.
    exclude_device_types : str or iterable of str, optional
        slac-db device types not to archive (e.g. ``["PROF"]``).
    gate_screens : bool, default True
        As in :func:`snapshot`. Rows taken while a screen is retracted are
        NaN for its PVs. A screen inserted mid-run without datasets in the
        current batch ends that batch (``ended_by: "screen_inserted"``), and
        sampling continues in a new batch of the same file
        (``previous_batch`` set), within the same ``n_samples`` /
        ``duration_s`` budget.
    batch_id : str, optional
        Name of the first batch, as in :func:`snapshot`. Batches started by
        a screen insertion get generated IDs.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    ValueError
        If not exactly one of ``n_samples`` / ``duration_s`` is given,
        ``rate_hz``, ``n_samples`` or ``duration_s`` is not positive,
        ``batch_id`` is invalid, or no PVs resolve. Raised before any PV is
        read.
    RuntimeError
        If every PV fails to read on a batch's first row.
    """
    if (n_samples is None) == (duration_s is None):
        raise ValueError("Provide exactly one of n_samples or duration_s.")
    if rate_hz <= 0:
        raise ValueError("rate_hz must be positive.")
    if n_samples is not None and n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if duration_s is not None and duration_s <= 0:
        raise ValueError("duration_s must be positive.")
    if n_samples is None:
        # Preallocate an upper bound; _run breaks the loop on the real
        # monotonic deadline and _truncate_to_written shrinks to what
        # actually fit. +1 to leave room for the always-written first
        # sample regardless of duration vs cadence rounding.
        n_samples = math.ceil(duration_s * rate_hz) + 1

    return _run(
        areas,
        extra_pvs,
        path=path,
        container=None,
        n_samples=n_samples,
        rate_hz=rate_hz,
        duration_s=duration_s,
        run_source=run_source,
        notes=notes,
        metadata=metadata,
        caget_timeout=caget_timeout,
        include_inactive=include_inactive,
        model_pvs_only=model_pvs_only,
        beampath=beampath,
        exclude_device_types=exclude_device_types,
        gate_screens=gate_screens,
        batch_id=batch_id,
    )

"""Method-triggered PV snapshots appended to one HDF5 archive file.

Intended for Badger environments: create one :class:`Snapshotter` per run and
call :meth:`Snapshotter.take_snapshot` from ``get_observables`` whenever a
measurement (FEL pulse intensity, automatic emittance, ...) completes. By
default every call appends a row to one Cropp-spec batch in the same file.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Iterable

import h5py

from ml_tto.archiving.archiver import (
    _append_row,
    _append_row_notes,
    _batch_pvs,
    _check_root,
    _DeadPVs,
    _new_snapshot_batch,
    _PVPlan,
    _read,
    _resolve_plan,
    snapshot,
)

logger = logging.getLogger(__name__)

DEFAULT_SIZE_WARNING_BYTES = 5 * 1000**3  # 5 GB


class ArchiveSizeWarning(UserWarning):
    """The archive file has grown past the configured size threshold."""


class Snapshotter:
    """Owns an open HDF5 archive and appends a PV snapshot per call.

    Parameters
    ----------
    path
        Archive file. Created if missing, appended to if it exists.
    beamline
        slac-db beampath (e.g. ``"cu_hxr"``, case-insensitive); its areas come
        from ``slac_db.device.get_areas``. Ignored for area selection if
        ``areas`` is given.
    areas
        slac-db areas to archive; overrides the beamline's areas.
    extra_pvs
        PVs archived in addition to the areas' accessors.
    size_warning_bytes
        Emit :class:`ArchiveSizeWarning` once the file exceeds this size.
    model_pvs_only
        Archive only the DES PVs ``slac_model`` needs for a LIVE model.
    beampath
        Beam path for klystron beamcodes; defaults to ``beamline.upper()``.
    exclude_device_types
        slac-db device type or types to exclude from areas. Explicit
        ``extra_pvs`` are unaffected.
    single_batch
        Append every snapshot as a row of one batch (default) instead of
        creating a batch per call. Per-call ``notes``/``metadata`` go to
        ``run_information_notes["snapshots"]``, one entry per row. All
        configured PVs are read on every call: failed reads are NaN/``""``
        filled, and a PV that connects without a dataset in the current
        batch starts a new batch, whose notes record ``previous_batch``.
    exclude_device_types
        slac-db device types (e.g. ``["PROF"]``) not to archive.
    gate_screens
        Read a profile monitor's PVs (image, ...) only while its
        ``target_control`` reads 1 (inserted); ``target_control`` itself is
        always read. A screen inserted after the batch started counts as new
        PVs (new batch); rows taken while it is retracted are NaN.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        beamline: str | None = None,
        areas: Iterable[str] | None = None,
        extra_pvs: Iterable[str] = (),
        run_source: str = "LCLS",
        size_warning_bytes: int = DEFAULT_SIZE_WARNING_BYTES,
        caget_timeout: float = 1.0,
        include_inactive: bool = False,
        model_pvs_only: bool = False,
        beampath: str | None = None,
        single_batch: bool = True,
        exclude_device_types: Iterable[str] = (),
        gate_screens: bool = True,
    ):
        self.beamline = beamline
        if areas is not None:
            self.areas = list(areas)
        elif beamline is not None:
            import slac_db.device as _sdb

            self.areas = _sdb.get_areas(beamline.upper())
            if not self.areas:
                raise ValueError(f"Unknown beamline {beamline!r}; no areas in slac-db.")
        else:
            self.areas = []
        self.extra_pvs = list(extra_pvs)
        if not self.areas and not self.extra_pvs:
            raise ValueError("Provide a beamline, areas, or extra_pvs to archive.")

        self.run_source = run_source
        self.size_warning_bytes = size_warning_bytes
        self.caget_timeout = caget_timeout
        self.include_inactive = include_inactive
        self.model_pvs_only = model_pvs_only
        if beampath is None and beamline is not None:
            beampath = beamline.upper()
        self.beampath = beampath
        self.single_batch = single_batch
        self.exclude_device_types = (
            [exclude_device_types]
            if isinstance(exclude_device_types, str)
            else list(exclude_device_types)
        )
        self.gate_screens = gate_screens
        self._batch: h5py.Group | None = None
        self._plan: _PVPlan | None = None
        self._dead = _DeadPVs()
        self._locations: dict[str, str] = {}
        self._size_warned = False

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.path, "a")

    @property
    def file(self) -> h5py.File:
        return self._file

    @property
    def closed(self) -> bool:
        return not self._file.id.valid

    @property
    def size_bytes(self) -> int:
        return os.path.getsize(self.path)

    def take_snapshot(self, notes: str = "", metadata: dict | None = None) -> h5py.Group:
        """Read all configured PVs once and append them as a new batch (or row)."""
        if self.closed:
            raise RuntimeError(f"Snapshotter for {self.path} is closed.")
        if self.single_batch:
            batch = self._take_row(notes, metadata)
        else:
            batch = snapshot(
                self.areas,
                self.extra_pvs,
                group=self._file,
                run_source=self.run_source,
                notes=notes,
                metadata=metadata,
                caget_timeout=self.caget_timeout,
                include_inactive=self.include_inactive,
                model_pvs_only=self.model_pvs_only,
                beampath=self.beampath,
                exclude_device_types=self.exclude_device_types,
                gate_screens=self.gate_screens,
            )
        self._file.flush()
        self._check_size()
        return batch

    def _take_row(self, notes: str, metadata: dict | None) -> h5py.Group:
        """Append a row to the current batch, or start one if the PV set grew.

        Every call reads the full plan (minus dropped PVs). If a PV with no
        dataset in the current batch now has a value (it reconnected, or its
        screen was inserted), the row starts a new batch instead, since a
        batch's datasets are fixed by its first row.
        """
        # Resolve the PV plan once, on the first snapshot.
        if self._plan is None:
            _check_root(self._file)
            plan = _resolve_plan(
                self.areas,
                self.extra_pvs,
                self.include_inactive,
                self.model_pvs_only,
                self.beampath,
                self.exclude_device_types,
                self.gate_screens,
            )
            if not plan.always:
                raise ValueError("No PVs resolved for the requested areas / extras.")
            self._plan = plan
            self._locations = dict(plan.pv_loc())

        pvs, values, ts = _read(self._plan, self.caget_timeout, self._dead)

        previous = self._batch
        if previous is not None:
            # Same PV set as the current batch: just add a row.
            connected = {pv for pv, v in zip(pvs, values) if v is not None}
            new_pvs = sorted(connected - _batch_pvs(previous))
            if not new_pvs:
                _append_row(previous, pvs, values, ts, notes=notes, metadata=metadata)
                return previous
            logger.warning(
                "PVs %s have no dataset in batch %s; starting a new batch",
                new_pvs,
                previous.attrs["ID"],
            )

        batch = _new_snapshot_batch(
            self._file,
            [(pv, self._locations[pv]) for pv in pvs],
            values,
            ts,
            run_source=self.run_source,
            caget_timeout=self.caget_timeout,
            previous_batch=None if previous is None else previous.attrs["ID"],
        )
        _append_row_notes(batch, notes, metadata)
        self._batch = batch
        return batch

    def _check_size(self) -> None:
        size = self.size_bytes
        if size > self.size_warning_bytes and not self._size_warned:
            self._size_warned = True
            msg = (
                f"Archive {self.path} is {size / 1e9:.2f} GB, over the "
                f"{self.size_warning_bytes / 1e9:.2f} GB threshold; consider "
                "starting a new file or trimming archive areas."
            )
            logger.warning(msg)
            warnings.warn(msg, ArchiveSizeWarning, stacklevel=3)

    def close(self) -> None:
        if not self.closed:
            self._file.close()

    def __enter__(self) -> Snapshotter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

"""Method-triggered PV snapshots appended to one HDF5 archive file.

Intended for Badger environments: create one :class:`Snapshotter` per run and
call :meth:`Snapshotter.take_snapshot` from ``get_observables`` whenever a
measurement (FEL pulse intensity, automatic emittance, ...) completes. Every
call appends one Cropp-spec batch to the same file.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import ClassVar, Iterable

import h5py

from ml_tto.archiving.archiver import snapshot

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
        Key into :attr:`BEAMLINE_AREAS` (e.g. ``"cu_hxr"``). Ignored for area
        selection if ``areas`` is given.
    areas
        slac-db areas to archive; overrides the beamline default.
    extra_pvs
        PVs archived in addition to the areas' accessors.
    size_warning_bytes
        Emit :class:`ArchiveSizeWarning` once the file exceeds this size.
    model_pvs_only
        Archive only the DES PVs ``slac_model`` needs for a LIVE model.
    beampath
        Beam path for klystron beamcodes; defaults to ``beamline.upper()``.
    """

    # slac-db area names; defaults mirror the areas each Badger resource tunes.
    BEAMLINE_AREAS: ClassVar[dict[str, tuple[str, ...]]] = {
        "cu_hxr": ("GUN", "L0", "DL1", "L1", "BC1", "L2", "BC2", "L3", "LTUH"),
        "cu_sxr": ("GUN", "L0", "DL1", "L1", "BC1", "L2", "BC2", "L3", "LTUS"),
        "sc_hxr": ("GUNB", "HTR", "COL0", "BC1B", "COL1", "BC2B", "EMIT2", "DOG", "LTUH"),
        "sc_sxr": ("GUNB", "HTR", "COL0", "BC1B", "COL1", "BC2B", "EMIT2", "DOG", "LTUS"),
        "sc_bsyd": ("GUNB", "HTR", "COL0", "BC1B", "COL1", "BC2B", "EMIT2", "SLTD"),
        "sc_diag0": ("GUNB", "L0B", "HTR", "DIAG0"),
    }

    def __init__(
        self,
        path: str | Path,
        *,
        beamline: str | None = None,
        areas: Iterable[str] | None = None,
        extra_pvs: Iterable[str] = (),
        run_source: str = "LCLS",
        size_warning_bytes: int = DEFAULT_SIZE_WARNING_BYTES,
        caget_timeout: float = 10.0,
        include_inactive: bool = False,
        model_pvs_only: bool = False,
        beampath: str | None = None,
    ):
        if beamline is not None and beamline not in self.BEAMLINE_AREAS:
            raise ValueError(
                f"Unknown beamline {beamline!r}; expected one of {sorted(self.BEAMLINE_AREAS)}."
            )
        self.beamline = beamline
        self._areas = list(areas) if areas is not None else None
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
        self._size_warned = False

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.path, "a")

    @property
    def areas(self) -> list[str]:
        if self._areas is not None:
            return self._areas
        if self.beamline is not None:
            return list(self.BEAMLINE_AREAS[self.beamline])
        return []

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
        """Read all configured PVs once and append them as a new batch."""
        if self.closed:
            raise RuntimeError(f"Snapshotter for {self.path} is closed.")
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
        )
        self._file.flush()
        self._check_size()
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

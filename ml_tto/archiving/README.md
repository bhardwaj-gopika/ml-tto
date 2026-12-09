# ml_tto.archiving

Area-based EPICS PV archiver. Given one or more beamline areas defined in
[`slac-db`](https://github.com/slaclab/slac-db) (plus any extra PVs you
pass explicitly), reads the PV values with `epics.caget_many` and writes
them to a single HDF5 file following
[Eric Cropp's data-sharing SPEC v0.1.2](https://github.com/ericcropp/Data_Sharing).

## Quick start

```python
from ml_tto.archiving import snapshot, continuous

# one-shot read
snapshot(
    areas="GUN",
    extra_pvs=["OTRS:IN20:571:XRMS"],
    path="/data/gb/gun_snap.h5",
    metadata={"operator": "gb", "purpose": "baseline"},
)

# fixed-rate stream
continuous(
    areas=["GUN", "HTR"],
    path="/data/gb/stream.h5",
    rate_hz=2.0,
    n_samples=600,                   # or duration_s=300
)
```

Exactly one of `n_samples` / `duration_s` must be set for `continuous`.
Both entry points return the output `Path`.

### Appending snapshots to an existing file

Pass an open, writable `h5py.File` (or `h5py.Group`) as `group=` instead
of `path=`. Each call adds a new batch and appends its ID to the group's
`@IDs`; the new batch group is returned.

```python
import h5py
from ml_tto.archiving import snapshot

with h5py.File("/data/gb/gun_snaps.h5", "a") as f:
    snapshot("GUN", group=f, notes="before quad change")
    # ... change something ...
    snapshot("GUN", group=f, notes="after quad change")
```

The group is treated as the spec root, so pass the file itself to get a
spec-conformant file. An existing `@Data_Standard_Version` that differs
from `0.1.2` is rejected before any PVs are read. If a snapshot fails,
the file is left as it was (no partial batch, `@IDs` unchanged).

### Method-triggered snapshots (`Snapshotter`)

For callers like Badger environments that want a snapshot per measurement
rather than on a timer. A `Snapshotter` holds one open archive file (created
or appended to) and, by default, appends each `take_snapshot()` call as a
row of one batch.

```python
from ml_tto.archiving import Snapshotter

snap = Snapshotter("/data/gb/run_archive.h5", beamline="cu_hxr")  # or areas=[...]
snap.take_snapshot(notes="emittance", metadata={"emittance_x": 0.42})
snap.take_snapshot(notes="fel_pulse_intensity")
snap.close()                                     # or use as a context manager
```

- `beamline` is any slac-db beampath; its areas come from
  `slac_db.device.get_areas` (the full beampath, through the dumps).
  `areas=` overrides them.
- The file is flushed after every snapshot.
- Once the file passes 5 GB (`size_warning_bytes`), an
  `ArchiveSizeWarning` is emitted (once per instance) and logged.
  Snapshots keep going.
- `metadata` may contain numpy scalars/arrays; they're converted for JSON.
- `model_pvs_only=True` limits area PVs to what a LIVE model needs (see below);
  `beampath` defaults to `beamline.upper()`.
- `single_batch=True` (default) appends each snapshot as a row of one batch
  (shape `(N, ...)`, like `continuous`); `single_batch=False` makes one
  batch per call. Per-call `notes`/`metadata` are stored in order under
  `run_information_notes["snapshots"]`.
- In single-batch mode every configured PV is read on each call. A PV
  that drops out is NaN/`""` filled in the current batch. A PV that
  connects without a dataset in the current batch (e.g. it was in
  `missing_pvs`) starts a new batch, whose notes record `previous_batch`.
  A PV that stays dead costs up to `CAGET_ATTEMPTS` × `caget_timeout`
  (per `caget_many` call) per snapshot until it is dropped (see *Failed
  reads*).

### Named batches (e.g. a background measurement)

By default each batch is named by a generated md5 ID. Pass `batch_id` to
name it explicitly; the name becomes the batch's group name and `@ID`
(the spec only requires IDs to be non-empty and unique in the file). It
can't contain `/` or reuse an existing ID; both are rejected before any
PV is read.

```python
with Snapshotter("/data/gb/sol_scan.h5", areas=["GUN", "L0"]) as snap:
    for i in range(20):                       # shutter closed
        snap.take_snapshot(notes=f"background {i}", batch_id="background")
    for point in scan:                        # shutter open
        batch = snap.take_snapshot(metadata={"solenoid": point})
        print(batch.attrs["ID"], snap.last_batch_id)   # read the ID back

with h5py.File("/data/gb/sol_scan.h5", "r") as f:
    background = f["background"]              # look it up by name
```

- In `Snapshotter` (single-batch mode), calls with the same `batch_id`
  append rows to that batch, creating it on first use; calls without one
  never go into a named batch, so the two can be interleaved.
- A named batch is never split: a PV that connects later without a
  dataset in it is not archived in it (with a warning).
- `snapshot(..., batch_id=...)` and `Snapshotter(single_batch=False)`
  make a new batch per call, so each name can be used once.
  `continuous(..., batch_id=...)` names the first batch; batches started
  by a screen insertion get generated IDs.

## What gets archived

For each area, PVs come from `slac_db.device.get_all_accessors(device)` —
the curated accessor→PV mapping, not the full address book. Extras are
appended verbatim with `location=""`. Dedup is applied across overlapping
areas; first area to introduce a PV wins the `@location` tag.

### Screens (profile monitors)

Screen images (e.g. 1024×1024 on OTR2) dominate the data volume, so by
default (`gate_screens=True`) profile monitors (slac-db device type `PROF`)
are only archived while inserted:

- The screen's `target_control` accessor (e.g. `OTRS:IN20:571:PNEUMATIC`)
  is read on every snapshot/sample and archived.
- Its other accessors (image, resolution, ...) are read in a second
  `caget_many` only if `target_control` reads `1` (inserted).
- Retracted screens' PVs are not listed in `missing_pvs`. In a multi-row
  batch, rows taken while a screen is retracted are left unwritten: they
  read back as NaN and take no disk space.
- A screen inserted after its batch started has no datasets yet, so it
  starts a new batch in the same file, whose notes record
  `previous_batch`. For `continuous` the old batch is marked
  `ended_by: "screen_inserted"` and sampling carries on within the same
  `n_samples` / `duration_s` budget. The sample that saw the insertion
  becomes the new batch's first row, keeping its timestamp, with the
  inserted screen's PVs read right after it (other PVs are not re-read).
- In `continuous`, a screen that was already inserted when its batch
  started, but whose PVs all failed, is listed in `missing_pvs` and does
  not start a new batch on later samples. Its PVs are attempted again
  (one new batch) only if it is retracted and re-inserted.
- A profile monitor without a `target_control` accessor is archived
  ungated (a warning is logged).

`gate_screens=False` restores reading every screen PV.

Screen images are archived as 2D `(rows, cols)` arrays, so a batch's image
dataset is `(N, rows, cols)` (`@num_feature_dims = 2`) rather than the raw
flat waveform:

- Each read of a profile monitor's `image` accessor (e.g.
  `YAGS:IN20:241:Image:ArrayData`) is reshaped (C order) with its `n_row` /
  `n_col` PVs from the same acquisition. For areaDetector cameras the shape
  is `(Image:ArraySize1_RBV, Image:ArraySize0_RBV)`: slac-db's `n_row` is
  `ArraySize0_RBV`, which is the image width. For older cameras it is
  `(N_OF_ROW, N_OF_COL)`.
- Waveform values beyond `rows × cols` (padding) are dropped.
- If the size PVs are missing or invalid, or the waveform is shorter than
  `rows × cols`, the image is archived flat with a warning. Like any
  shape change, a read whose image size differs from the batch's first
  row is written as NaN with a warning.
- Images passed as `extra_pvs` without their screen's area are not
  reshaped.

Pass `exclude_device_types=["PROF"]` to `build_pv_list`, `snapshot`,
`continuous`, or `Snapshotter` to omit devices with those slac-db device
types. A single type string is also accepted. Matching is case-sensitive,
and explicitly supplied `extra_pvs` are still included.

With `model_pvs_only=True` (on `snapshot`, `continuous`, `build_pv_list`,
`Snapshotter`), each device is instead resolved with
[`slac_model.live.get_model_pvs`](https://github.com/slaclab/slac-model/blob/main/slac_model/live.py):
`BDES` for magnets, amplitude/phase/beamcode DES PVs for cavities, `x`/`y`/`tmit`
for BPMs, and image, size, bit depth, orientation and resolution PVs for
profile monitors. Devices `get_model_pvs` can't resolve (unsupported device
types, cavities without `beampath="CU_HXR"`/`"CU_SXR"`) are skipped with a
`UserWarning` and contribute no PVs. Requires `pip install ml_tto[model]`.
Screens are gated as above in this mode too: a profile monitor's model PVs
(image, size, resolution, ...) are only read while it is inserted, and its
`target_control` PV is archived alongside them.

## File layout (Cropp SPEC v0.1.2)

```
<file>.h5
├── @Data_Standard_Version = "0.1.2"
├── @IDs = [<batch_id>]
└── <batch_id>/
    ├── @batch_dims = (N,)
    ├── @run_information_source
    ├── @run_information_date
    ├── @run_information_notes             # JSON: metadata, missing_pvs,
    │                                      # requested_rate_hz, achieved_rate_hz
    └── observables/
        ├── Timestamp                      # (N,) ISO-8601 UTF-8
        └── <PV>                           # (N, *feat) float64 or vlen UTF-8
```

String-valued PVs (status/enum PVs like `*:ACCESS`, `*:ABORT`) are stored
as vlen UTF-8; numeric scalars and waveforms as float64 with NaN padding
for missing reads. The dataset name is the full PV; `@location` carries
the originating area.

## Rate limits

`rate_hz` is a **target**, not a guarantee. The loop is bounded by
`caget_many` round-trip.

Measured on LCLS (GUN accessor set) at `rate_hz=1000` (no pacing):

| config              |  PVs  | achieved rate | cycle time |
|---------------------|-------|---------------|------------|
| 25% subset          |   19  | 339 Hz        | 3.0 ms     |
| 50% subset          |   38  | 177 Hz        | 5.6 ms     |
| 100% accessor set   |   76  | 91 Hz         | 11 ms      |
| full address book   | 10012 | 0.53 Hz       | 1900 ms    |

**Scaling law:** cycle time ≈ **0.15 ms per PV**, linear, near-zero fixed
overhead. Safe sustained rate (half the ceiling, for headroom) is:

> `safe_Hz ≈ 1 / (0.0003 × N_PVs)`

Beam rate (120 Hz) is **unreachable** from Python / `caget_many`. For
beam-synchronous archiving use EPICS monitors or BSA.

Each output file carries `achieved_rate_hz` and `requested_rate_hz` in
`run_information_notes` so callers can see what they actually got.

## Measured per-area data volume (LCLS, accessor sets)

Produced with `examples/archive_area_sizing.py` — one `caget_many` per
area, Hz estimated from the 0.15 ms/PV law, MB/s = est_Hz × bytes/sample:

| area  | PVs  | miss | sample size | est Hz | est MB/s |
|-------|------|------|-------------|--------|----------|
| GUN   |   76 |   0  |    600 B    |  87.7  |   0.053  |
| HTR   |  320 |   6  |  427.1 KB   |  20.8  |   9.111  |
| DIAG0 |  274 |   0  |    5.5 MB   |  24.3  | 139.302  |

**Caveats on these numbers**

- The Hz estimate is calibrated on scalar-only PVs (GUN). Areas with
  cameras (HTR, DIAG0) have large waveforms where per-PV time is likely
  higher than 0.15 ms, so **est Hz is an upper bound** and **est MB/s is
  a lower bound** on real-time data pressure.
- `miss` counts PVs whose first read returned None (not connected / stale
  slac_db entry). Non-zero `miss` is a prompt to eyeball the PV list.
- `sample size` is total bytes per sample across every resolved PV.

## Examples

Three ready-to-run scripts live in `examples/`:

| script                        | purpose                                              |
|-------------------------------|------------------------------------------------------|
| `archive_gun_smoke.py`        | end-to-end smoke test: resolve, snapshot, short stream |
| `archive_rate_benchmark.py`   | unpaced sweep; measures the Hz ceiling for an area    |
| `archive_area_sizing.py`      | per-area table of PV count, sample size, est MB/s     |

All three take `--area`/`--areas` and `--outdir`. See each script's
docstring for details.

## Durability

Datasets are preallocated and written per-sample (`d[i] = value`), but
not flushed per sample — HDF5 buffers go to disk when the file closes
(`finally: f.close()`). A clean exit (success or Python exception) is
safe; a `kill -9` or power loss can drop the tail of the samples. If you
need per-sample durability, open an issue and we'll add a `flush_every`
kwarg.

## Caveats

- `@units = ""` on every dataset. `slac_db` accessor rows don't expose
  units uniformly; post-process the file if you need them.
- `@bin_size = 1.0`, `@offset = 0.0` for waveform/image PVs — placeholders
  required by the Cropp spec when `num_feature_dims > 0`. Not physical
  calibration.
- PVs that return None on the first read (after retries, see *Failed
  reads*) are dropped (not written) and listed under
  `run_information_notes.missing_pvs`. Later shape mismatches get
  NaN-filled with a warning; the loop keeps going.

## Failed reads

Each sample's `Timestamp` should match when its values were read, so a
failed read is retried as a whole rather than patched up PV by PV:

- `caget_many` is called with `timeout` and `connection_timeout` both set
  to `caget_timeout` (default 1 s).
- If any PV returns None, the full acquisition (all PVs, including the
  screen-gated second read) is retried, up to `CAGET_ATTEMPTS` (3)
  attempts in total, via `tenacity`.
- The sample's `Timestamp` is taken at the start of the attempt whose
  values are written.
- PVs still failing after the last attempt are written as NaN (`""` for
  strings) and logged as a warning.
- A PV that fails `DROP_AFTER_FAILURES` (3) acquisitions in a row is
  dropped with a warning: it is no longer passed to `caget_many` for the
  rest of the `continuous()` run or `Snapshotter`, so it stops costing
  retries. Its rows stay NaN; it is not re-tried if it comes back.

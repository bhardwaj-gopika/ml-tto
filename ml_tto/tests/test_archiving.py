import json
import sys
import time
import types
import warnings
from datetime import datetime

import h5py
import numpy as np
import pytest


def _install_fake_slac_db(
    areas_to_devices, device_to_accessors, beampath_to_areas=None, device_types=None
):
    module = types.ModuleType("slac_db")
    device_mod = types.ModuleType("slac_db.device")

    def get_areas(beampath=None):
        return sorted((beampath_to_areas or {}).get(beampath, []))

    def get_devices(area=None, device_type=None, beampath=None, include_inactive=False):
        devices = list(areas_to_devices.get(area, []))
        if device_type is None:
            return devices
        wanted = [device_type] if isinstance(device_type, str) else list(device_type)
        return [d for d in devices if (device_types or {}).get(d) in wanted]

    def get_all_accessors(device):
        return dict(device_to_accessors.get(device, {}))

    device_mod.get_areas = get_areas
    device_mod.get_devices = get_devices
    device_mod.get_all_accessors = get_all_accessors
    module.device = device_mod
    sys.modules["slac_db"] = module
    sys.modules["slac_db.device"] = device_mod


def _install_fake_slac_model(device_to_model_pvs):
    module = types.ModuleType("slac_model")
    live_mod = types.ModuleType("slac_model.live")

    def get_model_pvs(devices, beampath=None):
        # Like slac_model: unsupported devices are skipped with a warning.
        pvs = []
        for d in devices:
            if d not in device_to_model_pvs:
                warnings.warn(f"Skipping device {d!r}: unsupported device type", stacklevel=2)
                continue
            pvs.extend(device_to_model_pvs[d])
        return pvs

    live_mod.get_model_pvs = get_model_pvs
    module.live = live_mod
    sys.modules["slac_model"] = module
    sys.modules["slac_model.live"] = live_mod


def _install_fake_epics(caget_many_fn):
    module = types.ModuleType("epics")

    def caget_many(pvs, timeout=None, connection_timeout=None):
        return caget_many_fn(pvs, timeout=timeout)

    module.caget_many = caget_many
    sys.modules["epics"] = module


@pytest.fixture
def archiver(request):
    missing = object()
    originals = {
        name: sys.modules.get(name, missing)
        for name in ("slac_db", "slac_db.device", "slac_model", "slac_model.live", "epics")
    }

    def restore_modules():
        for name, previous in originals.items():
            if previous is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    request.addfinalizer(restore_modules)

    _install_fake_slac_db(
        areas_to_devices={
            "GUNB": ["SOLN:IN20:121", "QUAD:IN20:121"],
            "HTR": ["QUAD:IN20:121", "QUAD:IN20:361"],
            "DL1": ["QUAD:IN20:361", "OTRS:IN20:571", "YAGS:IN20:241"],
        },
        device_to_accessors={
            "SOLN:IN20:121": {"BACT": "SOLN:IN20:121:BACT", "BCTRL": "SOLN:IN20:121:BCTRL"},
            "QUAD:IN20:121": {"BACT": "QUAD:IN20:121:BACT", "BCTRL": "QUAD:IN20:121:BCTRL"},
            "QUAD:IN20:361": {"BACT": "QUAD:IN20:361:BACT"},
            "OTRS:IN20:571": {
                "image": "OTRS:IN20:571:IMAGE",
                "resolution": "OTRS:IN20:571:RESOLUTION",
                "target_control": "OTRS:IN20:571:PNEUMATIC",
            },
            # profile monitor without a target_control accessor
            "YAGS:IN20:241": {"image": "YAGS:IN20:241:IMAGE"},
        },
        beampath_to_areas={"SC_DIAG0": ["GUNB", "L0B", "HTR", "DIAG0"]},
        device_types={"OTRS:IN20:571": "PROF", "YAGS:IN20:241": "PROF", "QUAD:IN20:361": "QUAD"},
    )
    for name in ("ml_tto.archiving", "ml_tto.archiving.archiver", "ml_tto.archiving.snapshotter"):
        sys.modules.pop(name, None)
    from ml_tto.archiving import archiver as mod

    yield mod


@pytest.fixture
def snapshotter_mod(archiver):
    from ml_tto.archiving import snapshotter

    return snapshotter


@pytest.fixture
def typed_devices(archiver):
    _install_fake_slac_db(
        areas_to_devices={
            "A": ["OTRS:1", "QUAD:1"],
            "B": ["OTRS:1", "SOLN:1"],
        },
        device_to_accessors={
            "OTRS:1": {"IMAGE": "OTRS:1:IMAGE"},
            "QUAD:1": {"BACT": "QUAD:1:BACT"},
            "SOLN:1": {"BACT": "SOLN:1:BACT"},
        },
        device_types={"OTRS:1": "PROF", "QUAD:1": "QUAD", "SOLN:1": "SOLN"},
    )
    return archiver


@pytest.mark.parametrize("exclude", ["PROF", ["PROF"], iter(["PROF"])])
def test_build_pv_list_excludes_db_device_types(typed_devices, exclude):
    assert typed_devices.build_pv_list(
        ["A", "B"], extra_pvs=["OTRS:1:IMAGE"], exclude_device_types=exclude
    ) == [
        ("QUAD:1:BACT", "A"),
        ("SOLN:1:BACT", "B"),
        ("OTRS:1:IMAGE", ""),
    ]


def test_exclude_multiple_types_before_model_lookup(typed_devices):
    _install_fake_slac_model({"SOLN:1": ["SOLN:1:BDES"]})
    assert typed_devices.build_pv_list(
        ["A", "B"], model_pvs_only=True, exclude_device_types=["PROF", "QUAD"]
    ) == [("SOLN:1:BDES", "B")]


def test_exclude_types_uses_include_inactive(typed_devices, monkeypatch):
    import slac_db.device as device

    calls = []
    get_devices = device.get_devices

    def recording_get_devices(*args, **kwargs):
        calls.append(kwargs)
        return get_devices(*args, **kwargs)

    monkeypatch.setattr(device, "get_devices", recording_get_devices)
    assert typed_devices.build_pv_list(
        "A", include_inactive=True, exclude_device_types=["PROF", "QUAD"]
    ) == []
    assert len(calls) == 3  # excluded types, screens, all devices
    assert all(call["include_inactive"] is True for call in calls)


@pytest.mark.parametrize("method", ["snapshot", "continuous", "single", "multiple"])
def test_archive_excludes_device_types(typed_devices, tmp_path, method):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))
    path = tmp_path / "archive.h5"
    kwargs = dict(
        areas=["A", "B"],
        extra_pvs=["OTRS:1:IMAGE"],
        exclude_device_types=iter(["PROF"]),
    )
    if method == "snapshot":
        typed_devices.snapshot(path=path, **kwargs)
    elif method == "continuous":
        typed_devices.continuous(path=path, n_samples=1, **kwargs)
    else:
        from ml_tto.archiving import Snapshotter

        with Snapshotter(path, single_batch=method == "single", **kwargs) as s:
            s.take_snapshot()
            s.take_snapshot()
    with h5py.File(path, "r") as f:
        for batch_id in _ids(f):
            obs = f[batch_id]["observables"]
            assert set(obs) == {"Timestamp", "QUAD:1:BACT", "SOLN:1:BACT", "OTRS:1:IMAGE"}
            assert obs["OTRS:1:IMAGE"].attrs["location"] == ""


def test_build_pv_list_dedup_and_extras(archiver):
    pv_loc = archiver.build_pv_list(
        ["GUNB", "HTR"],
        extra_pvs=["OTRS:IN20:571:XRMS", "QUAD:IN20:121:BACT"],
    )
    pvs = [p for p, _ in pv_loc]
    locs = dict(pv_loc)

    assert pvs.count("QUAD:IN20:121:BACT") == 1
    assert locs["SOLN:IN20:121:BACT"] == "GUNB"
    assert locs["QUAD:IN20:121:BACT"] == "GUNB"
    assert locs["QUAD:IN20:361:BACT"] == "HTR"
    assert locs["OTRS:IN20:571:XRMS"] == ""
    assert pvs[-1] == "OTRS:IN20:571:XRMS"


def test_build_pv_list_model_pvs_only(archiver):
    _install_fake_slac_model(
        {
            "SOLN:IN20:121": ["SOLN:IN20:121:BDES"],
            "QUAD:IN20:121": ["QUAD:IN20:121:BDES"],
            "QUAD:IN20:361": ["QUAD:IN20:361:BDES"],
        }
    )
    pv_loc = archiver.build_pv_list(
        ["GUNB", "HTR"], extra_pvs=["X:Y:1:Z"], model_pvs_only=True, beampath="CU_HXR"
    )
    assert pv_loc == [
        ("SOLN:IN20:121:BDES", "GUNB"),
        ("QUAD:IN20:121:BDES", "GUNB"),
        ("QUAD:IN20:361:BDES", "HTR"),
        ("X:Y:1:Z", ""),
    ]


def test_build_pv_list_model_pvs_only_skips_unsupported_devices(archiver):
    _install_fake_slac_model({"SOLN:IN20:121": ["SOLN:IN20:121:BDES"]})
    with pytest.warns(UserWarning, match="Skipping device 'QUAD:IN20:121'"):
        pv_loc = archiver.build_pv_list(["GUNB"], model_pvs_only=True)
    assert pv_loc == [("SOLN:IN20:121:BDES", "GUNB")]


def test_snapshot_writes_spec_conformant_h5(archiver, tmp_path):
    image = np.arange(12, dtype=np.float64).reshape(3, 4)

    def fake_caget(pvs, timeout=None):
        return [image if pv.endswith(":IMAGE") else float(i) for i, pv in enumerate(pvs)]

    _install_fake_epics(fake_caget)

    out = tmp_path / "snap.h5"
    archiver.snapshot(
        ["GUNB"],
        extra_pvs=["OTRS:IN20:571:IMAGE"],
        path=out,
        run_source="TEST",
    )

    with h5py.File(out, "r") as f:
        assert f.attrs["Data_Standard_Version"] == "0.1.2"
        ids = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["IDs"]]
        assert len(ids) == 1
        batch = f[ids[0]]
        assert tuple(batch.attrs["batch_dims"]) == (1,)
        assert batch.attrs["run_information_source"] == "TEST"

        obs = batch["observables"]
        ts = obs["Timestamp"]
        assert ts.shape == (1,)
        raw = ts[0]
        ts_str = raw.decode() if isinstance(raw, bytes) else raw
        datetime.fromisoformat(ts_str)
        assert ts.attrs["read_only"]
        assert ts.attrs["num_feature_dims"] == 0

        scalar = obs["SOLN:IN20:121:BACT"]
        assert scalar.shape == (1,)
        assert scalar.attrs["location"] == "GUNB"
        assert scalar.attrs["num_feature_dims"] == 0
        assert scalar.attrs["read_only"]

        img = obs["OTRS:IN20:571:IMAGE"]
        assert img.shape == (1, 3, 4)
        assert img.attrs["location"] == ""
        assert img.attrs["num_feature_dims"] == 2
        assert img.attrs["bin_size"] == 1.0
        assert img.attrs["offset"] == 0.0
        np.testing.assert_array_equal(img[0], image)


def test_snapshot_handles_string_pv(archiver, tmp_path):
    def fake_caget(pvs, timeout=None):
        return [
            "READY" if pv.endswith(":ACCESS") else 1.5
            for pv in pvs
        ]

    _install_fake_epics(fake_caget)

    out = tmp_path / "snap_str.h5"
    archiver.snapshot(
        [],
        extra_pvs=["LGPS:IN20:1:BACT", "LGPS:IN20:1:ACCESS"],
        path=out,
    )

    with h5py.File(out, "r") as f:
        (batch_id,) = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["IDs"]]
        obs = f[batch_id]["observables"]

        s = obs["LGPS:IN20:1:ACCESS"]
        assert h5py.check_string_dtype(s.dtype) is not None
        raw = s[0]
        val = raw.decode() if isinstance(raw, bytes) else raw
        assert val == "READY"

        n = obs["LGPS:IN20:1:BACT"]
        assert n.dtype == np.float64
        assert n[0] == 1.5


def _ids(root):
    return [s.decode() if isinstance(s, bytes) else s for s in root.attrs["IDs"]]


def test_snapshot_appends_batches_to_open_group(archiver, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    out = tmp_path / "multi.h5"
    with h5py.File(out, "w") as f:
        b1 = archiver.snapshot("GUNB", group=f)
        b2 = archiver.snapshot("HTR", group=f)
        assert isinstance(b1, h5py.Group) and isinstance(b2, h5py.Group)

    with h5py.File(out, "r") as f:
        ids = _ids(f)
        assert len(ids) == 2 and len(set(ids)) == 2
        assert f.attrs["Data_Standard_Version"] == "0.1.2"
        for bid in ids:
            assert tuple(f[bid].attrs["batch_dims"]) == (1,)
            assert f[bid]["observables"]["Timestamp"].shape == (1,)
        assert "QUAD:IN20:361:BACT" in f[ids[1]]["observables"]
        assert "QUAD:IN20:361:BACT" not in f[ids[0]]["observables"]


def test_snapshot_appends_to_existing_archive(archiver, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    out = tmp_path / "existing.h5"
    archiver.snapshot("GUNB", path=out)
    with h5py.File(out, "r") as f:
        (first_id,) = _ids(f)

    with h5py.File(out, "a") as f:
        archiver.snapshot("GUNB", group=f)

    with h5py.File(out, "r") as f:
        ids = _ids(f)
        assert ids[0] == first_id and len(ids) == 2
        assert set(ids) == set(f.keys())


def test_snapshot_group_rejects_version_mismatch_before_reading(archiver, tmp_path):
    calls = {"n": 0}

    def fake_caget(pvs, timeout=None):
        calls["n"] += 1
        return [1.0] * len(pvs)

    _install_fake_epics(fake_caget)

    with h5py.File(tmp_path / "old.h5", "w") as f:
        f.attrs["Data_Standard_Version"] = "0.0.1"
        with pytest.raises(ValueError, match="Data_Standard_Version"):
            archiver.snapshot("GUNB", group=f)
    assert calls["n"] == 0


def test_snapshot_group_failure_leaves_target_unchanged(archiver, tmp_path, monkeypatch):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    out = tmp_path / "keep.h5"
    archiver.snapshot("GUNB", path=out)

    def boom(*args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(archiver, "_write_sample", boom)
    with h5py.File(out, "a") as f:
        before_ids, before_keys = _ids(f), set(f.keys())
        with pytest.raises(RuntimeError, match="write failed"):
            archiver.snapshot("GUNB", group=f)
        assert _ids(f) == before_ids
        assert set(f.keys()) == before_keys


def test_snapshot_group_on_fresh_group_rolls_back_root_attrs(archiver, tmp_path, monkeypatch):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))
    monkeypatch.setattr(archiver, "_write_sample", lambda *a, **k: 1 / 0)

    with h5py.File(tmp_path / "fresh.h5", "w") as f:
        with pytest.raises(ZeroDivisionError):
            archiver.snapshot("GUNB", group=f)
        assert "IDs" not in f.attrs
        assert "Data_Standard_Version" not in f.attrs
        assert len(f.keys()) == 0


@pytest.mark.parametrize("use_path, use_group", [(True, True), (False, False)])
def test_snapshot_requires_exactly_one_target(archiver, tmp_path, use_path, use_group):
    with h5py.File(tmp_path / "t.h5", "w") as f:
        kwargs = {}
        if use_path:
            kwargs["path"] = tmp_path / "p.h5"
        if use_group:
            kwargs["group"] = f
        with pytest.raises(ValueError, match="exactly one of path or group"):
            archiver.snapshot("GUNB", **kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_samples": 0}, "n_samples must be positive"),
        ({"n_samples": -5}, "n_samples must be positive"),
        ({"duration_s": 0}, "duration_s must be positive"),
        ({"duration_s": -0.1}, "duration_s must be positive"),
        ({}, "Provide exactly one"),
        ({"n_samples": 1, "duration_s": 1.0}, "Provide exactly one"),
    ],
)
def test_continuous_rejects_bad_inputs(archiver, tmp_path, kwargs, match):
    _install_fake_epics(lambda pvs, timeout=None: [0.0] * len(pvs))
    with pytest.raises(ValueError, match=match):
        archiver.continuous("GUNB", path=tmp_path / "x.h5", rate_hz=1.0, **kwargs)


def test_continuous_duration_stops_at_deadline(archiver, tmp_path):
    counter = {"n": 0}

    def fake_caget(pvs, timeout=None):
        counter["n"] += 1
        time.sleep(0.12)  # each cycle ~120 ms; rate_hz=50 asks for 20 ms
        return [float(counter["n"] + i) for i, _ in enumerate(pvs)]

    _install_fake_epics(fake_caget)

    out = tmp_path / "duration.h5"
    t0 = time.monotonic()
    archiver.continuous("GUNB", path=out, rate_hz=50.0, duration_s=0.3)
    elapsed = time.monotonic() - t0

    # Should NOT run the ceil(0.3 * 50) + 1 = 16 preallocated iterations
    # (that would take >= 16 * 0.12 = 1.92 s). Must stop near 0.3 s.
    assert elapsed < 1.0, f"duration mode did not stop at deadline: {elapsed:.3f}s"

    with h5py.File(out, "r") as f:
        ids = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["IDs"]]
        batch = f[ids[0]]
        n_written = int(batch.attrs["batch_dims"][0])
        assert 1 <= n_written <= 4  # ~0.3s / 0.12s per cycle
        notes = json.loads(batch.attrs["run_information_notes"])
        assert "interrupted" not in notes  # clean duration exit != interrupted
        assert notes["samples_written"] == n_written
        assert notes["duration_s_requested"] == 0.3

        assert batch["observables"]["Timestamp"].shape == (n_written,)


def test_continuous_truncates_on_interrupt(archiver, tmp_path):
    counter = {"n": 0}

    def fake_caget(pvs, timeout=None):
        counter["n"] += 1
        if counter["n"] >= 4:
            raise KeyboardInterrupt("simulated Ctrl-C")
        return [float(counter["n"] + i) for i, _ in enumerate(pvs)]

    _install_fake_epics(fake_caget)

    out = tmp_path / "interrupted.h5"
    with pytest.raises(KeyboardInterrupt):
        archiver.continuous(
            "GUNB",
            path=out,
            rate_hz=50.0,
            n_samples=10,
        )

    with h5py.File(out, "r") as f:
        ids = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["IDs"]]
        batch = f[ids[0]]
        assert tuple(batch.attrs["batch_dims"]) == (3,)
        notes = json.loads(batch.attrs["run_information_notes"])
        assert notes["interrupted"] is True
        assert notes["samples_written"] == 3
        assert notes["samples_preallocated"] == 10

        obs = batch["observables"]
        assert obs["Timestamp"].shape == (3,)
        for name in obs.keys():
            if name == "Timestamp":
                continue
            assert obs[name].shape[0] == 3


def test_continuous_appends_n_samples(archiver, tmp_path):
    counter = {"n": 0}

    def fake_caget(pvs, timeout=None):
        counter["n"] += 1
        return [float(counter["n"] + i) for i, _ in enumerate(pvs)]

    _install_fake_epics(fake_caget)

    out = tmp_path / "stream.h5"
    archiver.continuous(
        "GUNB",
        path=out,
        rate_hz=50.0,
        n_samples=5,
        metadata={"operator": "test"},
    )

    with h5py.File(out, "r") as f:
        ids = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["IDs"]]
        batch = f[ids[0]]
        assert tuple(batch.attrs["batch_dims"]) == (5,)
        notes = json.loads(batch.attrs["run_information_notes"])
        assert notes["metadata"] == {"operator": "test"}
        assert notes["requested_rate_hz"] == 50.0
        assert "achieved_rate_hz" in notes
        assert notes["achieved_rate_hz"] > 0

        obs = batch["observables"]
        ts = obs["Timestamp"]
        assert ts.shape == (5,)
        strs = [s.decode() if isinstance(s, bytes) else s for s in ts[:]]
        parsed = [datetime.fromisoformat(s) for s in strs]
        assert parsed == sorted(parsed)

        scalar_pvs = [k for k in obs.keys() if k != "Timestamp"]
        assert scalar_pvs, "expected at least one PV dataset"
        for pv in scalar_pvs:
            d = obs[pv]
            assert d.shape == (5,)
            assert np.all(np.diff(d[:]) == 1.0)


def test_snapshotter_appends_each_call_to_one_file(snapshotter_mod, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    out = tmp_path / "run" / "archive.h5"
    S = snapshotter_mod.Snapshotter
    with S(out, areas=["GUNB"], extra_pvs=["X:Y:1:Z"], single_batch=False) as s:
        b1 = s.take_snapshot(notes="emittance", metadata={"emittance_x": np.float32(1.5)})
        b2 = s.take_snapshot(notes="fel_pulse_intensity", metadata={"n": np.int64(3)})
        names = [b1.name.strip("/"), b2.name.strip("/")]
        assert not s.closed
    assert s.closed

    with h5py.File(out, "r") as f:
        ids = _ids(f)
        assert ids == names
        n1 = json.loads(f[ids[0]].attrs["run_information_notes"])
        n2 = json.loads(f[ids[1]].attrs["run_information_notes"])
        assert n1["notes"] == "emittance" and n1["metadata"] == {"emittance_x": 1.5}
        assert n2["metadata"] == {"n": 3}
        assert "X:Y:1:Z" in f[ids[0]]["observables"]


def test_snapshotter_single_batch_appends_rows(snapshotter_mod, tmp_path):
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(pvs)
        # Second read: BCTRL drops out.
        return [None if len(calls) > 1 and pv.endswith("BCTRL") else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)

    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"], single_batch=True) as s:
        b1 = s.take_snapshot(notes="emittance", metadata={"emittance_x": np.float32(1.5)})
        b2 = s.take_snapshot(notes="fel_pulse_intensity")
        assert b1.name == b2.name

    with h5py.File(out, "r") as f:
        ids = _ids(f)
        assert len(ids) == 1
        batch = f[ids[0]]
        assert list(batch.attrs["batch_dims"]) == [2]
        obs = batch["observables"]
        assert obs["Timestamp"].shape == (2,)
        bactl = obs["SOLN:IN20:121:BACT"][:]
        assert bactl.shape == (2,) and bactl[0] == 1.0
        assert np.isnan(obs["SOLN:IN20:121:BCTRL"][1])
        notes = json.loads(batch.attrs["run_information_notes"])
        assert notes["snapshots"] == [
            {"notes": "emittance", "metadata": {"emittance_x": 1.5}},
            {"notes": "fel_pulse_intensity"},
        ]


def test_snapshotter_single_batch_is_default(snapshotter_mod, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"]) as s:
        s.take_snapshot()
        s.take_snapshot()

    with h5py.File(out, "r") as f:
        ids = _ids(f)
        assert len(ids) == 1
        assert list(f[ids[0]].attrs["batch_dims"]) == [2]


def test_snapshotter_new_batch_when_pv_connects(snapshotter_mod, archiver, tmp_path):
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(pvs)
        # X:Y:1:Z is down for the first two snapshots (all attempts), then connects.
        down = len(calls) <= 2 * archiver.CAGET_ATTEMPTS
        return [None if pv == "X:Y:1:Z" and down else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)

    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"], extra_pvs=["X:Y:1:Z"]) as s:
        b1 = s.take_snapshot(notes="a")
        assert s.take_snapshot(notes="b").name == b1.name
        b2 = s.take_snapshot(notes="c")
        assert b2.name != b1.name
        assert s.take_snapshot(notes="d").name == b2.name
        assert all("X:Y:1:Z" in pvs for pvs in calls)

    with h5py.File(out, "r") as f:
        id1, id2 = _ids(f)
        first, second = f[id1], f[id2]
        assert list(first.attrs["batch_dims"]) == [2]
        assert list(second.attrs["batch_dims"]) == [2]
        assert "X:Y:1:Z" not in first["observables"]
        assert list(second["observables"]["X:Y:1:Z"][:]) == [1.0, 1.0]
        n1 = json.loads(first.attrs["run_information_notes"])
        n2 = json.loads(second.attrs["run_information_notes"])
        assert n1["missing_pvs"] == ["X:Y:1:Z"]
        assert "missing_pvs" not in n2
        assert n2["previous_batch"] == id1
        assert [r["notes"] for r in n1["snapshots"]] == ["a", "b"]
        assert [r["notes"] for r in n2["snapshots"]] == ["c", "d"]


def test_snapshotter_single_batch_all_missing_leaves_file_unchanged(snapshotter_mod, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [None] * len(pvs))

    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"]) as s:
        with pytest.raises(RuntimeError, match="All PVs returned None"):
            s.take_snapshot()

    with h5py.File(out, "r") as f:
        assert len(f.keys()) == 0
        assert "IDs" not in f.attrs


def test_snapshotter_appends_to_existing_file(snapshotter_mod, archiver, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    out = tmp_path / "existing.h5"
    archiver.snapshot("GUNB", path=out)
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"]) as s:
        s.take_snapshot()

    with h5py.File(out, "r") as f:
        assert len(_ids(f)) == 2


def test_snapshotter_warns_once_over_size_threshold(snapshotter_mod, tmp_path):
    import warnings

    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    with snapshotter_mod.Snapshotter(tmp_path / "a.h5", areas=["GUNB"], size_warning_bytes=1) as s:
        with pytest.warns(snapshotter_mod.ArchiveSizeWarning, match="threshold"):
            s.take_snapshot()
        with warnings.catch_warnings():
            warnings.simplefilter("error", snapshotter_mod.ArchiveSizeWarning)
            s.take_snapshot()


def test_snapshotter_no_warning_under_threshold(snapshotter_mod, tmp_path):
    import warnings

    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    with snapshotter_mod.Snapshotter(tmp_path / "a.h5", areas=["GUNB"]) as s:
        with warnings.catch_warnings():
            warnings.simplefilter("error", snapshotter_mod.ArchiveSizeWarning)
            s.take_snapshot()


def test_snapshotter_beamline_areas(snapshotter_mod, tmp_path):
    S = snapshotter_mod.Snapshotter
    with S(tmp_path / "a.h5", beamline="sc_diag0") as s:
        assert s.areas == ["DIAG0", "GUNB", "HTR", "L0B"]
    with S(tmp_path / "b.h5", beamline="sc_diag0", areas=["HTR"]) as s:
        assert s.areas == ["HTR"]


@pytest.mark.parametrize(
    "kwargs, match",
    [({"beamline": "nope"}, "Unknown beamline"), ({}, "Provide a beamline")],
)
def test_snapshotter_rejects_bad_config(snapshotter_mod, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        snapshotter_mod.Snapshotter(tmp_path / "a.h5", **kwargs)
    assert not (tmp_path / "a.h5").exists()


def test_snapshotter_model_pvs_only(snapshotter_mod, tmp_path):
    _install_fake_slac_model(
        {"SOLN:IN20:121": ["SOLN:IN20:121:BDES"], "QUAD:IN20:121": ["QUAD:IN20:121:BDES"]}
    )
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))

    S = snapshotter_mod.Snapshotter
    with S(tmp_path / "a.h5", beamline="cu_hxr", areas=["GUNB"], model_pvs_only=True) as s:
        assert s.beampath == "CU_HXR"
        batch = s.take_snapshot()
        assert sorted(batch["observables"]) == [
            "QUAD:IN20:121:BDES",
            "SOLN:IN20:121:BDES",
            "Timestamp",
        ]


def test_snapshotter_closed_raises(snapshotter_mod, tmp_path):
    s = snapshotter_mod.Snapshotter(tmp_path / "a.h5", areas=["GUNB"])
    s.close()
    with pytest.raises(RuntimeError, match="closed"):
        s.take_snapshot()


SCREEN_STATUS = "OTRS:IN20:571:PNEUMATIC"
SCREEN_PVS = {"OTRS:IN20:571:IMAGE", "OTRS:IN20:571:RESOLUTION"}


def _screen_epics(inserted_by_call):
    """Fake caget_many: screen status from ``inserted_by_call`` per status read.

    Returns the list of PV lists requested, one entry per caget_many call.
    """
    calls = []
    status_reads = []

    def fake_caget(pvs, timeout=None):
        calls.append(list(pvs))
        out = []
        for pv in pvs:
            if pv == SCREEN_STATUS:
                status_reads.append(pv)
                out.append(inserted_by_call[len(status_reads) - 1])
            elif pv.endswith(":IMAGE"):
                out.append(np.ones((2, 3)))
            else:
                out.append(1.0)
        return out

    _install_fake_epics(fake_caget)
    return calls


def _read_pvs(calls):
    return {pv for pvs in calls for pv in pvs}


def test_build_pv_list_screens_and_exclusions(archiver):
    pvs = {pv for pv, _ in archiver.build_pv_list(["DL1"])}
    assert SCREEN_PVS | {SCREEN_STATUS, "YAGS:IN20:241:IMAGE", "QUAD:IN20:361:BACT"} == pvs

    pvs = {pv for pv, _ in archiver.build_pv_list(["DL1"], exclude_device_types=["PROF"])}
    assert pvs == {"QUAD:IN20:361:BACT"}


def test_snapshot_skips_retracted_screen(archiver, tmp_path):
    calls = _screen_epics([0])
    out = tmp_path / "snap.h5"
    archiver.snapshot(["DL1"], path=out)

    assert not SCREEN_PVS & _read_pvs(calls)
    with h5py.File(out, "r") as f:
        batch = f[_ids(f)[0]]
        obs = batch["observables"]
        assert obs[SCREEN_STATUS][0] == 0
        assert not SCREEN_PVS & set(obs)
        # profile monitor without target_control is archived ungated
        assert "YAGS:IN20:241:IMAGE" in obs
        assert "missing_pvs" not in json.loads(batch.attrs["run_information_notes"])


def test_snapshot_reads_inserted_screen(archiver, tmp_path):
    _screen_epics([1])
    out = tmp_path / "snap.h5"
    archiver.snapshot(["DL1"], path=out)

    with h5py.File(out, "r") as f:
        obs = f[_ids(f)[0]]["observables"]
        assert SCREEN_PVS <= set(obs)
        assert obs["OTRS:IN20:571:IMAGE"].shape == (1, 2, 3)


def test_snapshot_gate_screens_off_reads_everything(archiver, tmp_path):
    calls = _screen_epics([0])
    archiver.snapshot(["DL1"], path=tmp_path / "snap.h5", gate_screens=False)
    assert SCREEN_PVS <= _read_pvs(calls)


def test_snapshotter_screen_insert_and_retract(snapshotter_mod, tmp_path):
    calls = _screen_epics([0, 1, 0])
    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["DL1"]) as s:
        b1 = s.take_snapshot()
        n_retracted = len(calls)
        b2 = s.take_snapshot()  # inserted: new PVs -> new batch
        assert b2.name != b1.name
        mark = len(calls)
        assert s.take_snapshot().name == b2.name  # retracted again: same batch
        assert not SCREEN_PVS & _read_pvs(calls[:n_retracted] + calls[mark:])

    with h5py.File(out, "r") as f:
        _, id2 = _ids(f)
        obs = f[id2]["observables"]
        image = obs["OTRS:IN20:571:IMAGE"]
        assert image.shape == (2, 2, 3)
        np.testing.assert_array_equal(image[0], np.ones((2, 3)))
        assert np.isnan(image[1]).all()
        assert list(obs[SCREEN_STATUS][:]) == [1.0, 0.0]


def test_continuous_new_batch_when_screen_inserted(archiver, tmp_path):
    # status reads: batch 1 rows 0-1 retracted; read 3 sees it inserted and
    # ends batch 1; batch 2 rows 0-1 inserted
    _screen_epics([0, 0, 1, 1, 1])
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=4)

    with h5py.File(out, "r") as f:
        id1, id2 = _ids(f)
        first, second = f[id1], f[id2]
        assert list(first.attrs["batch_dims"]) == [2]
        assert list(second.attrs["batch_dims"]) == [2]
        assert not SCREEN_PVS & set(first["observables"])
        assert second["observables"]["OTRS:IN20:571:IMAGE"].shape == (2, 2, 3)
        n1 = json.loads(first.attrs["run_information_notes"])
        n2 = json.loads(second.attrs["run_information_notes"])
        assert n1["ended_by"] == "screen_inserted"
        assert "ended_by" not in n2
        assert n2["previous_batch"] == id1


def test_continuous_screen_retracted_mid_run(archiver, tmp_path):
    calls = _screen_epics([1, 1, 0])
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=3)

    assert "OTRS:IN20:571:IMAGE" not in calls[-1]
    with h5py.File(out, "r") as f:
        image = f[_ids(f)[0]]["observables"]["OTRS:IN20:571:IMAGE"]
        assert image.shape == (3, 2, 3)
        assert not np.isnan(image[:2]).any()
        assert np.isnan(image[2]).all()


def test_read_retries_full_acquisition(archiver, tmp_path):
    calls = []
    attempt_started = []

    def fake_caget(pvs, timeout=None):
        attempt_started.append(datetime.now().astimezone())
        calls.append(list(pvs))
        # BCTRL is down for the first two attempts.
        return [None if pv.endswith("BCTRL") and len(calls) < 3 else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)
    out = tmp_path / "snap.h5"
    archiver.snapshot(["GUNB"], path=out)

    assert len(calls) == 3
    assert calls[0] == calls[1] == calls[2]  # every attempt re-reads all PVs
    with h5py.File(out, "r") as f:
        batch = f[_ids(f)[0]]
        obs = batch["observables"]
        assert obs["SOLN:IN20:121:BCTRL"][0] == 1.0
        assert "missing_pvs" not in json.loads(batch.attrs["run_information_notes"])
        ts = datetime.fromisoformat(obs["Timestamp"][0].decode())
        # stamped at the attempt the values came from, not the first one
        assert attempt_started[1] < ts <= attempt_started[2]


def test_read_writes_nan_and_warns_after_attempts(archiver, tmp_path, caplog):
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(pvs)
        # BCTRL drops out after the first row.
        return [None if len(calls) > 1 and pv.endswith("BCTRL") else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)
    out = tmp_path / "stream.h5"
    with caplog.at_level("WARNING", logger="ml_tto.archiving.archiver"):
        archiver.continuous("GUNB", path=out, rate_hz=1000.0, n_samples=3)

    assert len(calls) == 1 + 2 * archiver.CAGET_ATTEMPTS
    failed = [r for r in caplog.records if "failed after" in r.getMessage()]
    assert len(failed) == 2
    assert "SOLN:IN20:121:BCTRL" in failed[0].getMessage()
    with h5py.File(out, "r") as f:
        obs = f[_ids(f)[0]]["observables"]
        bctrl = obs["SOLN:IN20:121:BCTRL"][:]
        assert bctrl[0] == 1.0 and np.isnan(bctrl[1:]).all()
        assert (obs["SOLN:IN20:121:BACT"][:] == 1.0).all()


def test_caget_timeout_is_also_connection_timeout(archiver, tmp_path):
    seen = []
    module = types.ModuleType("epics")

    def caget_many(pvs, timeout=None, connection_timeout=None):
        seen.append((timeout, connection_timeout))
        return [1.0] * len(pvs)

    module.caget_many = caget_many
    sys.modules["epics"] = module

    archiver.snapshot(["GUNB"], path=tmp_path / "a.h5")
    archiver.snapshot(["GUNB"], path=tmp_path / "b.h5", caget_timeout=0.5)
    assert seen == [(1.0, 1.0), (0.5, 0.5)]


def test_snapshotter_stops_reading_dead_pv(snapshotter_mod, archiver, tmp_path, caplog):
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(list(pvs))
        return [None if pv.endswith("BCTRL") else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)
    n = archiver.DROP_AFTER_FAILURES
    out = tmp_path / "archive.h5"
    with caplog.at_level("WARNING", logger="ml_tto.archiving.archiver"):
        with snapshotter_mod.Snapshotter(out, areas=["GUNB"]) as s:
            for _ in range(n + 2):
                s.take_snapshot()

    # every attempt of the first n snapshots, then one clean read per snapshot
    assert len(calls) == n * archiver.CAGET_ATTEMPTS + 2
    assert all("SOLN:IN20:121:BCTRL" in pvs for pvs in calls[: n * archiver.CAGET_ATTEMPTS])
    assert not any("BCTRL" in pv for pvs in calls[n * archiver.CAGET_ATTEMPTS :] for pv in pvs)
    dropped = [r for r in caplog.records if "no longer reading" in r.getMessage()]
    assert len(dropped) == 1 and "SOLN:IN20:121:BCTRL" in dropped[0].getMessage()
    with h5py.File(out, "r") as f:
        obs = f[_ids(f)[0]]["observables"]
        assert obs["Timestamp"].shape == (n + 2,)
        assert "SOLN:IN20:121:BCTRL" not in obs  # missing on the first read
        assert (obs["SOLN:IN20:121:BACT"][:] == 1.0).all()


def test_continuous_stops_reading_pv_that_drops_out(archiver, tmp_path):
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(list(pvs))
        return [None if len(calls) > 1 and pv.endswith("BCTRL") else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)
    n = archiver.DROP_AFTER_FAILURES
    out = tmp_path / "stream.h5"
    archiver.continuous("GUNB", path=out, rate_hz=1000.0, n_samples=n + 3)

    assert len(calls) == 1 + n * archiver.CAGET_ATTEMPTS + 2
    with h5py.File(out, "r") as f:
        bctrl = f[_ids(f)[0]]["observables"]["SOLN:IN20:121:BCTRL"][:]
        assert bctrl[0] == 1.0 and np.isnan(bctrl[1:]).all()


def test_dead_pv_streak_resets_on_success(archiver):
    dead = archiver._DeadPVs()
    for v in [None] * (archiver.DROP_AFTER_FAILURES - 1) + [1.0] + [None] * (
        archiver.DROP_AFTER_FAILURES - 1
    ):
        dead.update(["A"], [v])
    assert not dead.dropped
    dead.update(["A"], [None])
    assert dead.dropped == {"A"}


def _dead_screen_epics(status_by_read):
    """Fake caget_many: screen status per status read; gated screen PVs never connect."""
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(list(pvs))
        out = []
        for pv in pvs:
            if pv == SCREEN_STATUS:
                n = sum(p == SCREEN_STATUS for c in calls for p in c)
                out.append(status_by_read[n - 1])
            else:
                out.append(None if pv in SCREEN_PVS else 1.0)
        return out

    _install_fake_epics(fake_caget)
    return calls


def test_continuous_inserted_screen_with_dead_pvs_does_not_roll_over(archiver, tmp_path):
    calls = _dead_screen_epics([1] * 100)
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=10)

    with h5py.File(out, "r") as f:
        (batch_id,) = _ids(f)
        batch = f[batch_id]
        assert list(batch.attrs["batch_dims"]) == [10]
        notes = json.loads(batch.attrs["run_information_notes"])
        assert SCREEN_PVS <= set(notes["missing_pvs"])
        assert "ended_by" not in notes
    # gated PVs only attempted on the first read (all attempts), not retried per row
    assert sum(bool(SCREEN_PVS & set(c)) for c in calls) == archiver.CAGET_ATTEMPTS


def test_continuous_reinserted_screen_with_dead_pvs_rolls_over_once(archiver, tmp_path):
    a = archiver.CAGET_ATTEMPTS
    # in on the first read (all attempts), retracted for a row, then in again
    calls = _dead_screen_epics([1] * a + [0] + [1] * 100)
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=10)

    with h5py.File(out, "r") as f:
        dims = [int(f[i].attrs["batch_dims"][0]) for i in _ids(f)]
    assert dims == [2, 8]
    assert sum(bool(SCREEN_PVS & set(c)) for c in calls) == 2 * a


def _raise_on_read(pvs, timeout=None):
    raise OSError("CA unavailable")


@pytest.mark.parametrize("method", ["snapshot", "continuous"])
@pytest.mark.parametrize(
    "caget, error",
    [
        (lambda pvs, timeout=None: [None] * len(pvs), RuntimeError),
        (_raise_on_read, OSError),
    ],
)
def test_failed_first_read_leaves_existing_file(archiver, tmp_path, method, caget, error):
    out = tmp_path / "existing.h5"
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))
    archiver.snapshot(["GUNB"], path=out)
    before = out.read_bytes()

    _install_fake_epics(caget)
    with pytest.raises(error):
        if method == "snapshot":
            archiver.snapshot(["GUNB"], path=out)
        else:
            archiver.continuous(["GUNB"], path=out, rate_hz=1000.0, n_samples=2)
    assert out.read_bytes() == before


def test_continuous_polls_status_pv_missing_on_first_read(archiver, tmp_path):
    # status: down for every attempt of the first read, then retracted, then inserted
    status = [None] * archiver.CAGET_ATTEMPTS + [0, 1, 1, 1]
    calls = _screen_epics(status)
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=4)

    with h5py.File(out, "r") as f:
        id1, id2 = _ids(f)
        first, second = f[id1], f[id2]
        n1 = json.loads(first.attrs["run_information_notes"])
        assert SCREEN_STATUS in n1["missing_pvs"]
        assert n1["ended_by"] == "screen_inserted"
        assert list(first.attrs["batch_dims"]) == [2]
        assert SCREEN_STATUS not in first["observables"]
        obs = second["observables"]
        assert SCREEN_PVS <= set(obs)
        assert list(obs[SCREEN_STATUS][:]) == [1.0, 1.0]
    assert SCREEN_PVS & _read_pvs(calls)


def test_continuous_keeps_sample_that_detected_insertion(archiver, tmp_path):
    calls = _screen_epics([0, 1, 0])
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=2)

    # status read twice; the detecting sample is not replaced by a third read
    assert sum(SCREEN_STATUS in c for c in calls) == 2
    assert set(calls[-1]) == SCREEN_PVS  # then only the newly enabled PVs
    with h5py.File(out, "r") as f:
        id1, id2 = _ids(f)
        first, second = f[id1]["observables"], f[id2]["observables"]
        assert list(first[SCREEN_STATUS][:]) == [0.0]
        assert list(second[SCREEN_STATUS][:]) == [1.0]
        np.testing.assert_array_equal(second["OTRS:IN20:571:IMAGE"][0], np.ones((2, 3)))
        # the carried row keeps the timestamp of the read that detected insertion
        assert second["Timestamp"][0] > first["Timestamp"][0]
        assert "missing_pvs" not in json.loads(f[id2].attrs["run_information_notes"])


def test_snapshot_named_batch(archiver, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))
    out = tmp_path / "bg.h5"
    archiver.snapshot(["GUNB"], path=out, batch_id="background")
    with h5py.File(out, "a") as f:
        assert _ids(f) == ["background"]
        assert f["background"].attrs["ID"] == "background"
        archiver.snapshot(["GUNB"], group=f, batch_id="after")
        assert _ids(f) == ["background", "after"]


@pytest.mark.parametrize("bad", ["", "a/b", 3])
def test_snapshot_rejects_bad_batch_id(archiver, tmp_path, bad):
    calls = []
    _install_fake_epics(lambda pvs, timeout=None: calls.append(pvs) or [1.0] * len(pvs))
    with pytest.raises(ValueError, match="batch_id"):
        archiver.snapshot(["GUNB"], path=tmp_path / "x.h5", batch_id=bad)
    assert not calls  # rejected before reading any PV


def test_snapshot_duplicate_batch_id_leaves_file_unchanged(archiver, tmp_path):
    calls = []
    _install_fake_epics(lambda pvs, timeout=None: calls.append(pvs) or [1.0] * len(pvs))
    out = tmp_path / "bg.h5"
    archiver.snapshot(["GUNB"], path=out, batch_id="background")
    n_calls, before = len(calls), out.read_bytes()
    with h5py.File(out, "a") as f:
        with pytest.raises(ValueError, match="already exists"):
            archiver.snapshot(["GUNB"], group=f, batch_id="background")
    assert len(calls) == n_calls
    assert out.read_bytes() == before


def test_continuous_names_first_batch(archiver, tmp_path):
    _screen_epics([0, 1, 1, 1])
    out = tmp_path / "stream.h5"
    archiver.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=3, batch_id="bg")
    with h5py.File(out, "r") as f:
        first, second = _ids(f)
        assert first == "bg"
        assert len(second) == 32  # generated md5 ID
        assert json.loads(f[second].attrs["run_information_notes"])["previous_batch"] == "bg"


def test_snapshotter_named_batches(snapshotter_mod, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))
    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"]) as s:
        for i in range(3):
            assert s.take_snapshot(notes=f"bg {i}", batch_id="background").name == "/background"
        assert s.last_batch_id == "background"
        scan = s.take_snapshot(notes="scan 0")  # not appended to the named batch
        scan_id = s.last_batch_id
        assert scan_id != "background"
        s.take_snapshot(notes="bg after", batch_id="background")  # back to the named batch
        assert s.take_snapshot(notes="scan 1").name == scan.name

    with h5py.File(out, "r") as f:
        assert _ids(f) == ["background", scan_id]
        bg = f["background"]
        assert list(bg.attrs["batch_dims"]) == [4]
        notes = json.loads(bg.attrs["run_information_notes"])
        assert [r["notes"] for r in notes["snapshots"]] == ["bg 0", "bg 1", "bg 2", "bg after"]
        assert list(f[scan_id].attrs["batch_dims"]) == [2]


def test_snapshotter_named_batch_is_not_split(snapshotter_mod, archiver, tmp_path, caplog):
    calls = []

    def fake_caget(pvs, timeout=None):
        calls.append(pvs)
        # X:Y:1:Z is down for the first snapshot (all attempts), then connects.
        down = len(calls) <= archiver.CAGET_ATTEMPTS
        return [None if pv == "X:Y:1:Z" and down else 1.0 for pv in pvs]

    _install_fake_epics(fake_caget)
    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["GUNB"], extra_pvs=["X:Y:1:Z"]) as s:
        with caplog.at_level("WARNING", logger="ml_tto.archiving.snapshotter"):
            s.take_snapshot(batch_id="background")
            s.take_snapshot(batch_id="background")
    assert any("named batch background" in r.getMessage() for r in caplog.records)
    with h5py.File(out, "r") as f:
        assert _ids(f) == ["background"]
        assert list(f["background"].attrs["batch_dims"]) == [2]
        assert "X:Y:1:Z" not in f["background"]["observables"]


def test_snapshotter_multi_batch_named(snapshotter_mod, tmp_path):
    _install_fake_epics(lambda pvs, timeout=None: [1.0] * len(pvs))
    with snapshotter_mod.Snapshotter(tmp_path / "a.h5", areas=["GUNB"], single_batch=False) as s:
        s.take_snapshot(batch_id="background")
        assert s.last_batch_id == "background"
        with pytest.raises(ValueError, match="already exists"):
            s.take_snapshot(batch_id="background")


# areaDetector screen (slac-db: n_row -> ArraySize0_RBV = width) and an older
# VME screen (N_OF_ROW / N_OF_COL)
AD_SCREEN = "YAGS:IN20:241"
AD_IMAGE = f"{AD_SCREEN}:Image:ArrayData"
AD_STATUS = f"{AD_SCREEN}:PNEUMATIC"
VME_IMAGE = "YAGS:IN20:921:IMAGE"


@pytest.fixture
def image_screens(archiver):
    _install_fake_slac_db(
        areas_to_devices={"DL1": [AD_SCREEN, "QUAD:1"], "SPEC": ["YAGS:IN20:921"]},
        device_to_accessors={
            AD_SCREEN: {
                "image": AD_IMAGE,
                "n_row": f"{AD_SCREEN}:Image:ArraySize0_RBV",
                "n_col": f"{AD_SCREEN}:Image:ArraySize1_RBV",
                "target_control": AD_STATUS,
            },
            "YAGS:IN20:921": {
                "image": VME_IMAGE,
                "n_row": "YAGS:IN20:921:N_OF_ROW",
                "n_col": "YAGS:IN20:921:N_OF_COL",
            },
            "QUAD:1": {"BACT": "QUAD:1:BACT"},
        },
        device_types={AD_SCREEN: "PROF", "YAGS:IN20:921": "PROF", "QUAD:1": "QUAD"},
    )
    return archiver


def _image_epics(inserted_by_call=None, width=4, height=3, n_values=None):
    """Fake caget_many for :func:`image_screens`: images are flat
    ``arange(n_values)`` (default ``width * height``), sizes ``width`` x
    ``height``; ``AD_STATUS`` reads ``inserted_by_call`` per status read
    (always inserted if ``None``). Returns the PV lists requested."""
    calls = []
    status_reads = []
    size = {
        "Image:ArraySize0_RBV": width,
        "Image:ArraySize1_RBV": height,
        "N_OF_COL": width,
        "N_OF_ROW": height,
    }

    def fake_caget(pvs, timeout=None):
        calls.append(list(pvs))
        out = []
        for pv in pvs:
            suffix = pv.split(":", 3)[-1]
            if pv == AD_STATUS:
                status_reads.append(pv)
                out.append(1 if inserted_by_call is None else inserted_by_call[len(status_reads) - 1])
            elif pv in (AD_IMAGE, VME_IMAGE):
                out.append(np.arange(n_values or width * height, dtype=float))
            elif suffix in size:
                out.append(float(size[suffix]))
            else:
                out.append(1.0)
        return out

    _install_fake_epics(fake_caget)
    return calls


def _expected_image(width=4, height=3):
    return np.arange(width * height, dtype=float).reshape(height, width)


@pytest.mark.parametrize("gate_screens", [True, False])
def test_snapshot_reshapes_screen_images(image_screens, tmp_path, gate_screens):
    _image_epics()
    out = tmp_path / "snap.h5"
    image_screens.snapshot(["DL1", "SPEC"], path=out, gate_screens=gate_screens)

    with h5py.File(out, "r") as f:
        obs = f[_ids(f)[0]]["observables"]
        for pv in (AD_IMAGE, VME_IMAGE):
            assert obs[pv].shape == (1, 3, 4)
            assert obs[pv].attrs["num_feature_dims"] == 2
            np.testing.assert_array_equal(obs[pv][0], _expected_image())
        # size PVs are still archived as read
        assert obs[f"{AD_SCREEN}:Image:ArraySize0_RBV"][0] == 4


def test_snapshotter_reshapes_screen_images(image_screens, snapshotter_mod, tmp_path):
    _image_epics()
    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["DL1"]) as s:
        s.take_snapshot()
        s.take_snapshot(batch_id="background")
        s.take_snapshot()

    with h5py.File(out, "r") as f:
        main, background = _ids(f)
        assert f[main]["observables"][AD_IMAGE].shape == (2, 3, 4)
        assert f[background]["observables"][AD_IMAGE].shape == (1, 3, 4)
        np.testing.assert_array_equal(f[main]["observables"][AD_IMAGE][1], _expected_image())


def test_continuous_reshapes_image_of_screen_inserted_mid_run(image_screens, tmp_path):
    _image_epics([0, 1, 1])
    out = tmp_path / "stream.h5"
    image_screens.continuous(["DL1"], path=out, rate_hz=1000.0, n_samples=3)

    with h5py.File(out, "r") as f:
        id1, id2 = _ids(f)
        assert AD_IMAGE not in f[id1]["observables"]
        image = f[id2]["observables"][AD_IMAGE]
        assert image.shape == (2, 3, 4)
        np.testing.assert_array_equal(image[:], [_expected_image()] * 2)


def test_reshape_drops_waveform_padding(image_screens, tmp_path):
    _image_epics(n_values=20)
    out = tmp_path / "snap.h5"
    image_screens.snapshot(["DL1"], path=out)

    with h5py.File(out, "r") as f:
        np.testing.assert_array_equal(
            f[_ids(f)[0]]["observables"][AD_IMAGE][0], _expected_image()
        )


@pytest.mark.parametrize("width", [0, float("nan"), 5])  # invalid, invalid, too few values
def test_image_left_flat_when_it_cant_be_reshaped(image_screens, tmp_path, caplog, width):
    _image_epics(width=width, n_values=12)
    out = tmp_path / "snap.h5"
    with caplog.at_level("WARNING", logger="ml_tto.archiving.archiver"):
        image_screens.snapshot(["DL1"], path=out)

    assert any(f"Can't reshape {AD_IMAGE}" in r.getMessage() for r in caplog.records)
    with h5py.File(out, "r") as f:
        assert f[_ids(f)[0]]["observables"][AD_IMAGE].shape == (1, 12)


def test_snapshotter_model_pvs_only_gates_screens(image_screens, snapshotter_mod, tmp_path):
    ad_size = [f"{AD_SCREEN}:Image:ArraySize0_RBV", f"{AD_SCREEN}:Image:ArraySize1_RBV"]
    _install_fake_slac_model({AD_SCREEN: [AD_IMAGE, *ad_size], "QUAD:1": ["QUAD:1:BDES"]})
    calls = _image_epics([0, 1])
    out = tmp_path / "archive.h5"
    with snapshotter_mod.Snapshotter(out, areas=["DL1"], model_pvs_only=True) as s:
        b1 = s.take_snapshot()  # retracted: screen PVs not read
        n_retracted = len(calls)
        b2 = s.take_snapshot()  # inserted: new batch with the image
        assert b2.name != b1.name

    assert not {AD_IMAGE, *ad_size} & _read_pvs(calls[:n_retracted])
    with h5py.File(out, "r") as f:
        id1, id2 = _ids(f)
        assert set(f[id1]["observables"]) == {"Timestamp", "QUAD:1:BDES", AD_STATUS}
        obs = f[id2]["observables"]
        assert set(obs) == {"Timestamp", "QUAD:1:BDES", AD_STATUS, AD_IMAGE, *ad_size}
        np.testing.assert_array_equal(obs[AD_IMAGE][0], _expected_image())

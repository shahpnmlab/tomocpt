"""Gate 12: ``train.label_registration`` measures a constant label offset per dataset and corrects the targets only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
for d in (TESTS, TESTS / "gate11"):  # no conftest.py here: it would shadow tests/conftest.py for the frozen tests
    if str(d) not in sys.path:
        sys.path.append(str(d))
import g11_helpers as H  # noqa: E402
from tomocpt.training import label_registration as LR  # noqa: E402
from utils.tiny import applied_main_config  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_globals():
    with applied_main_config(None):
        yield


TRUE_ANG = np.array([15.0, 5.0, -4.0])  # particle minus label, A (z, y, x)


class Reader:
    """Stands in for a picker: the "volume" already holds a peak at each particle. ``learned`` (voxels) is an offset
    the network has learned from the labels: it stays the same when the input is mirrored."""

    def __init__(self, learned=(0, 0, 0)):
        self.learned, self.training = tuple(learned), True

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode

    def predict_step(self, x, apix=None, classes=None):
        return torch.roll(x, self.learned, (2, 3, 4)).expand(-1, classes.shape[1], -1, -1, -1)


def stores(tmp_path, offset=TRUE_ANG, dataset_id=0, scale=1.0, name="T"):
    """Two levels of one tomogram with particles 160 A wide on a jittered grid; labels are off by ``offset``."""
    rng = np.random.default_rng(3)
    g = np.stack(np.meshgrid(np.arange(150, 850, 230), *[np.arange(150, 1450, 230)] * 2, indexing="ij"), -1).reshape(-1, 3)
    true = g + rng.uniform(-20, 20, g.shape)
    cls = np.arange(len(true)) % 2 + 1  # 120 and 160 A
    out = []
    for level, apix in enumerate((10.0, 12.5)):
        shape = tuple(int(e / apix) for e in (960, 1600, 1600))
        zz = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).astype(np.float32)
        vol = np.zeros(shape, np.float32)
        for p in true / apix:
            vol = np.maximum(vol, scale * np.exp(-((zz - p.astype(np.float32)) ** 2).sum(-1) / (2 * 2.5 ** 2)))
        s = H.write_entry(tmp_path, f"{name}", level, apix, true - offset, cls, shape, [True] * H.C)
        s.meta.dataset_id = dataset_id
        s._vol = vol
        out.append(s)
    return out


ROWS = [0, 1, 2, 3, 4]


@pytest.mark.parametrize("learned", [(0, 0, 0), (-1, 0, 1)])
def test_offset_is_found_and_a_learned_offset_cancels(tmp_path, learned):
    m = Reader(learned)
    est = LR.estimate_offsets(m, stores(tmp_path), ROWS, {}, "cpu")[0]
    assert np.allclose(est["offset"], TRUE_ANG, atol=1.0) and est["n"] >= 60
    assert est["se_vox"].max() < LR.MAX_SE_VOX
    assert m.training  # the mode is restored


def test_offset_is_relative_to_the_stored_labels_when_a_correction_is_in_use(tmp_path):
    est = LR.estimate_offsets(Reader(), stores(tmp_path), ROWS, {0: TRUE_ANG * 0.8}, "cpu")[0]
    assert np.allclose(est["offset"], TRUE_ANG, atol=1.0)


def test_datasets_are_separate_and_faint_peaks_are_not_used(tmp_path):
    ss = (stores(tmp_path, name="A") + stores(tmp_path, offset=-TRUE_ANG, dataset_id=1, name="B")
          + stores(tmp_path, dataset_id=2, scale=0.1, name="C"))
    est = LR.estimate_offsets(Reader(), ss, ROWS, {}, "cpu")
    assert set(est) == {0, 1}
    assert np.allclose(est[1]["offset"], -TRUE_ANG, atol=1.0)


def test_combine_weights_species_equally():
    o = np.concatenate([np.tile([[1.0, 0, 0]], (100, 1)), np.tile([[3.0, 0, 0]], (10, 1))])
    assert np.allclose(LR.combine(o, np.repeat([0, 1], [100, 10]))["offset"], [2, 0, 0])
    assert LR.combine(o[:10], np.zeros(10)) is None


def picking_data(tmp_path, monkeypatch, augment_device):
    from tomocpt.dataManager.otf import OnTheFlyData
    from tomocpt.defaultConfigs.otf_config import OnTheFlyConfig
    from tomocpt.defaultConfigs.scale_config import ScaleConfig
    from tomocpt.defaultConfigs.train_config import AugmentationConfig, RotationMode

    H.write_layout(tmp_path)
    aug = AugmentationConfig()
    aug.rotation_mode, aug.flip_p = RotationMode.flips, 0.0
    data = OnTheFlyData(str(tmp_path), True, batch_size=2, workers_for_data=0, augmentation=aug, scale_cfg=ScaleConfig(),
                        otf=OnTheFlyConfig(augment_device=augment_device, device="cpu"))
    data.setup()
    return data


def test_targets_move_by_the_correction_on_both_data_paths(tmp_path, monkeypatch):
    cpu, gpu = (picking_data(tmp_path / d, monkeypatch, d) for d in ("cpu", "cuda"))
    key = (0, 16, 40, 40)

    def targets(split):
        ds = cpu.dataset_training if split == "train" else cpu.dataset_val
        ds.transform = None
        ds.zoom_aug_max = 1.0
        a = ds[key]["target_data"]
        gd = gpu.dataset_training if split == "train" else gpu.dataset_val
        item = {k: v[None] for k, v in gd[key].items()}
        b = gpu.gpu_val if split == "val" else gpu.gpu_train
        b.zoom_aug_max = 1.0
        return a, b(item)["target_data"][0]

    before = {s: targets(s) for s in ("train", "val")}
    shift = {0: (20.0, -10.0, 0.0)}  # +2, -1, 0 voxels at level 0 (10 A/px)
    cpu.set_label_shifts(shift)
    gpu.set_label_shifts(shift)
    for split, (a0, b0) in before.items():
        a1, b1 = targets(split)
        assert float((a0 - a1).abs().max()) > 0.2
        core = (slice(None, 5), slice(20, 44), slice(20, 44), slice(20, 44))
        for t0, t1 in ((a0, a1), (b0, b1)):
            assert torch.allclose(torch.roll(t0, (2, -1, 0), (1, 2, 3))[core], t1[core], atol=1e-3)
    cpu.set_label_shifts({})
    assert torch.equal(targets("train")[0], before["train"][0])


def test_a_running_worker_sees_a_later_change(tmp_path):
    from torch.utils.data import DataLoader

    class Points(torch.utils.data.Dataset):
        def __init__(self, store):
            self.store = store

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return torch.from_numpy(self.store.points_in_box((0, 0, 0), 64)[:1])

    s = H.write_stores(tmp_path, 1)[0]
    s.label_shift = torch.zeros(3).share_memory_()
    dl = DataLoader(Points(s), num_workers=1, persistent_workers=True)
    a = next(iter(list(dl)))
    s.label_shift.copy_(torch.tensor([0.25, 0.0, 0.0]))
    b = next(iter(list(dl)))
    assert torch.allclose(b - a, torch.tensor([0.25, 0, 0, 0, 0]), atol=1e-5)


def trainer_of(data, epoch):
    return SimpleNamespace(datamodule=data, current_epoch=epoch, is_global_zero=True,
                           strategy=SimpleNamespace(broadcast=lambda v, src=0: v),
                           precision_plugin=SimpleNamespace(forward_context=None))


def test_callback_schedule_gate_and_state(monkeypatch):
    got = []
    data = SimpleNamespace(set_label_shifts=lambda s: got.append(dict(s)), class_table=H.TABLE,
                           stores_train=[SimpleNamespace(meta=SimpleNamespace(dataset_id=d)) for d in (0, 1)])
    good = {"offset": np.array([1.0, 2, 3]), "se": np.full(3, 0.5), "se_vox": np.full(3, 0.05), "n": 50}
    bad = dict(good, se_vox=np.array([0.05, 0.05, 1.0]))
    seen = []
    monkeypatch.setattr(LR, "estimate_offsets", lambda m, s, rows, shifts, *a, **k: seen.append(rows) or {0: good, 1: bad})
    cb = LR.LabelRegistration(start_epoch=2, updates=2)
    for e in range(9):
        cb.on_train_epoch_start(trainer_of(data, e), SimpleNamespace(device="cpu"))
    assert [h["epoch"] for h in cb.history] == [2, 4]
    assert seen[0] == [0, 1, 2, 3, 4]  # no filament
    assert cb.shifts == {0: [1.0, 2.0, 3.0]}
    again = LR.LabelRegistration(2, 2)
    again.load_state_dict(cb.state_dict())
    got.clear()
    again.on_fit_start(trainer_of(data, 5), None)
    assert got == [{0: [1.0, 2.0, 3.0]}]


def test_off_by_default_and_refused_where_it_cannot_work(tmp_path):
    from tomocpt.configManager.cli_options import CLI_FLAGS
    from tomocpt.defaultConfigs.train_config import TrainConfig
    from tomocpt.training.helpers import _setup_callbacks

    assert TrainConfig.label_registration is False
    assert not any("label_registration" in str(f) for f in CLI_FLAGS)
    cfg = H.config(tmp_path, H.write_layout(tmp_path / "s"), mode="picking").train
    model, ck = SimpleNamespace(lr=1e-4), None
    has = lambda: any(isinstance(c, LR.LabelRegistration) for c in _setup_callbacks(cfg, model, ck))
    cfg.sampling = "on_the_fly"
    assert not has()
    cfg.label_registration = True
    assert has()
    cfg.sampling = "chunks"
    with pytest.raises(ValueError, match="on_the_fly"):
        has()

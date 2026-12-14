"""Gate 11c: the arms of ``benchmarks/embed_finetune.py``."""

import dataclasses

from benchmarks.common import TrainSettings, _train_section
from benchmarks.embed_finetune import ARMS, HEAD, recipe
from tomocpt.defaultConfigs.discriminative_config import DiscriminativeConfig


def _train(tmp_path, arm):
    warm, extra = ARMS[arm]
    base = TrainSettings(n_epochs=1, class_head="softmax", extra=recipe(64))
    settings = dataclasses.replace(base, extra={**base.extra, **extra})
    return _train_section(tmp_path, settings, 2, True, tmp_path / "w.ckpt" if warm else None)


def test_head_arms_only_add_the_embedding_settings(tmp_path):
    for plain in ("scratch", "pretrained"):
        a, b = _train(tmp_path, plain), _train(tmp_path, plain + "_head")
        assert b.pop("discriminative") == HEAD and a == b
        assert ("fine_tune_from" in a) == (plain == "pretrained")


def test_head_settings_exist():
    assert set(HEAD) <= {f.name for f in dataclasses.fields(DiscriminativeConfig)}

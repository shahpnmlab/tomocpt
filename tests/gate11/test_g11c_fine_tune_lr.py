"""Gate 11c: ``train.fine_tune_lr``."""

import pytest
import torch

from tomocpt.networks.baseModel import BaseModel


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.swinViT, self.encoder1, self.decoder1, self.out = (torch.nn.Linear(2, 2) for _ in range(4))

    def _get_model_parameters_for_optimizer(self, different_lrs):
        from tomocpt.networks.swinunetr import _get_model_parameters_for_optimizer as f
        return f(self, different_lrs)


def _groups(mode, train_continue="x.ckpt"):
    from tomocpt.mainConfig import MainConfig

    cfg = MainConfig()
    if mode:
        cfg.train.fine_tune_lr = mode
    m = BaseModel.__new__(BaseModel)
    torch.nn.Module.__init__(m)
    m.model = _Net()
    m._hparams = None
    type(m).hparams  # the property exists
    m.save_hyperparameters({"config": cfg, "train_continue": train_continue})
    return m, m._get_model_parameters_for_optimizer()


def test_differential_is_the_default():
    _, g = _groups(None)
    assert {x["lr_mult"] for x in g} == {0.01, 0.1, 1.0}


def test_uniform_trains_every_parameter_at_the_full_rate():
    m, g = _groups("uniform")
    assert all(isinstance(p, torch.nn.Parameter) for p in g)
    assert {id(p) for p in g} == {id(p) for p in m.parameters()} and len(g) == len(list(m.parameters()))


def test_unknown_value_is_refused():
    with pytest.raises(ValueError, match="fine_tune_lr"):
        _groups("full")

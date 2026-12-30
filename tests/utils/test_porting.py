"""Tests for :func:`drvi.utils.port_to_scvi_tools` (drvi-py -> scvi-tools checkpoint migration).

The porter's input is a drvi-py < 0.3.0 ``model.pt``, which can no longer be produced here because the
in-package model was removed in 0.3.0. Instead ``tests/data/porting/`` ships real old-format
checkpoints, each with an ``expected.npz`` holding what the original drvi-py model computed; the ported
checkpoint is loaded in scvi-tools and compared with it. See ``tests/data/porting/README.md``.
"""

import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scvi.external import DRVI

from drvi.utils import port_to_scvi_tools
from drvi.utils.porting import DRVIPortError

_FIXTURES = Path(__file__).parent.parent / "data" / "porting"


def _stage(tmp_path, fixture, version="unchanged", **model_kwargs):
    """Copy a fixture into ``tmp_path`` (the porter writes next to its source) and edit what it saved.

    ``version`` replaces the recorded drvi-py version (None removes it); ``model_kwargs`` are added to
    the saved model arguments.
    """
    src = tmp_path / fixture
    shutil.copytree(_FIXTURES / fixture, src)
    ckpt = torch.load(src / "model.pt", map_location="cpu", weights_only=False)
    if version is None:
        del ckpt["attr_dict"]["registry_"]["drvi_version"]
    elif version != "unchanged":
        ckpt["attr_dict"]["registry_"]["drvi_version"] = version
    ckpt["attr_dict"]["init_params_"]["kwargs"]["model_kwargs"].update(model_kwargs)
    torch.save(ckpt, src / "model.pt")
    return str(src)


_RELU, _GELU = {"activation_fn": torch.nn.ReLU}, {"activation_fn": torch.nn.GELU}
_SINGLE_SPLIT = {"n_split_latent": 1, "split_method": "split_mask", "split_aggregation": "logsumexp"}


@pytest.mark.parametrize(
    ("fixture", "edits", "ported"),
    [
        ("v021_nb_orig", {}, {"gene_likelihood": "nb"}),  # a real drvi-py 0.2.1 checkpoint
        ("default", {"version": "0.2.1", "gene_likelihood": "pnb_softmax"}, {"gene_likelihood": "pnb"}),
        ("default", {"version": "0.2.1", "gene_likelihood": "nb_softmax"}, {"gene_likelihood": "nb"}),
        ("default", {"registry": None}, {"gene_likelihood": "pnb"}),  # recorded by scvi-tools <= 1.3.0
        ("default", {"split_aggregation": "sum"}, {"split_aggregation": "mean"}),
        ("default", {"split_method": "split_map@8"}, {"split_method": "split_map"}),  # @N: the stored width
        ("default", {"use_layer_norm": "decoder"}, {"use_layer_norm": "decoder"}),
        ("default", {"encoder_dropout_rate": 0.3}, {"dropout_rate": 0.3}),
        ("default", {"mean_activation": "identity"}, {"mean_activation": None}),
        ("default", {"mean_activation": "leaky_relu_0.2"}, {"mean_activation": "LeakyReLU_0.2"}),
        ("default", {"mean_activation": torch.nn.ReLU}, {"mean_activation": torch.nn.ReLU}),
        ("default", {"extra_encoder_kwargs": _RELU, "extra_decoder_kwargs": _RELU}, {"activation_fn": "relu"}),
        ("default", {"extra_encoder_kwargs": _GELU, "extra_decoder_kwargs": _GELU}, {"activation_fn": torch.nn.GELU}),
        # n_split_latent=1: drvi-py does not split the latent and never reads the other split arguments
        ("n_split_1", {}, _SINGLE_SPLIT),
        ("n_split_1", {"split_method": "power"}, _SINGLE_SPLIT),
        ("n_split_1", {"split_aggregation": "max"}, _SINGLE_SPLIT),
    ],
)
def test_arguments_ported(tmp_path, fixture, edits, ported):
    dest = port_to_scvi_tools(_stage(tmp_path, fixture, **edits))
    init = torch.load(f"{dest}/model.pt", weights_only=False)["attr_dict"]["init_params_"]
    init = {**init["non_kwargs"], **init["kwargs"]["kwargs"]}
    assert {key: init[key] for key in ported} == ported


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ({"version": "0.1.11"}, "only drvi-py >= 0.2.0"),
        ({"version": "0.2.99"}, "newer than this porter knows"),
        ({"version": "not-a-version"}, "unrecognized drvi-py version"),
        ({"version": None}, "no drvi-py version is recorded"),
        # drvi-py <= 0.2.1 "pnb" (identity mean) and "nb" (exp mean) are not their 0.2.2 namesakes
        ({"version": "0.2.1", "gene_likelihood": "pnb"}, "dropped in drvi 0.2.2"),
        ({"version": "0.2.1", "gene_likelihood": "nb"}, "dropped in drvi 0.2.2"),
        ({"gene_likelihood": "normal"}, "only 'nb' and 'pnb' models can be ported"),
        ({"version": "0.2.1", "gene_likelihood": "poisson_orig"}, "only 'nb' and 'pnb' models can be ported"),
        ({"version": "0.2.8", "split_aggregation": "max"}, "split_aggregation 'max'"),
        ({"covariate_modeling_strategy": "emb"}, "one-hot only"),
        ({"decoder_dropout_rate": 0.1}, "decoder dropout"),
        ({"mean_activation": "swish"}, "mean_activation 'swish'"),
        ({"extra_encoder_kwargs": _RELU}, "different hidden activations"),  # the decoder keeps drvi's ELU
        # scvi-tools' split decoder always uses layer norm and never batch norm
        ({"use_layer_norm": "none"}, "always applies layer normalization in the decoder"),
        ({"use_batch_norm": "encoder"}, "batch normalization"),
        ({"deeply_inject_covariates": True}, "deeply_inject_covariates=True"),
        ({"decoder_layer_factory": object()}, "custom layer factories"),
        ({"extra_decoder_kwargs": {"use_activation": False}}, "extra_decoder_kwargs"),
        # the default fixture stores a split weight for 8 splits and a per-gene dispersion
        ({"n_split_latent": 1}, "does not match the checkpoint"),
        ({"n_split_latent": 2}, "does not match the checkpoint"),
        ({"dispersion": "gene-cell"}, "does not match the checkpoint"),
        ({"some_future_argument": 1}, "unrecognized model argument"),
    ],
)
def test_arguments_rejected(tmp_path, edits, message):
    src = _stage(tmp_path, "default", **edits)
    with pytest.raises(DRVIPortError, match=message):
        port_to_scvi_tools(src)


def test_unknown_layout_rejected(tmp_path):
    src = _stage(tmp_path, "default")
    ckpt = torch.load(f"{src}/model.pt", weights_only=False)
    del ckpt["model_state_dict"]["z_encoder.mean_encoder.fc_layers.Layer 0.0.weight"]
    torch.save(ckpt, f"{src}/model.pt")
    with pytest.raises(DRVIPortError, match="unrecognized checkpoint layout"):
        port_to_scvi_tools(src)


def test_destination(tmp_path):
    src = _stage(tmp_path, "default")
    assert port_to_scvi_tools(src) == f"{src}_scvi_tools"
    with pytest.raises(FileExistsError):
        port_to_scvi_tools(src)
    port_to_scvi_tools(src, overwrite=True)


@pytest.mark.parametrize("fixture", sorted(path.name for path in _FIXTURES.iterdir() if path.is_dir()))
def test_ported_model_matches_drvi_py(tmp_path, fixture):
    """The ported checkpoint, loaded in scvi-tools, computes what the original drvi-py model computed."""
    src = _stage(tmp_path, fixture)
    expected = np.load(f"{src}/expected.npz")  # computed by the drvi-py release that saved the fixture
    counts = expected["X"]
    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"batch": [f"b{i % 2}" for i in range(len(counts))], "cov": [f"c{i % 3}" for i in range(len(counts))]},
            index=[f"cell_{i}" for i in range(len(counts))],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(counts.shape[1])]),
        layers={"counts": counts},
    )

    dest = port_to_scvi_tools(src)
    # without data, the rewritten registry alone must rebuild the model; drvi-only setup arguments are gone
    assert "is_count_data" not in DRVI.load(dest).registry["setup_args"]
    model = DRVI.load(dest, adata=adata)
    assert model.is_trained
    model.module.eval()
    model.module.fully_deterministic = True  # decode the posterior mean instead of a sample
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=adata.n_obs, shuffle=False)))
    with torch.no_grad():
        inference, generative = model.module(tensors, compute_loss=False)
        px = generative["px"]
        actual = {
            "latent": inference["qz"].loc.numpy(),
            "px_mean": px.mean.numpy(),
            "nll": -px.log_prob(tensors["X"]).sum(-1).numpy(),
        }
    for name, value in actual.items():
        np.testing.assert_allclose(value, expected[name], rtol=1e-4, atol=1e-5, err_msg=name)

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scvi

import drvi.internal
from drvi.internal.drvi._constants import DRVI_EMBED_KEYS

DECODER_LOG_TOTAL_KEY = DRVI_EMBED_KEYS.DECODER_LOG_TOTAL_KEY


def _train(setup_kwargs=None, **model_kwargs):
    adata = scvi.data.synthetic_iid(n_genes=20)
    adata.obs["age"] = np.random.normal(size=adata.n_obs)
    adata.obs["size_factor"] = 1.0
    drvi.internal.DRVI.setup_anndata(adata, batch_key="batch", **(setup_kwargs or {}))
    model = drvi.internal.DRVI(adata, n_latent=8, n_hidden=16, **model_kwargs)
    model.train(max_epochs=2, accelerator="cpu")
    embed = ad.AnnData(model.get_latent_representation(), obs=adata.obs.copy())
    return model, embed


def test_set_latent_dimension_and_cell_stats():
    model, embed = _train()
    # the latent dimension stats are those of scvi-tools
    scvi.external.DRVI.setup_anndata(model.adata, batch_key="batch")
    upstream_model = scvi.external.DRVI(model.adata, n_latent=8, n_hidden=16)
    upstream_model.module.load_state_dict(model.module.state_dict(), strict=False)
    upstream_model.module.eval()
    expected = embed.copy()
    upstream_model.set_latent_dimension_stats(expected)

    # scvi-tools <= 1.5.3 compares to the removed dimension
    compare_to = "zero" if hasattr(upstream_model, "set_latent_dimension_and_cell_stats") else "removed"
    model.set_latent_dimension_and_cell_stats(embed, compare_to=compare_to)
    pd.testing.assert_frame_equal(embed.var, expected.var)
    assert np.isfinite(embed.obs[DECODER_LOG_TOTAL_KEY]).all()


def test_out_of_distribution_pseudo_count_is_per_typical_cell():
    """10 counts per 1e6 of a 10x smaller typical cell are 1 count per 1e6 of the original one."""
    model, embed = _train()
    model.set_latent_dimension_and_cell_stats(embed)
    smaller_cells = embed.copy()
    smaller_cells.obs[DECODER_LOG_TOTAL_KEY] -= np.log(10.0)

    scores = model.get_effect_of_splits_out_of_distribution(embed, n_steps=4, seed=0, add_to_counts=1.0)
    scores_smaller_cells = model.get_effect_of_splits_out_of_distribution(
        smaller_cells, n_steps=4, seed=0, add_to_counts=10.0
    )
    for key in scores:
        np.testing.assert_allclose(scores_smaller_cells[key], scores[key], rtol=1e-4, atol=1e-6)


def test_out_of_distribution_mean_aggregation():
    """With mean aggregation the OOD LFC is the factor's own range, independent of the rest."""
    model, embed = _train(split_aggregation="mean")
    model.set_latent_dimension_and_cell_stats(embed)

    scores, scores_more_counts = (
        model.get_effect_of_splits_out_of_distribution(embed, n_steps=4, seed=0, add_to_counts=add_to_counts)
        for add_to_counts in (1.0, 100.0)
    )
    np.testing.assert_allclose(scores["min_possible"], scores["max_possible"])
    for key in scores:
        np.testing.assert_allclose(scores[key], scores_more_counts[key], rtol=1e-5)


@pytest.mark.parametrize("cont_keys", [None, ["age"]])
def test_within_distribution_mean_aggregation(cont_keys):
    """With mean aggregation the IND effects are signed and add up to `reconstruction_effect`."""
    model, embed = _train(setup_kwargs={"continuous_covariate_keys": cont_keys}, split_aggregation="mean")
    model.set_latent_dimension_and_cell_stats(embed)
    effects = np.concatenate([e.cpu().numpy() for e, _ in model.iterate_on_effect_of_splits_within_distribution()])
    assert (effects < 0).any()
    np.testing.assert_allclose(embed.var["reconstruction_effect"], np.abs(effects).sum(axis=(0, 1, 3)), rtol=1e-3)


@pytest.mark.parametrize("size_factor_key", [None, "size_factor"])
def test_calculate_interpretability_scores(size_factor_key):
    model, embed = _train(setup_kwargs={"size_factor_key": size_factor_key})
    model.set_latent_dimension_and_cell_stats(embed)
    model.calculate_interpretability_scores(embed, methods="ALL", n_steps=4)
    params = embed.uns["drvi"]
    assert params["latent_dimension_stats"]["compare_to"] == "zero"
    assert params["interpretability_scores"].keys() == set(embed.varm.keys())
    expected = {"add_to_counts": 100.0, "n_steps": 4, "n_samples": 100}
    assert params["interpretability_scores"]["OOD_combined_positive"] == expected
    expected = {"add_to_counts": 10.0, "compare_to": "zero", "skip_threshold": 1.0}
    assert params["interpretability_scores"]["IND_max_positive"] == expected
    result = model.calculate_interpretability_scores(embed, methods=["IND_max"], inplace=False)
    assert set(result) == {"IND_max_positive", "IND_max_negative"}
    with pytest.raises(TypeError, match="add_to_count"):
        model.calculate_interpretability_scores(embed, add_to_count=10.0)

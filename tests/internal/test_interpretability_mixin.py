import anndata as ad
import numpy as np
import pandas as pd
import scvi
from scvi.external.drvi._interpretability_mixin import InterpretabilityMixin as UpstreamInterpretabilityMixin

import drvi.internal
from drvi.internal.drvi._constants import DRVI_EMBED_KEYS

DECODER_LOG_TOTAL_KEY = DRVI_EMBED_KEYS.DECODER_LOG_TOTAL_KEY


def _train(**model_kwargs):
    adata = scvi.data.synthetic_iid(n_genes=20)
    drvi.internal.DRVI.setup_anndata(adata, batch_key="batch")
    model = drvi.internal.DRVI(adata, n_latent=8, n_hidden=16, **model_kwargs)
    model.train(max_epochs=2, accelerator="cpu")
    embed = ad.AnnData(model.get_latent_representation(), obs=adata.obs.copy())
    return model, embed


def test_set_latent_dimension_and_cell_stats():
    model, embed = _train()
    # the latent dimension stats are those of the scvi-tools method it replaces
    expected = embed.copy()
    UpstreamInterpretabilityMixin.set_latent_dimension_stats(model, expected)

    model.set_latent_dimension_and_cell_stats(embed)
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

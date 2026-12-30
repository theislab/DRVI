import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from scipy import sparse

import drvi


class TestInterpretabilityMixin:
    """Minimal tests for InterpretabilityMixin public methods."""

    n = 100
    g = 50
    c = 2
    b = 4

    def _make_test_adata(self, is_sparse=True):
        N, G, C, B = self.n, self.g, self.c, self.b
        ct_list = np.random.choice(range(C), N)[:, np.newaxis]
        batch_list = np.random.choice(range(B), N)[:, np.newaxis]
        batch_list_2 = np.random.choice(range(B), N)[:, np.newaxis]
        ct_array = (np.indices((N, C))[1] == ct_list) + 0.0
        g_exp_array = np.random.randint(0, 2, [G, C])
        exp_indicator = ct_array @ g_exp_array.T
        g_mean_list = np.exp(np.random.random(G) * 10 - 5)[:, np.newaxis]
        exp_matrix = np.random.poisson(exp_indicator * g_mean_list.T).astype(np.float32)
        adata = ad.AnnData(
            X=sparse.csr_matrix(exp_matrix),
            obs=pd.DataFrame(
                {
                    "cell_type": [f"ct_{ct}" for ct in ct_list[:, 0]],
                    "batch": [f"batch_{bid}" for bid in batch_list[:, 0]],
                    "batch_2": [f"batch_{bid}" for bid in batch_list_2[:, 0]],
                },
                index=[f"cell_{i}" for i in range(N)],
            ),
            var=pd.DataFrame(
                {
                    "gene_mean": g_mean_list[:, 0],
                    "gene_active_signature": np.apply_along_axis(
                        lambda x: "".join(x), axis=1, arr=g_exp_array.astype(str)
                    ),
                },
                index=[f"gene_{i}" for i in range(G)],
            ),
        )
        adata.obs["total_counts"] = adata.X.sum(axis=1)
        adata.layers["counts"] = adata.X.copy()
        adata.layers["lognorm"] = np.log1p(adata.X)
        if not is_sparse:
            adata.X = adata.X.toarray()
            for l in ["counts", "lognorm"]:
                adata.layers[l] = adata.layers[l].toarray()
        return adata

    def _setup_and_train_model(self, adata, n_latent=8, max_epochs=2, continuous_covariate_keys=None, **kwargs):
        drvi.model.DRVI.setup_anndata(
            adata,
            categorical_covariate_keys=["batch"],
            continuous_covariate_keys=continuous_covariate_keys,
            layer="counts",
            is_count_data=True,
        )
        model_kwargs = dict(  # noqa: C408
            n_latent=n_latent,
            encoder_dims=[64],
            decoder_dims=[64],
            gene_likelihood="pnb",
            decoder_reuse_weights="everywhere",
        )
        model_kwargs.update(kwargs)
        model = drvi.model.DRVI(adata, **model_kwargs)
        model.train(accelerator="cpu", max_epochs=max_epochs)
        return model

    @pytest.fixture(scope="class")
    def trained_model_outputs(self):
        adata = self._make_test_adata()
        model = self._setup_and_train_model(adata)
        latent = model.get_latent_representation(adata)
        embed = ad.AnnData(latent, obs=adata.obs.copy())
        return adata, model, embed

    def test_set_latent_dimension_and_cell_stats(self, trained_model_outputs):
        adata, model, embed = trained_model_outputs
        model.set_latent_dimension_and_cell_stats(embed)
        for col in ["original_dim_id", "reconstruction_effect", "order", "min", "max", "title", "vanished"]:
            assert col in embed.var.columns, f"Missing column: {col}"
        assert embed.var.shape[0] == embed.X.shape[1]
        assert np.issubdtype(embed.var["reconstruction_effect"].dtype, np.floating)
        assert (embed.var["reconstruction_effect"] >= 0).all()
        assert np.isfinite(embed.obs["drvi_decoder_log_total"]).all()
        expected_params = {"add_to_counts": 1.0, "compare_to": "zero", "vanished_threshold": 0.5}
        assert embed.uns["drvi"]["latent_dimension_stats"] == expected_params
        embed_removed = embed.copy()
        model.set_latent_dimension_and_cell_stats(embed_removed, compare_to="removed")
        assert embed_removed.uns["drvi"]["latent_dimension_stats"]["compare_to"] == "removed"
        assert not np.allclose(embed_removed.var["reconstruction_effect"], embed.var["reconstruction_effect"])

    @pytest.fixture(scope="class")
    def trained_model_outputs_with_stats(self, trained_model_outputs):
        adata, model, embed = trained_model_outputs
        model.set_latent_dimension_and_cell_stats(embed)
        return adata, model, embed

    def test_get_effect_of_splits_within_distribution(self, trained_model_outputs_with_stats):
        adata, model, _embed = trained_model_outputs_with_stats
        n_splits = model.module.n_split_latent
        n_genes = adata.n_vars

        result = model.get_effect_of_splits_within_distribution(adata=adata, aggregations="max", directional=True)
        assert "max" in result
        assert result["max"].shape == (2, n_splits, n_genes)

        result_nd = model.get_effect_of_splits_within_distribution(adata=adata, aggregations="max", directional=False)
        assert result_nd["max"].shape == (n_splits, n_genes)

    @pytest.mark.parametrize("skip_threshold", [0.0, 1.0])
    def test_get_effect_of_splits_within_distribution_non_directional_weights(
        self, trained_model_outputs_with_stats, skip_threshold
    ):
        """Non-directional weighted means use non-negative weights, so they do not exceed the max effect."""
        adata, model, _embed = trained_model_outputs_with_stats
        result = model.get_effect_of_splits_within_distribution(
            adata=adata, directional=False, skip_threshold=skip_threshold
        )
        for key in ["linear_weighted_mean", "exp_weighted_mean"]:
            assert (result[key] <= np.maximum(result["max"], 0) + 1e-5).all()

        # the absolute latent value is the sum of the two directional weights
        directional = model.get_effect_of_splits_within_distribution(
            adata=adata, directional=True, aggregations="linear_weighted_mean", skip_threshold=skip_threshold
        )["linear_weighted_mean"]
        latent = model.get_latent_representation(adata)
        sum_weights = np.stack([np.clip(latent - skip_threshold, 0, None), np.clip(-latent - skip_threshold, 0, None)])
        sum_weights = sum_weights.sum(axis=1)[..., None]  # 2 x n_latent x 1
        expected = (directional * np.maximum(sum_weights, 1.0)).sum(axis=0) / np.maximum(sum_weights.sum(axis=0), 1.0)
        np.testing.assert_allclose(result["linear_weighted_mean"], expected, rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize("cont_keys", [None, ["age"]])
    def test_effect_of_splits_within_distribution_sum_aggregation(self, cont_keys):
        """With sum (average) aggregation the IND effects add up to the change of the log mean from z = 0."""
        adata = self._make_test_adata()
        adata.obs["age"] = np.random.normal(size=adata.n_obs)
        model = self._setup_and_train_model(
            adata, max_epochs=1, split_aggregation="sum", continuous_covariate_keys=cont_keys
        )
        cont_values = adata.obs[cont_keys].to_numpy(dtype=np.float32) if cont_keys else None
        effects, effects_removed = (
            np.concatenate(
                [
                    effect.cpu().numpy()
                    for effect, _ in model.iterate_on_effect_of_splits_within_distribution(
                        adata=adata, compare_to=compare_to
                    )
                ]
            )
            for compare_to in ("zero", "removed")
        )
        latent = model.get_latent_representation(adata)
        log_mean, log_mean_null = (
            model.decode_latent_samples(
                z, cat_values=adata.obs["batch"].to_numpy()[:, None], cont_values=cont_values, map_cat_values=True
            )
            for z in (latent, np.zeros_like(latent))
        )
        # the decoder normalizes each cell, so the effects match up to a constant per cell
        for actual, expected in ((effects, log_mean - log_mean_null), (effects_removed, log_mean)):
            actual = actual.sum(axis=(1, 2))
            np.testing.assert_allclose(
                actual - actual.mean(axis=1, keepdims=True), expected - expected.mean(axis=1, keepdims=True), atol=1e-4
            )
        assert (effects < 0).any()
        embed = ad.AnnData(latent)
        model.set_latent_dimension_and_cell_stats(embed)
        np.testing.assert_allclose(embed.var["reconstruction_effect"], np.abs(effects).sum(axis=(0, 1, 3)), rtol=1e-3)

    def test_get_effect_of_splits_out_of_distribution(self, trained_model_outputs_with_stats):
        adata, model, embed = trained_model_outputs_with_stats
        result = model.get_effect_of_splits_out_of_distribution(embed, n_steps=4, n_samples=2, directional=True)
        for key in ["min_possible", "max_possible", "combined"]:
            assert key in result
            assert result[key].shape == (2, embed.n_vars, adata.n_vars)

    def test_get_effect_of_splits_out_of_distribution_requires_decoder_log_total(
        self, trained_model_outputs_with_stats
    ):
        _adata, model, embed = trained_model_outputs_with_stats
        embed_copy = embed.copy()
        del embed_copy.obs["drvi_decoder_log_total"]
        with pytest.raises(ValueError, match="drvi_decoder_log_total"):
            model.get_effect_of_splits_out_of_distribution(embed_copy, n_steps=4, n_samples=2)

    @pytest.mark.parametrize("directional", [True, False])
    def test_get_effect_of_splits_out_of_distribution_sum_aggregation(self, directional):
        """With sum (average) aggregation the OOD LFC is the factor's own range, independent of the rest."""
        adata = self._make_test_adata()
        model = self._setup_and_train_model(adata, max_epochs=1, split_aggregation="sum")
        embed = ad.AnnData(model.get_latent_representation(adata), obs=adata.obs.copy())
        model.set_latent_dimension_and_cell_stats(embed)

        # n_samples covers every batch, so both calls average over the same combinations
        scores, scores_more_counts = (
            model.get_effect_of_splits_out_of_distribution(
                embed, n_steps=4, n_samples=self.b, directional=directional, add_to_counts=add_to_counts
            )
            for add_to_counts in (1.0, 100.0)
        )
        assert (scores["max_possible"] >= 0).all()
        np.testing.assert_allclose(scores["min_possible"], scores["max_possible"])
        for key in scores:
            np.testing.assert_allclose(scores[key], scores_more_counts[key], rtol=1e-5)

    def test_calculate_interpretability_scores_inplace(self, trained_model_outputs_with_stats):
        adata, model, embed = trained_model_outputs_with_stats
        embed_copy = embed.copy()
        out = model.calculate_interpretability_scores(embed_copy, methods="OOD", directional=True, inplace=True)
        assert out is None
        assert "OOD_combined_positive" in embed_copy.varm
        assert "OOD_combined_negative" in embed_copy.varm
        model.calculate_interpretability_scores(embed_copy, methods="IND")
        params = embed_copy.uns["drvi"]["interpretability_scores"]
        assert params.keys() == set(embed_copy.varm.keys())
        assert params["OOD_combined_positive"] == {"add_to_counts": 100.0, "n_steps": 20, "n_samples": 100}
        assert params["IND_max_positive"] == {"add_to_counts": 10.0, "compare_to": "zero", "skip_threshold": 1.0}
        model.calculate_interpretability_scores(embed_copy, methods="ALL", add_to_counts=5.0, compare_to="removed")
        assert params["OOD_combined_positive"]["add_to_counts"] == 5.0
        assert params["IND_max_positive"] == {"add_to_counts": 5.0, "compare_to": "removed", "skip_threshold": 1.0}

    def test_calculate_interpretability_scores_return(self, trained_model_outputs_with_stats):
        adata, model, embed = trained_model_outputs_with_stats
        result = model.calculate_interpretability_scores(embed, methods="IND", directional=False, inplace=False)
        assert isinstance(result, dict)
        assert "IND_max" in result
        assert result["IND_max"].shape[0] == embed.n_vars
        assert result["IND_max"].shape[1] == adata.n_vars
        result = model.calculate_interpretability_scores(embed, methods=["OOD_combined"], inplace=False)
        assert set(result) == {"OOD_combined_positive", "OOD_combined_negative"}
        with pytest.raises(TypeError, match="add_to_count"):  # Misspelling of "add_to_counts"
            model.calculate_interpretability_scores(embed, add_to_count=10.0)

    def test_get_interpretability_scores(self, trained_model_outputs_with_stats):
        adata, model, embed = trained_model_outputs_with_stats
        embed_copy = embed.copy()
        model.calculate_interpretability_scores(embed_copy, methods="OOD", inplace=True)

        df = model.get_interpretability_scores(
            embed_copy, adata, key="OOD_combined", hide_vanished=False, directional=True
        )
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == adata.n_vars
        assert df.shape[1] == 2 * embed_copy.n_vars  # positive + negative per dimension

        model.calculate_interpretability_scores(embed_copy, methods="OOD", directional=False, inplace=True)
        df_nd = model.get_interpretability_scores(
            embed_copy, adata, key="OOD_combined", hide_vanished=False, directional=False
        )
        assert df_nd.shape[0] == adata.n_vars
        assert df_nd.shape[1] == embed_copy.n_vars

    def test_plot_interpretability_scores(self, trained_model_outputs_with_stats):
        adata, model, embed = trained_model_outputs_with_stats
        embed_copy = embed.copy()
        model.calculate_interpretability_scores(embed_copy, methods="OOD", inplace=True)
        # vanished dimensions are kept, as the random model may have only vanished ones
        kwargs = {"show": False, "score_threshold": -1.0, "hide_vanished": False}
        fig = model.plot_interpretability_scores(embed_copy, adata, **kwargs)
        assert fig is not None
        plt.close(fig)

        dim_subset = ["DR 1+", "DR 1-", "DR 2+", "DR 2-"]
        fig_subset = model.plot_interpretability_scores(embed_copy, adata, dim_subset=dim_subset, **kwargs)
        assert fig_subset is not None
        plt.close(fig_subset)

        model.calculate_interpretability_scores(embed_copy, methods="OOD", inplace=True, directional=False)
        fig = model.plot_interpretability_scores(embed_copy, adata, directional=False, **kwargs)
        assert fig is not None
        plt.close(fig)

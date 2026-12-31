from __future__ import annotations

import inspect
import itertools
import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scvi
import torch
from lightning import LightningDataModule
from scipy import sparse
from scvi import REGISTRY_KEYS
from torch.nn import functional as F

from drvi.scvi_tools_based.module._constants import MODULE_KEYS
from drvi.scvi_tools_based.util._sparse_arrays import _flatten_to_1d, _sparse_std

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any, Literal

    from anndata import AnnData

logger = logging.getLogger(__name__)


class InterpretabilityMixin:
    """Mixin class for interpretability in DRVI model."""

    def _get_norm_of_splits(self, latent: torch.Tensor) -> torch.Tensor:
        """Reduce latent ``(..., n_latent)`` to L2 norms ``(..., n_split)``."""
        n_split = self.module.n_split_latent
        n_latent = latent.shape[-1]
        return latent.reshape(*latent.shape[:-1], n_split, n_latent // n_split).norm(dim=-1)

    def _get_decoder_log_total(self, unaggregated_params: torch.Tensor) -> torch.Tensor:
        """Each cell's total decoder output before the softmax, in log space, ``(n_cells,)``."""
        if self.module.split_aggregation == "logsumexp":
            return torch.logsumexp(unaggregated_params, dim=[-2, -1])
        elif self.module.split_aggregation == "sum":
            # "sum" aggregation averages the splits
            return torch.logsumexp(unaggregated_params.mean(dim=-2), dim=-1)
        else:
            raise NotImplementedError("Only logsumexp and sum aggregations are supported for now.")

    @torch.inference_mode()
    def _get_null_params_cache(self) -> torch.Tensor | None:
        """Cache of the decoder params at z = 0, ``(n_batch, *n_cats_per_cov, n_splits, n_genes)``.

        None if the model has continuous covariates. Use :meth:`_get_cell_null_params` to get the values of cells.
        """
        if self.summary_stats.get("n_extra_continuous_covs", 0) > 0:
            return None
        n_cat_total = [self.summary_stats.n_batch, *self._get_n_cats_per_cov()]
        all_cat_combinations = np.asarray(list(itertools.product(*[range(n) for n in n_cat_total])))
        null_params = torch.cat(
            [
                gen_output[MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]["mean"]
                for gen_output in self.iterate_on_decoded_latent_samples(
                    z=np.zeros((len(all_cat_combinations), self.module.n_latent), dtype=np.float32),
                    batch_values=all_cat_combinations[:, 0],
                    cat_values=all_cat_combinations[:, 1:],
                )
            ]
        )
        return null_params.reshape(*n_cat_total, *null_params.shape[1:])

    def _get_cell_null_params(self, tensors: dict, cached_null_params: torch.Tensor | None) -> torch.Tensor:
        """Decoder params at z = 0 with the covariates of each cell, ``(n_cells, n_splits, n_genes)``."""
        if self.summary_stats.get("n_extra_continuous_covs", 0) > 0:
            n_cells = tensors[REGISTRY_KEYS.X_KEY].shape[0]
            generative_input = self.module._get_generative_input(
                tensors=tensors,
                inference_outputs={MODULE_KEYS.Z_KEY: torch.zeros(n_cells, self.module.n_latent)},
                library_to_inject=torch.ones(n_cells),
            )
            return self.module.generative(**generative_input)[MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]["mean"]
        cat_covs = [tensors[key] for key in (REGISTRY_KEYS.BATCH_KEY, REGISTRY_KEYS.CAT_COVS_KEY) if key in tensors]
        return cached_null_params[torch.cat(cat_covs, dim=1).long().unbind(dim=1)]

    def _get_direct_effect_of_latent_splits(
        self,
        unaggregated_params: torch.Tensor,
        log_add_to_counts: torch.Tensor,
        cell_null_params: torch.Tensor,
        compare_to: Literal["zero", "removed"],
    ) -> torch.Tensor:
        """Per-split, per-gene effect ``(n_cells, n_splits, n_genes)`` compared to the split at z = 0 or removed."""
        if compare_to not in ("zero", "removed"):
            raise ValueError(f"compare_to must be 'zero' or 'removed', got {compare_to!r}.")
        if self.module.split_aggregation == "logsumexp":
            # The formula for the effect in this case uses softmax. Note: softmax(x) == softmax(x + c) for any constant c
            # So we can ignore library size normalization and -log(K) stabilization in logsumexp aggregation.
            log_mean_params = torch.cat(
                [unaggregated_params, log_add_to_counts[:, None, None].expand_as(unaggregated_params[:, :1])],
                dim=-2,
            )  # n_samples x (n_splits + 1) x n_genes
            remaining_share = 1 - F.softmax(log_mean_params, dim=-2)[:, :-1, :]
            if compare_to == "zero":
                remaining_share += torch.exp(cell_null_params - torch.logsumexp(log_mean_params, dim=-2, keepdim=True))
            return -torch.log(remaining_share)
        elif self.module.split_aggregation == "sum":
            # "sum" aggregation averages the splits
            effect = unaggregated_params - cell_null_params if compare_to == "zero" else unaggregated_params
            return effect / self.module.n_split_latent
        else:
            raise NotImplementedError("Only logsumexp and sum aggregations are supported for now.")

    @torch.inference_mode()
    def _iterate_on_direct_effect_of_latent_splits(
        self, add_to_counts: float, compare_to: Literal["zero", "removed"], **kwargs: Any
    ):
        """Yield ``(inference_outputs, decoder_log_total, effect_tensor)`` per minibatch of `iterate_on_ae_output`."""
        cached_null_params = self._get_null_params_cache()
        for tensors, inference_outputs, generative_outputs, _losses in self.iterate_on_ae_output(**kwargs):
            unaggregated_params = generative_outputs[MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]["mean"]
            cell_null_params = self._get_cell_null_params(tensors, cached_null_params)
            decoder_log_total = self._get_decoder_log_total(unaggregated_params)
            # We assume add_to_counts is added to each gene of a cell with total counts of 1e6.
            log_add_to_counts = decoder_log_total + np.log(add_to_counts / 1e6)
            effect_tensor = self._get_direct_effect_of_latent_splits(
                unaggregated_params, log_add_to_counts, cell_null_params, compare_to
            )
            yield inference_outputs, decoder_log_total, effect_tensor

    @torch.inference_mode()
    def iterate_on_effect_of_splits_within_distribution(
        self,
        adata: AnnData | None = None,
        datamodule: LightningDataModule | None = None,
        add_to_counts: float = 10.0,
        deterministic: bool = True,
        directional: bool = True,
        compare_to: Literal["zero", "removed"] = "zero",
        **kwargs: Any,
    ):
        """Iterate over the maximum effect of each split on the reconstructed expression params for all genes.

        This method computes the maximum contribution of each split across all
        samples in the dataset, providing a global view of split importance.
        For each latent dimension, effects are calculated independently for positive
        and negative values of that dimension.

        Parameters
        ----------
        adata
            AnnData object with equivalent structure to initial AnnData.
            If None, defaults to the AnnData object used to initialize the model.
        datamodule
            LightningDataModule object with equivalent structure to initial AnnData. adata will be ignored if datamodule is provided.
        add_to_counts
            Value to add to the counts before computing the logarithm.
            Used for numerical stability in log-space calculations.
        deterministic
            Makes model fully deterministic (e.g., no sampling in the bottleneck).
        directional
            Whether to consider the directional effect of each split.
        compare_to
            Reference for the effect of a split: "zero" (the split at z = 0) or "removed" (the split is left out).
        **kwargs
            Additional keyword arguments for the `iterate_on_ae_output` method.

        Yields
        ------
        effect_tensor
            Effect of each split on each gene, ``(n_cells, n_splits, n_genes)``
            (or ``(n_cells, 2, n_splits, n_genes)`` if directional).
        latent
            Posterior-mean latent for the minibatch, ``(n_cells, n_latent)``.

        Notes
        -----
        This function is experimental. Please use interpretability pipeline or DE instead.
        """
        # effect_tensor: n_samples x n_splits x n_genes
        for inference_outputs, _decoder_log_total, effect_tensor in self._iterate_on_direct_effect_of_latent_splits(
            adata=adata,
            datamodule=datamodule,
            add_to_counts=add_to_counts,
            deterministic=deterministic,
            compare_to=compare_to,
            **kwargs,
        ):
            latent = inference_outputs[MODULE_KEYS.QZM_KEY]  # n_samples x n_splits (n_splits == n_latent_dims)

            if directional:
                pos_mask = (latent > 0).float().unsqueeze(-1)
                neg_mask = (latent < 0).float().unsqueeze(-1)
                effect_tensor = torch.stack(
                    [
                        effect_tensor * pos_mask,
                        effect_tensor * neg_mask,
                    ],
                    dim=1,
                )  # n_samples x 2 x n_splits x n_genes

            yield effect_tensor, latent

    @torch.inference_mode()
    def set_latent_dimension_and_cell_stats(
        self,
        embed: AnnData,
        adata: AnnData | None = None,
        datamodule: LightningDataModule | None = None,
        vanished_threshold: float = 0.5,
        compare_to: Literal["zero", "removed"] = "zero",
    ) -> None:
        """Set the latent dimension and cell statistics of a DRVI embedding into an AnnData.

        Passes the data through the model once and stores statistics for each latent
        dimension in `embed.var` (reconstruction effects, ordering, and mean, std, min, max)
        and for each cell in `embed.obs` (the size of the decoder output).

        Parameters
        ----------
        embed
            AnnData object containing the latent representation (embedding) of the model.
            The latent dimensions should be in the `.X` attribute.
        adata
            AnnData object with equivalent structure to initial AnnData, with the same cells as `embed`.
            If None, defaults to the AnnData object used to initialize the model.
        datamodule
            LightningDataModule object with equivalent structure to initial AnnData, with the same cells as `embed`.
            adata will be ignored if datamodule is provided.
        vanished_threshold
            Threshold for determining if a latent dimension has "vanished" (become inactive).
            Dimensions with max absolute values below this threshold are marked as vanished.
        compare_to
            Reference for the effect of a dimension: "zero" (the dimension at z = 0) or "removed" (it is left out).

        Returns
        -------
        None

        Notes
        -----
        The following columns are added to `embed.var`:

        - `original_dim_id`: Original dimension indices
        - `reconstruction_effect`: Total absolute effect on all genes in all cells
        - `order`: Ranking of dimensions by reconstruction effect (descending)
        - `max_value`: Maximum absolute value across all cells for each dimension
        - `mean`: Mean value across all cells for each dimension
        - `min`: Minimum value across all cells for each dimension
        - `max`: Maximum value across all cells for each dimension
        - `std`: Standard deviation; `std_abs`: std of absolute values
        - `title`: Dimension titles in format "DR {order+1}"
        - `vanished`: Boolean indicating if dimension is "vanished" (max_value < threshold)
        - `vanished_positive_direction`: Dimension is "vanished" in the + direction if max < threshold.
        - `vanished_negative_direction`: Dimension is "vanished" in the - direction if min > -threshold.

        The following column is added to `embed.obs`:

        - `drvi_decoder_log_total`: Each cell's total decoder output before the softmax, in log space.
          Used by :meth:`get_effect_of_splits_out_of_distribution` as the reference cell size.

        The used parameters are stored in `embed.uns["drvi"]["latent_dimension_stats"]`.

        Examples
        --------
        >>> latent_adata = ad.AnnData(model.get_latent_representation(adata), obs=adata.obs.copy())
        >>> model.set_latent_dimension_and_cell_stats(latent_adata)
        >>> print(latent_adata.var[["order", "reconstruction_effect", "vanished"]].head())
        """
        if "original_dim_id" not in embed.var:
            embed.var["original_dim_id"] = np.arange(embed.var.shape[0])

        effect_params = {"add_to_counts": 1.0, "compare_to": compare_to}
        reconstruction_effect = 0.0
        decoder_log_totals = []
        # effect_tensor: n_samples x n_splits x n_genes
        for _inference_outputs, decoder_log_total, effect_tensor in self._iterate_on_direct_effect_of_latent_splits(
            adata=adata, datamodule=datamodule, deterministic=True, **effect_params
        ):
            reconstruction_effect = reconstruction_effect + effect_tensor.abs_().sum(dim=-1).sum(dim=0).cpu()
            decoder_log_totals.append(decoder_log_total.cpu())

        embed.obs["drvi_decoder_log_total"] = torch.cat(decoder_log_totals).numpy(force=True)
        embed.var["reconstruction_effect"] = 0.0
        embed.var.loc[embed.var.sort_values("original_dim_id").index, "reconstruction_effect"] = (
            reconstruction_effect.numpy(force=True)
        )
        embed.var["order"] = (-embed.var["reconstruction_effect"]).argsort().argsort()

        embed.var["max_value"] = _flatten_to_1d(np.abs(embed.X).max(axis=0))
        embed.var["mean"] = _flatten_to_1d(embed.X.mean(axis=0))
        embed.var["min"] = _flatten_to_1d(embed.X.min(axis=0))
        embed.var["max"] = _flatten_to_1d(embed.X.max(axis=0))
        if sparse.issparse(embed.X):
            embed.var["std"] = _sparse_std(embed.X, axis=0)
            embed.var["std_abs"] = _sparse_std(np.abs(embed.X), axis=0)
        else:
            embed.var["std"] = embed.X.std(axis=0)
            embed.var["std_abs"] = np.abs(embed.X).std(axis=0)

        embed.var["title"] = "DR " + (1 + embed.var["order"]).astype(str)
        embed.var["vanished"] = embed.var["max_value"] < vanished_threshold
        embed.var["vanished_positive_direction"] = embed.var["max"] < vanished_threshold
        embed.var["vanished_negative_direction"] = embed.var["min"] > -vanished_threshold
        embed.uns.setdefault("drvi", {})["latent_dimension_stats"] = {
            **effect_params,
            "vanished_threshold": vanished_threshold,
        }

    def set_latent_dimension_stats(
        self,
        embed: AnnData,
        adata: AnnData | None = None,
        datamodule: LightningDataModule | None = None,
        vanished_threshold: float = 0.5,
    ) -> None:
        """Set the latent dimension statistics of a DRVI embedding into var of an AnnData.

        Deprecated: use :meth:`set_latent_dimension_and_cell_stats` instead.

        Delegates to :meth:`set_latent_dimension_and_cell_stats`, which computes the latent dimension
        statistics (`embed.var`) together with the per-cell statistics (`embed.obs`) in one
        pass over the data. See there for the parameters and the columns that are set.
        """
        warnings.warn(
            "model.set_latent_dimension_stats is deprecated; "
            "use model.set_latent_dimension_and_cell_stats(embed, ...) instead.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        self.set_latent_dimension_and_cell_stats(
            embed, adata=adata, datamodule=datamodule, vanished_threshold=vanished_threshold
        )

    @torch.inference_mode()
    def get_effect_of_splits_within_distribution(
        self,
        adata: AnnData | None = None,
        datamodule: LightningDataModule | None = None,
        add_to_counts: float = 10.0,
        deterministic: bool = True,
        directional: bool = True,
        compare_to: Literal["zero", "removed"] = "zero",
        aggregations: Sequence[Literal["max", "linear_weighted_mean", "exp_weighted_mean"]] | str = "ALL",
        skip_threshold: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Return the maximum effect of each split on the reconstructed expression params for all genes.

        This method computes the maximum contribution of each split across all
        samples in the dataset, providing a global view of split importance.
        When directional=True, for each latent dimension, effects are calculated
        independently for positive and negative values of that dimension.

        Parameters
        ----------
        adata
            AnnData object with equivalent structure to initial AnnData.
            If None, defaults to the AnnData object used to initialize the model.
        datamodule
            LightningDataModule object with equivalent structure to initial AnnData.
            adata will be ignored if datamodule is provided.
        add_to_counts
            Value to add to the counts before computing the logarithm.
            Used for numerical stability in log-space calculations.
        deterministic
            Makes model fully deterministic (e.g., no sampling in the bottleneck).
        directional
            Whether to consider the directional effect of each split.
            If True, effects are computed separately for positive and negative
            latent values. If False, effects are computed over all samples.
        compare_to
            Reference for the effect of a split: "zero" (the split at z = 0) or "removed" (the split is left out).
        aggregations
            Aggregation methods to use across batches.
            If "ALL", all methods are used.
            If a string, only the method is used.
            If a sequence, only the methods in the sequence are used.
        skip_threshold
            Minimum threshold for latent values when computing weighted means.
            Values below this threshold are clipped before computing weights.
        **kwargs
            Additional keyword arguments for the `iterate_on_ae_output` method.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing:
            - "{aggregation_key}": (n_splits, n_genes) or (2, n_splits, n_genes) score for each split for each gene

        Notes
        -----
        When `directional=True`, the score is computed separately:
        - Over samples where each dimension is positive (index 0 in first dimension)
        - Over samples where each dimension is negative (index 1 in first dimension)

        Examples
        --------
        >>> # Get empirical scores (2, n_split, n_genes)
        >>> scores = model.get_effect_of_splits_within_distribution()
        >>>
        >>> var_info = (
        ...     pd.concat([embed.var.assign(direction="+"), embed.var.assign(direction="-")])
        ...     .reset_index(drop=True)
        ...     .assign(title=lambda df: df["title"] + df["direction"])
        ... )
        >>>
        >>> effect_data = (
        ...     pd.DataFrame(
        ...         np.concatenate([scores["max"][0], scores["max"][1]]),
        ...         columns=model.adata.var_names,
        ...         index=var_info["title"],
        ...     )
        ...     .loc[var_info.sort_values(["order", "direction"])["title"]]
        ...     .T
        ... )
        >>> plot_info = list(effect_data.to_dict(orient="series").items())
        >>> drvi.utils.plotting._interpretability._bar_plot_top_differential_vars(plot_info)
        """
        if aggregations == "ALL":
            aggregations = ["max", "linear_weighted_mean", "exp_weighted_mean"]
        elif isinstance(aggregations, str):
            aggregations = [aggregations]
        store = {}
        for i, (effect_tensor, latent) in enumerate(
            self.iterate_on_effect_of_splits_within_distribution(
                adata=adata,
                datamodule=datamodule,
                add_to_counts=add_to_counts,
                deterministic=deterministic,
                directional=directional,
                compare_to=compare_to,
                **kwargs,
            )
        ):
            for aggregation in aggregations:
                if aggregation == "max":
                    # We use to_dense() for now as sparse tensors do not support amax()
                    effect_tensor_agg = effect_tensor.to_dense().amax(dim=0).detach().cpu().numpy(force=True)
                    if i == 0:
                        store[aggregation] = {"result": effect_tensor_agg}
                    else:
                        store[aggregation]["result"] = np.maximum(store[aggregation]["result"], effect_tensor_agg)
                elif aggregation in ["linear_weighted_mean", "exp_weighted_mean"]:
                    # Calculate weights
                    if directional:
                        weights = torch.stack(
                            [
                                latent.clamp(min=skip_threshold) - skip_threshold,
                                (-latent).clamp(min=skip_threshold) - skip_threshold,
                            ],
                            dim=1,
                        ).unsqueeze(-1)  # n_samples x 2 x n_latent_dims x 1
                    else:
                        # weighting based on norm of each split (abs when n_split == n_latent)
                        weights = self._get_norm_of_splits(latent).unsqueeze(-1)  # n_samples x n_splits x 1
                        weights = weights.clamp(min=skip_threshold) - skip_threshold
                    if aggregation == "exp_weighted_mean":
                        weights = torch.exp(weights) - 1.0
                    # Calculate weighted mean
                    effect_tensor_agg = (effect_tensor * weights).sum(dim=0).to_dense().detach().cpu().numpy(force=True)
                    sum_weights = weights.sum(dim=0).detach().cpu().numpy(force=True)
                    # Store results
                    if i == 0:
                        store[aggregation] = {"result": effect_tensor_agg, "sum_weights": sum_weights}
                    else:
                        store[aggregation]["result"] = store[aggregation]["result"] + effect_tensor_agg
                        store[aggregation]["sum_weights"] = store[aggregation]["sum_weights"] + sum_weights
                else:
                    raise NotImplementedError()

        results = {}
        for aggregation in aggregations:
            if aggregation == "max":
                results[aggregation] = store[aggregation]["result"]
            elif aggregation in ["linear_weighted_mean", "exp_weighted_mean"]:
                results[aggregation] = store[aggregation]["result"] / np.maximum(store[aggregation]["sum_weights"], 1.0)
            else:
                raise NotImplementedError()
        return results

    @torch.inference_mode()
    def get_effect_of_splits_out_of_distribution(
        self,
        embed: AnnData,
        n_steps: int = 20,
        n_samples: int = 100,
        add_to_counts: float = 100.0,
        directional: bool = True,
        batch_size: int = scvi.settings.batch_size,
    ) -> dict[str, np.ndarray]:
        """Return the effect of each split on reconstructed expression by traversing out of distribution.

        This method efficiently computes differential effects by iterating over batch/categorical
        covariate combinations and processing each dimension separately, avoiding large sparse matrices.

        Parameters
        ----------
        embed
            AnnData object containing latent dimension and cell statistics in `.var` and `.obs`.
            Must have columns `original_dim_id`, `min`, `max` in `.var` and `drvi_decoder_log_total` in `.obs`,
            as set by :meth:`set_latent_dimension_and_cell_stats`.
        n_steps
            Number of steps in the traversal. Must be even (half negative, half positive).
        n_samples
            Number of samples to generate for each step.
        add_to_counts
            Pseudo-count, per 1e6 counts of a typical cell (the median of `embed.obs["drvi_decoder_log_total"]`),
            folded into LFC calculations to avoid log(0) issues in log-space calculations.
        directional
            Whether to consider the directional effect of each split.
        batch_size
            Minibatch size for data loading into model.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing:
            - "min_possible": (n_splits, n_genes) or (2, n_splits, n_genes) min possible LFC effects
            - "max_possible": (n_splits, n_genes) or (2, n_splits, n_genes) max possible LFC effects
            - "combined": (n_splits, n_genes) or (2, n_splits, n_genes) combined multiplicative effects

        Notes
        -----
        With `split_aggregation="sum"`, log(mu) is the average of the splits, so the LFC is
        `(max f_i - min f_i) / n_splits` regardless of the other factors and `add_to_counts`:
        `max_possible` and `min_possible` coincide and `combined` is the squared LFC.
        """
        assert n_steps % 2 == 0, "n_steps must be even"
        dim_mins = np.minimum(embed.var["min"].values, 0.0)
        dim_maxs = np.maximum(embed.var["max"].values, 0.0)
        if "drvi_decoder_log_total" not in embed.obs:
            raise ValueError(
                "`embed.obs` has no `drvi_decoder_log_total`; run `set_latent_dimension_and_cell_stats` first."
            )
        # We assume to add add_to_counts counts out of 1e6 counts of a typical cell to each gene
        log_add_to_counts = np.median(embed.obs["drvi_decoder_log_total"]) + np.log(add_to_counts / 1e6)

        n_batch = self.summary_stats.n_batch
        n_cat_total = [n_batch] + self._get_n_cats_per_cov()

        all_cat_combinations = np.asarray(list(itertools.product(*[range(n) for n in n_cat_total])))

        if n_samples >= len(all_cat_combinations):
            logger.info(f"Using all {len(all_cat_combinations)} combinations of batch and categorical covariates.")
        all_cat_combinations = np.random.permutation(all_cat_combinations)[:n_samples]

        n_combined = 0
        store = {"min_possible": None, "max_possible": None, "combined": None}
        for all_cats in all_cat_combinations:
            batch_val = all_cats[0].tolist()
            cat_vals = all_cats[1:].tolist()

            steps = np.linspace(1, 0, num=int(n_steps / 2), endpoint=False)
            span_values = np.concatenate(
                [
                    steps[:, None] * dim_maxs[None, :],  # 0 to max (increasing)
                    steps[:, None] * dim_mins[None, :],  # 0 to min (decreasing)
                ],
                axis=0,
            ).astype(np.float32)  # n_steps x n_latent

            effect_tensors = []
            for gen_output in self.iterate_on_decoded_latent_samples(
                z=span_values,
                lib=np.ones(n_steps) * 1e4,
                batch_values=np.full(n_steps, batch_val),
                cat_values=np.array([cat_vals] * n_steps) if cat_vals else None,
                cont_values=None,
                batch_size=batch_size,
                map_cat_values=False,
            ):
                effect_tensors.append(
                    gen_output[MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]["mean"]
                )  # n_batch_size x n_splits x n_genes
            effect_tensors = torch.cat(effect_tensors, dim=0)  # n_steps x n_splits x n_genes
            # distinguish positive and negative directions -> 2 x (n_steps/2) x n_splits x n_genes
            effect_tensors = effect_tensors.reshape(
                2, int(n_steps / 2), effect_tensors.shape[1], effect_tensors.shape[2]
            )

            min_per_split = effect_tensors.amin(dim=[0, 1])  # n_splits x n_genes
            max_per_split = effect_tensors.amax(dim=[0, 1])  # n_splits x n_genes
            if directional:
                directional_max_per_split = effect_tensors.amax(dim=1)  # 2 x n_splits x n_genes
            else:
                directional_max_per_split = max_per_split  # n_splits x n_genes
            if self.module.split_aggregation == "sum":
                # log(mu) is the average of the splits: the LFC does not depend on other factors
                max_possible = min_possible = (directional_max_per_split - min_per_split) / self.module.n_split_latent
            else:
                background = min_per_split.new_tensor(log_add_to_counts)
                # Next two vars are log(sum_j(exp(z_j_min))) and log(sum_j(exp(z_j_max)))
                lse_min = torch.logaddexp(min_per_split.logsumexp(dim=0, keepdim=True), background)  # 1 x n_genes
                lse_max = torch.logaddexp(max_per_split.logsumexp(dim=0, keepdim=True), background)  # 1 x n_genes
                # Now we calculate effects
                # max_possible LFC = log(sum_j(exp(z_j_min)) - exp(z_i_min) + exp(z_i_max)) - log(sum_j(exp(z_j_min)))
                max_possible = (
                    torch.log(torch.exp(lse_min) - torch.exp(min_per_split) + torch.exp(directional_max_per_split))
                    - lse_min  # == torch.log(torch.exp(lse_min) - torch.exp(min_per_split) + torch.exp(min_per_split))
                )
                # min_possible LFC = log(sum_j(exp(z_j_max))) - log(sum_j(exp(z_j_max)) - exp(z_i_max) + exp(z_i_min))
                min_possible = torch.log(
                    torch.exp(lse_max) - torch.exp(max_per_split) + torch.exp(directional_max_per_split)
                ) - torch.log(torch.exp(lse_max) - torch.exp(max_per_split) + torch.exp(min_per_split))
            # Add multiplicative combined effect
            combined = max_possible * min_possible

            # Aggregation: accumulate across batch/cat combinations
            if n_combined == 0:
                store["min_possible"] = min_possible
                store["max_possible"] = max_possible
                store["combined"] = combined
            else:
                store["min_possible"] = store["min_possible"] + min_possible
                store["max_possible"] = store["max_possible"] + max_possible
                store["combined"] = store["combined"] + combined
            n_combined += 1

        # Average across combinations

        store["min_possible"] = store["min_possible"] / n_combined
        store["max_possible"] = store["max_possible"] / n_combined
        store["combined"] = store["combined"] / n_combined
        # Convert to numpy
        store = {k: v.detach().cpu().numpy() for k, v in store.items()}

        return store

    def calculate_interpretability_scores(
        self,
        embed: AnnData,
        methods: Sequence[str] | str = "OOD",
        directional: bool = True,
        add_to_counts: float | None = None,
        inplace: bool = True,
        **kwargs: Any,
    ) -> dict[str, np.ndarray] | None:
        """Calculate interpretability scores for each split.

        Parameters
        ----------
        embed : AnnData
            AnnData object containing latent dimension and cell statistics.
            Must have columns `original_dim_id`, `min`, `max` in `.var` and, for OOD methods,
            `drvi_decoder_log_total` in `.obs` (see `set_latent_dimension_and_cell_stats`).
        methods : str or Sequence[str], optional
            Options are:
            - "ALL": all methods are used
            - "IND": in-distribution interpretability methods are used
            - "OOD": out-of-distribution interpretability methods are used
            - A sequence of these or of specific method names (e.g. "OOD_combined")
        directional : bool, optional
            Whether to consider the directional effect of each split.
        add_to_counts : float, optional
            Value to add to the counts (per 1e6 counts of a cell) before computing the logarithm.
            Used for numerical stability in log-space calculations.
            If None, 10 is used for the IND methods and 100 for the OOD methods.
        inplace : bool, optional
            Whether to add the results to the embed.varm in place.
            If False, returns a dictionary instead.
        **kwargs: Any
            Additional keyword arguments for the `get_effect_of_splits_within_distribution` or `get_effect_of_splits_out_of_distribution` methods.

        Returns
        -------
        dict[str, np.ndarray] | None
            If `inplace=False`, returns a dictionary containing interpretability scores for each method.
            Keys are formatted as "{method}_{aggregation}_{direction}" where direction
            is "positive" or "negative" if directional=True, otherwise omitted.
            If `inplace=True`, returns None and stores results in `embed.varm`,
            and the parameters used for each key in `embed.uns["drvi"]["interpretability_scores"][key]`.
        """
        ind_params = inspect.signature(self.get_effect_of_splits_within_distribution).parameters
        ood_params = inspect.signature(self.get_effect_of_splits_out_of_distribution).parameters
        unknown_kwargs = kwargs.keys() - ind_params.keys() - ood_params.keys()
        if unknown_kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(unknown_kwargs)}.")
        if add_to_counts is not None:
            kwargs["add_to_counts"] = add_to_counts

        if methods == "ALL":
            methods = ["IND", "OOD"]
        elif isinstance(methods, str):
            methods = [methods]
        calculate_ind = any(method.startswith("IND") for method in methods)
        calculate_ood = any(method.startswith("OOD") for method in methods)

        all_results, used_params = {}, {}
        if calculate_ind:
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ind_params}
            result_dict = self.get_effect_of_splits_within_distribution(
                directional=directional, aggregations="ALL", **valid_kwargs
            )
            used_params["IND"] = {
                k: kwargs.get(k, ind_params[k].default) for k in ("add_to_counts", "compare_to", "skip_threshold")
            }
            for key, value in result_dict.items():
                if f"IND_{key}" not in methods and "IND" not in methods:
                    continue
                if directional:
                    all_results[f"IND_{key}_positive"] = value[0]
                    all_results[f"IND_{key}_negative"] = value[1]
                else:
                    all_results[f"IND_{key}"] = value
        if calculate_ood:
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ood_params}
            result_dict = self.get_effect_of_splits_out_of_distribution(
                embed=embed, directional=directional, **valid_kwargs
            )
            used_params["OOD"] = {
                k: kwargs.get(k, ood_params[k].default) for k in ("add_to_counts", "n_steps", "n_samples")
            }
            for key, value in result_dict.items():
                if f"OOD_{key}" not in methods and "OOD" not in methods:
                    continue
                if directional:
                    all_results[f"OOD_{key}_positive"] = value[0]
                    all_results[f"OOD_{key}_negative"] = value[1]
                else:
                    all_results[f"OOD_{key}"] = value

        if inplace:
            for key, value in all_results.items():
                if key in embed.varm:
                    logger.warning(f"Key {key} already exists in embed.varm, overwriting.")
                embed.varm[key] = value
                method = key.split("_")[0]  # IND or OOD
                embed.uns.setdefault("drvi", {}).setdefault("interpretability_scores", {})[key] = {
                    **used_params[method]
                }
        else:
            return all_results

    def get_interpretability_scores(
        self,
        embed: AnnData,
        adata: AnnData,
        key: str = "OOD_combined",
        directional: bool = True,
        gene_symbols: str | None = None,
        order_col: str = "order",
        title_col: str = "title",
        hide_vanished: bool = True,
    ) -> pd.DataFrame:
        """Extract interpretability scores as a DataFrame.

        Parameters
        ----------
        embed
            AnnData object containing interpretability scores in `.varm`.
            For directional=True, expects `{key}_positive` and `{key}_negative` keys.
        adata
            AnnData object for gene information.
        key
            Base key name for scores in `embed.varm`. Default: "OOD_combined".
        directional
            Whether to include directional effects. If True, creates columns like
            "DR 1+", "DR 1-". If False, creates columns like "DR 1".
        gene_symbols
            Column name in `adata.var` for gene symbols. If None, uses `adata.var_names`.
        order_col
            Column name in `embed.var` for dimension ordering.
        title_col
            Column name in `embed.var` for dimension titles.
        hide_vanished: bool, optional
            Whether to hide vanished dimensions from the plot.

        Returns
        -------
        pd.DataFrame
            DataFrame with genes as rows and dimensions as columns.
        """
        if directional:
            effect_data = np.concatenate([embed.varm[key + "_positive"], embed.varm[key + "_negative"]])
            var_info = (
                pd.concat([embed.var.assign(direction="+"), embed.var.assign(direction="-")])
                .assign(title=lambda df: df[title_col] + df["direction"])
                .assign(keep=True)
                .reset_index(drop=True)
            )
            var_info["keep"] = (
                ~np.where(
                    var_info["direction"] == "+",
                    var_info["vanished_positive_direction"],
                    var_info["vanished_negative_direction"],
                )
                if hide_vanished
                else True
            )
        else:
            effect_data = embed.varm[key]
            var_info = embed.var.assign(title=lambda df: df[title_col]).assign(direction="")
            var_info["keep"] = ~var_info["vanished"] if hide_vanished else True

        gene_names = adata.var_names if gene_symbols is None else adata.var[gene_symbols]

        return (
            pd.DataFrame(
                effect_data,
                columns=gene_names,
                index=var_info["title"],
            )
            .loc[var_info.query("keep == True").sort_values([order_col, "direction"])["title"]]
            .T
        )

    def plot_interpretability_scores(
        self,
        embed: AnnData,
        adata: AnnData,
        ncols: int = 5,
        n_top_genes: int = 10,
        score_threshold: float = 0.1,
        dim_subset: Sequence[str] | None = None,
        show: bool = True,
        **kwargs,
    ):
        """Plot interpretability scores as horizontal bar plots.

        Parameters
        ----------
        embed
            AnnData object containing interpretability scores.
        adata
            AnnData object for gene information.
        ncols
            Number of columns in the subplot grid.
        n_top_genes
            Number of top genes to display per dimension.
        score_threshold
            Minimum score threshold for dimensions to be plotted.
        dim_subset
            Optional list of dimension titles to plot. If None, all dimensions
            meeting the threshold are plotted.
        show
            Whether to display the plot. If False, returns the figure.
        **kwargs
            Additional arguments passed to `get_interpretability_scores`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure object if `show=False`, otherwise None.
        """
        # Imported lazily to avoid a circular import (drvi.utils.plotting -> drvi.model -> this mixin).
        from drvi.utils.plotting import plot_interpretability_scores

        gene_scores_df = self.get_interpretability_scores(embed=embed, adata=adata, **kwargs)
        return plot_interpretability_scores(
            gene_scores_df,
            n_top_genes=n_top_genes,
            ncols=ncols,
            score_threshold=score_threshold,
            dim_subset=dim_subset,
            show=show,
        )

"""Interpretability fixes for the internal DRVI. Developmental internal use only.

Contains only the functions of ``scvi.external.drvi._interpretability_mixin`` (scvi-tools 1.5.3) that
change, exactly as they are to be merged into scvi-tools.

Once that is merged, remove ``GenerativeMixinPatch`` and this file, together with its ruff and mypy
entries in ``pyproject.toml`` (``format.exclude``, the ``lint.per-file-ignores`` line and the mypy
override).
"""

from __future__ import annotations

import inspect
import itertools
import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

import scvi
from scvi import REGISTRY_KEYS
from scvi.external.drvi._constants import DRVI_MODULE_KEYS
from scvi.external.drvi._interpretability_mixin import _flatten_to_1d, _sparse_std
from scvi.module._constants import MODULE_KEYS

from drvi.internal.drvi._constants import DRVI_EMBED_KEYS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from typing import Any, Literal

    from anndata import AnnData
    from torch import Tensor

logger = logging.getLogger(__name__)


def get_decoder_log_total(unaggregated_params: Tensor, split_aggregation: str) -> Tensor:
    """Each cell's total decoder output before the softmax, in log space, ``(n_cells,)``.

    Parameters
    ----------
    unaggregated_params
        Per-split decoder parameters, shape ``(n_cells, n_splits, n_genes)``, as exposed by
        :class:`~scvi.external.drvi.DecoderDRVI` in ``inspect_mode``.
    split_aggregation
        How the decoder aggregates the splits: ``"logsumexp"`` or ``"mean"``.
    """
    if split_aggregation == "logsumexp":
        return torch.logsumexp(unaggregated_params, dim=[-2, -1])
    elif split_aggregation == "mean":
        return torch.logsumexp(unaggregated_params.mean(dim=-2), dim=-1)
    else:
        raise NotImplementedError(
            "Only 'logsumexp' and 'mean' aggregations are supported for interpretability."
        )


def get_direct_effect_of_latent_splits(
    unaggregated_params: Tensor,
    split_aggregation: str,
    log_add_to_counts: Tensor,
    null_params: Tensor,
    compare_to: Literal["zero", "removed"],
) -> Tensor:
    """Per-split, per-gene effect ``(n_cells, n_splits, n_genes)`` from a decoder's split params.

    Parameters
    ----------
    unaggregated_params
        Per-split decoder parameters, shape ``(n_cells, n_splits, n_genes)``, as exposed by
        :class:`~scvi.external.drvi.DecoderDRVI` in ``inspect_mode``.
    split_aggregation
        How the decoder aggregates the splits: ``"logsumexp"`` or ``"mean"``.
    log_add_to_counts
        Each cell's pseudo-count in the log space of the decoder parameters, shape ``(n_cells,)``
        (``"logsumexp"`` only).
    null_params
        ``unaggregated_params`` at ``z = 0``.
    compare_to
        Reference for the effect of a split: ``"zero"`` (the split at ``z = 0``) or ``"removed"``
        (the split is left out).
    """
    if compare_to not in ("zero", "removed"):
        raise ValueError(f"`compare_to` must be 'zero' or 'removed', got {compare_to!r}.")
    if split_aggregation == "logsumexp":
        # softmax(x) == softmax(x + c): the library / -log(K) constants cancel.
        log_mean_params = torch.cat(
            [
                unaggregated_params,
                log_add_to_counts[:, None, None].expand_as(unaggregated_params[:, :1]),
            ],
            dim=-2,
        )  # n_samples x (n_splits + 1) x n_genes
        remaining_share = 1 - F.softmax(log_mean_params, dim=-2)[:, :-1, :]
        if compare_to == "zero":
            remaining_share += torch.exp(
                null_params - torch.logsumexp(log_mean_params, dim=-2, keepdim=True)
            )
        return -torch.log(remaining_share)
    elif split_aggregation == "mean":
        effect = unaggregated_params - null_params if compare_to == "zero" else unaggregated_params
        return effect / unaggregated_params.shape[-2]
    else:
        raise NotImplementedError(
            "Only 'logsumexp' and 'mean' aggregations are supported for interpretability."
        )


class InterpretabilityMixinPatch:
    """Temporary: changed methods of the scvi-tools ``InterpretabilityMixin``."""

    def _get_n_cats_per_cov(self) -> list[int]:
        """Number of categories for each categorical covariate (empty if none registered)."""
        state = self.get_state_registry(REGISTRY_KEYS.CAT_COVS_KEY)
        return list(state.get("n_cats_per_key", []))

    def _get_decoder_log_total(self, unaggregated_params: Tensor) -> Tensor:
        """Each cell's total decoder output before the softmax, in log space, ``(n_cells,)``."""
        return get_decoder_log_total(unaggregated_params, self.module.split_aggregation)

    @torch.inference_mode()
    def _get_null_params_cache(self) -> Tensor | None:
        """Cache of the decoder parameters at ``z = 0``.

        Shape ``(n_batch, *n_cats_per_cov, n_splits, n_genes)``, or ``None`` if the model has
        continuous covariates. Use :meth:`_get_cell_null_params` to get the values of cells.
        """
        if self.summary_stats.get("n_extra_continuous_covs", 0) > 0:
            return None
        n_cat_total = [self.summary_stats.n_batch, *self._get_n_cats_per_cov()]
        all_cat_combinations = np.asarray(
            list(itertools.product(*[range(n) for n in n_cat_total]))
        )
        null_params = torch.cat(
            [
                gen_output[DRVI_MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]
                for gen_output in self.iterate_on_decoded_latent_samples(
                    z=np.zeros((len(all_cat_combinations), self.module.n_latent)),
                    batch_values=all_cat_combinations[:, 0],
                    cat_values=all_cat_combinations[:, 1:] if len(n_cat_total) > 1 else None,
                )
            ]
        )
        return null_params.reshape(*n_cat_total, *null_params.shape[1:])

    def _get_cell_null_params(self, tensors: dict, cached_null_params: Tensor | None) -> Tensor:
        """Decoder parameters at ``z = 0`` with each cell's covariates.

        Shape ``(n_cells, n_splits, n_genes)``.
        """
        if self.summary_stats.get("n_extra_continuous_covs", 0) > 0:
            n_cells = tensors[REGISTRY_KEYS.BATCH_KEY].shape[0]
            generative_input = self.module._get_generative_input(
                tensors=tensors,
                inference_outputs={
                    MODULE_KEYS.Z_KEY: torch.zeros(n_cells, self.module.n_latent),
                    MODULE_KEYS.LIBRARY_KEY: torch.zeros(n_cells, 1),
                },
            )
            generative_outputs = self.module.generative(**generative_input)
            return generative_outputs[DRVI_MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]
        cat_covs = [tensors[REGISTRY_KEYS.BATCH_KEY]]
        if tensors.get(REGISTRY_KEYS.CAT_COVS_KEY) is not None:
            cat_covs.append(tensors[REGISTRY_KEYS.CAT_COVS_KEY])
        return cached_null_params[torch.cat(cat_covs, dim=1).long().unbind(dim=1)]

    def _get_direct_effect_of_latent_splits(
        self,
        unaggregated_params: Tensor,
        log_add_to_counts: Tensor,
        cell_null_params: Tensor,
        compare_to: Literal["zero", "removed"],
    ) -> Tensor:
        """Per-split, per-gene effect ``(n_cells, n_splits, n_genes)`` from the decoder params."""
        return get_direct_effect_of_latent_splits(
            unaggregated_params,
            self.module.split_aggregation,
            log_add_to_counts,
            cell_null_params,
            compare_to,
        )

    @torch.inference_mode()
    def _iterate_on_direct_effect_of_latent_splits(
        self, add_to_counts: float, compare_to: Literal["zero", "removed"], **kwargs: Any
    ):
        """Yield ``(inference_outputs, decoder_log_total, effect_tensor)`` per minibatch."""
        cached_null_params = self._get_null_params_cache()
        for tensors, inference_outputs, generative_outputs in self.iterate_on_ae_output(**kwargs):
            unaggregated_params = generative_outputs[DRVI_MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY]
            cell_null_params = self._get_cell_null_params(tensors, cached_null_params)
            decoder_log_total = self._get_decoder_log_total(unaggregated_params)
            # add_to_counts is added to each gene of a cell with 1e6 total counts
            log_add_to_counts = decoder_log_total + np.log(add_to_counts / 1e6)
            effect_tensor = self._get_direct_effect_of_latent_splits(
                unaggregated_params, log_add_to_counts, cell_null_params, compare_to
            )
            yield inference_outputs, decoder_log_total, effect_tensor

    @torch.inference_mode()
    def iterate_on_effect_of_splits_within_distribution(
        self,
        adata: AnnData | None = None,
        dataloader: Iterator[dict[str, Tensor | None]] | None = None,
        add_to_counts: float = 10.0,
        deterministic: bool = True,
        directional: bool = True,
        compare_to: Literal["zero", "removed"] = "zero",
        **kwargs: Any,
    ):
        """Yield ``(effect_tensor, latent)`` per minibatch: each split's effect on every gene.

        Low-level building block behind the in-distribution scores: it runs the autoencoder over
        the data and converts the per-split decoder parameters into a per-gene effect. The effect
        formula depends on ``module.split_aggregation`` (``"logsumexp"`` or ``"mean"``).

        Parameters
        ----------
        adata
            AnnData to run on. Defaults to the model's registered AnnData.
        dataloader
            Custom minibatch iterator (e.g. from an out-of-core datamodule) used instead of
            building one from ``adata``. Exactly one of ``adata`` / ``dataloader`` may be given.
        add_to_counts
            Pseudo-count (relative to a ``1e6``-count cell) used by the ``"logsumexp"`` effect for
            numerical stability.
        deterministic
            If ``True`` (default), use the posterior mean for the bottleneck (no sampling).
        directional
            If ``True`` (default), split each effect into the factor's positive and negative
            directions. Requires ``n_split_latent == n_latent``.
        compare_to
            Reference for the effect of a split: ``"zero"`` (default, the split at ``z = 0``) or
            ``"removed"`` (the split is left out).
        kwargs
            Forwarded to :meth:`iterate_on_ae_output` (e.g. ``indices``, ``batch_size``).

        Yields
        ------
        effect_tensor
            Per-split, per-gene effect, ``(n_cells, n_splits, n_genes)`` (or
            ``(n_cells, 2, n_splits, n_genes)`` when ``directional``).
        latent
            Posterior-mean latent for the minibatch, ``(n_cells, n_latent)``.
        """
        if directional and self.module.n_latent != self.module.n_split_latent:
            raise NotImplementedError(
                "Directional in-distribution interpretability requires one split per latent."
            )

        # effect_tensor: n_cells x n_splits x n_genes
        for (
            inference_outputs,
            _decoder_log_total,
            effect_tensor,
        ) in self._iterate_on_direct_effect_of_latent_splits(
            adata=adata,
            dataloader=dataloader,
            add_to_counts=add_to_counts,
            deterministic=deterministic,
            compare_to=compare_to,
            **kwargs,
        ):
            # posterior mean, n_cells x n_latent
            latent = inference_outputs[MODULE_KEYS.QZ_KEY].loc

            if directional:
                pos_mask = (latent > 0).float().unsqueeze(-1)
                neg_mask = (latent < 0).float().unsqueeze(-1)
                effect_tensor = torch.stack(
                    [effect_tensor * pos_mask, effect_tensor * neg_mask],
                    dim=1,
                )  # n_samples x 2 x n_splits x n_genes

            yield effect_tensor, latent

    @torch.inference_mode()
    def set_latent_dimension_and_cell_stats(
        self,
        embed: AnnData,
        adata: AnnData | None = None,
        dataloader: Iterator[dict[str, Tensor | None]] | None = None,
        vanished_threshold: float = 0.5,
        compare_to: Literal["zero", "removed"] = "zero",
    ) -> None:
        """Annotate ``embed`` with latent dimension stats (``var``) and cell stats (``obs``).

        Typically the first interpretability step: in one pass over the data it ranks the latent
        factors, records the per-dimension activation stats, and records each cell's total decoder
        output, which :meth:`get_effect_of_splits_out_of_distribution` needs. When a split groups
        several latent dimensions (``n_split_latent < n_latent``), each split's reconstruction
        effect is broadcast to the latent dimensions it contains.

        Parameters
        ----------
        embed
            AnnData of the latent space (one ``var`` per latent factor, ``X`` holding the latent
            values). Annotated in place.
        adata
            AnnData to run on, with the same cells as ``embed``. Defaults to the model's registered
            AnnData.
        dataloader
            Custom minibatch iterator used instead of building one from ``adata``, yielding the
            same cells as ``embed``. Exactly one of ``adata`` / ``dataloader`` may be given.
        vanished_threshold
            A dimension (or direction) is flagged as "vanished" (inactive) when its maximum
            absolute latent value stays below this threshold.
        compare_to
            Reference for the effect of a factor: ``"zero"`` (default, the factor at ``z = 0``) or
            ``"removed"`` (the factor is left out).

        Notes
        -----
        Adds the columns ``reconstruction_effect``, ``order``, ``max_value``, ``mean``, ``min``,
        ``max``, ``std``, ``std_abs``, ``title`` and ``vanished`` (+ per-direction vanished flags)
        to ``embed.var``, and ``drvi_decoder_log_total`` (each cell's total decoder output before
        the softmax, in log space) to ``embed.obs``.
        The parameters are stored in ``embed.uns["drvi"]["latent_dimension_stats"]``.
        """
        n_latent = self.module.n_latent
        n_split = self.module.n_split_latent
        if "original_dim_id" not in embed.var:
            embed.var["original_dim_id"] = np.arange(embed.var.shape[0])

        effect_params = {"add_to_counts": 1.0, "compare_to": compare_to}
        recon_per_split = 0.0
        decoder_log_totals = []
        # effect_tensor: n_cells x n_splits x n_genes
        for (
            _inference_outputs,
            decoder_log_total,
            effect_tensor,
        ) in self._iterate_on_direct_effect_of_latent_splits(
            adata=adata, dataloader=dataloader, deterministic=True, **effect_params
        ):
            recon_per_split = recon_per_split + effect_tensor.abs_().sum(dim=-1).sum(dim=0).cpu()
            decoder_log_totals.append(decoder_log_total.cpu())

        embed.obs[DRVI_EMBED_KEYS.DECODER_LOG_TOTAL_KEY] = torch.cat(decoder_log_totals).numpy(
            force=True
        )

        # reconstruction effect is computed per split; when a split groups several latent dims
        # (n_split_latent < n_latent) broadcast each split's effect to the dims it contains.
        recon_per_dim = np.repeat(recon_per_split.numpy(force=True), n_latent // n_split)
        embed.var["reconstruction_effect"] = 0.0
        embed.var.loc[embed.var.sort_values("original_dim_id").index, "reconstruction_effect"] = (
            recon_per_dim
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
        embed.uns.setdefault(DRVI_EMBED_KEYS.UNS_KEY, {})[DRVI_EMBED_KEYS.STATS_PARAMS_KEY] = {
            **effect_params,
            "vanished_threshold": vanished_threshold,
        }

    def set_latent_dimension_stats(
        self,
        embed: AnnData,
        adata: AnnData | None = None,
        dataloader: Iterator[dict[str, Tensor | None]] | None = None,
        vanished_threshold: float = 0.5,
    ) -> None:
        """Annotate ``embed.var`` with per-dimension reconstruction effect, ordering and stats.

        .. deprecated:: 1.6.0
            Use :meth:`set_latent_dimension_and_cell_stats` instead.

        Delegates to :meth:`set_latent_dimension_and_cell_stats`, which computes the latent
        dimension statistics (``embed.var``) together with the per-cell statistics (``embed.obs``)
        in one pass over the data. See there for the parameters and the columns that are set.
        """
        warnings.warn(
            "`set_latent_dimension_stats` is deprecated; use "
            "`set_latent_dimension_and_cell_stats` instead.",
            DeprecationWarning,
            stacklevel=scvi.settings.warnings_stacklevel,
        )
        self.set_latent_dimension_and_cell_stats(
            embed, adata=adata, dataloader=dataloader, vanished_threshold=vanished_threshold
        )

    @torch.inference_mode()
    def get_effect_of_splits_within_distribution(
        self,
        adata: AnnData | None = None,
        dataloader: Iterator[dict[str, Tensor | None]] | None = None,
        add_to_counts: float = 10.0,
        deterministic: bool = True,
        directional: bool = True,
        compare_to: Literal["zero", "removed"] = "zero",
        aggregations: Sequence[Literal["max", "linear_weighted_mean", "exp_weighted_mean"]]
        | str = "ALL",
        skip_threshold: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """In-distribution per-split, per-gene effect scores.

        Aggregates each factor's per-gene effect over the observed data, weighting cells by how
        strongly the factor is activated.

        Parameters
        ----------
        adata
            AnnData to run on. Defaults to the model's registered AnnData.
        dataloader
            Custom minibatch iterator used instead of building one from ``adata``. Exactly one of
            ``adata`` / ``dataloader`` may be given.
        add_to_counts
            Pseudo-count forwarded to the effect computation.
        deterministic
            If ``True`` (default), use the posterior mean for the bottleneck (no sampling).
        directional
            If ``True`` (default), score the factor's positive and negative directions separately.
            Requires ``n_split_latent == n_latent``.
        compare_to
            Reference for the effect of a split: ``"zero"`` (default, the split at ``z = 0``) or
            ``"removed"`` (the split is left out).
        aggregations
            Which cell-aggregation(s) to compute: ``"max"`` (peak effect across cells),
            ``"linear_weighted_mean"`` and ``"exp_weighted_mean"`` (activation-weighted means), or
            ``"ALL"`` (default) for all three. A single name or a sequence is accepted.
        skip_threshold
            Cells whose latent activation is below this value contribute (near) zero weight to the
            weighted-mean aggregations, so weakly-activated cells are effectively ignored.
        kwargs
            Forwarded to :meth:`iterate_on_effect_of_splits_within_distribution`.

        Returns
        -------
        A dict mapping each requested aggregation to a ``(n_splits, n_genes)`` array (or
        ``(2, n_splits, n_genes)`` when ``directional``).
        """
        if aggregations == "ALL":
            aggregations = ["max", "linear_weighted_mean", "exp_weighted_mean"]
        elif isinstance(aggregations, str):
            aggregations = [aggregations]

        store = {}
        for i, (effect_tensor, latent) in enumerate(
            self.iterate_on_effect_of_splits_within_distribution(
                adata=adata,
                dataloader=dataloader,
                add_to_counts=add_to_counts,
                deterministic=deterministic,
                directional=directional,
                compare_to=compare_to,
                **kwargs,
            )
        ):
            for aggregation in aggregations:
                if aggregation == "max":
                    effect_agg = (
                        effect_tensor.to_dense().amax(dim=0).detach().cpu().numpy(force=True)
                    )
                    if i == 0:
                        store[aggregation] = {"result": effect_agg}
                    else:
                        store[aggregation]["result"] = np.maximum(
                            store[aggregation]["result"], effect_agg
                        )
                elif aggregation in ("linear_weighted_mean", "exp_weighted_mean"):
                    if directional:
                        weights = torch.stack(
                            [
                                latent.clamp(min=skip_threshold) - skip_threshold,
                                (-latent).clamp(min=skip_threshold) - skip_threshold,
                            ],
                            dim=1,
                        ).unsqueeze(-1)  # n_samples x 2 x n_latent x 1
                    else:
                        # weighting based on norm of each split (abs when n_split == n_latent).
                        weights = self._get_norm_of_splits(latent).unsqueeze(-1)
                        weights = weights.clamp(min=skip_threshold) - skip_threshold
                    if aggregation == "exp_weighted_mean":
                        weights = torch.exp(weights) - 1.0
                    effect_agg = (
                        (effect_tensor * weights)
                        .sum(dim=0)
                        .to_dense()
                        .detach()
                        .cpu()
                        .numpy(force=True)
                    )
                    sum_weights = weights.sum(dim=0).detach().cpu().numpy(force=True)
                    if i == 0:
                        store[aggregation] = {"result": effect_agg, "sum_weights": sum_weights}
                    else:
                        store[aggregation]["result"] = store[aggregation]["result"] + effect_agg
                        store[aggregation]["sum_weights"] = (
                            store[aggregation]["sum_weights"] + sum_weights
                        )
                else:
                    raise NotImplementedError()

        results = {}
        for aggregation in aggregations:
            if aggregation == "max":
                results[aggregation] = store[aggregation]["result"]
            else:
                results[aggregation] = store[aggregation]["result"] / np.maximum(
                    store[aggregation]["sum_weights"], 1.0
                )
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
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Out-of-distribution per-split, per-gene effect scores via latent traversal.

        Leverages DRVI's additive decoder: each latent factor ``Z_i`` is decoded by its own
        subnetwork ``f_i``, and the per-gene effects are aggregated over factors (``logsumexp`` or
        ``mean``). The effect of perturbing ``Z_i`` on a gene therefore depends only on ``f_i``,
        which is probed by traversing the dimension over discrete steps between its observed
        ``min`` and ``max`` (from :meth:`set_latent_dimension_and_cell_stats`), averaged over
        randomly sampled batch/covariate combinations. ``f_i``'s nonlinearity is summarized by its
        maximum contributions over the traversal.

        For each factor and gene, three log-fold-change (LFC) effect scores are returned, each
        ``(n_splits, n_genes)`` (or ``(2, n_splits, n_genes)`` when ``directional``, splitting the
        factor's negative ``[min, 0]`` and positive ``[0, max]`` traversal directions):

        * ``max_possible`` -- the **largest achievable** LFC: the factor's extreme contribution vs.
          its own minimum, with every other factor held at its minimum contribution.
          Overall shows how much a gene can be moved by the factor, regardless of other factors.
        * ``min_possible`` -- the same LFC but with every other factor held at its maximum
          contribution. Shrinks when a gene is driven by several factors.
          Overall specific is a factor's effect.
        * ``combined`` -- the product ``max_possible * min_possible``; large only when the factor
          is both strong and specific.

        With ``split_aggregation="mean"``, ``log(mu)`` is the mean of the splits, so the LFC is
        ``(max f_i - min f_i) / n_splits`` whatever the other factors and ``add_to_counts``:
        ``max_possible`` and ``min_possible`` coincide and ``combined`` is the squared LFC.

        ``add_to_counts`` is a pseudo-count, per ``1e6`` counts of a typical cell (the median of
        ``embed.obs["drvi_decoder_log_total"]``), folded into LFC calculations for numerical
        stability. See the DRVI paper :cite:p:`Moinfar2024` (Supplementary Note "Interpretation of
        Latent Factors via Additive Decoder Architecture") for the full derivation.

        This function requires ``embed.var`` to contain ``min`` and ``max`` and ``embed.obs`` to
        contain ``drvi_decoder_log_total``, as set by
        :meth:`set_latent_dimension_and_cell_stats`.

        The batch/covariate combinations are sampled randomly. Pass ``seed`` for a reproducible
        sample; ``None`` (default) leaves the RNG untouched, so it still honors a previously set
        ``scvi.settings.seed``.
        """
        if self.module.n_latent != self.module.n_split_latent:
            raise NotImplementedError(
                "out-of-distribution interpretability requires one split per latent."
            )

        if n_steps % 2 != 0:
            raise ValueError(f"n_steps must be even, got {n_steps}.")
        dim_mins = np.minimum(embed.var["min"].values, 0.0)
        dim_maxs = np.maximum(embed.var["max"].values, 0.0)
        decoder_log_total_key = DRVI_EMBED_KEYS.DECODER_LOG_TOTAL_KEY
        if decoder_log_total_key not in embed.obs:
            raise ValueError(
                f"`embed.obs` has no `{decoder_log_total_key}`; "
                "run `set_latent_dimension_and_cell_stats` first."
            )
        # add_to_counts pseudo-count per 1e6 counts of a typical cell, for numerical stability.
        log_add_to_counts = np.median(embed.obs[decoder_log_total_key]) + np.log(
            add_to_counts / 1e6
        )

        n_cat_total = [self.summary_stats.n_batch] + self._get_n_cats_per_cov()
        all_cat_combinations = np.asarray(
            list(itertools.product(*[range(n) for n in n_cat_total]))
        )
        # uses numpy's global RNG, so it is reproducible via ``scvi.settings.seed``; ``seed`` (when
        # given) reseeds it here, while ``seed=None`` leaves the RNG state untouched.
        if seed is not None:
            np.random.seed(seed)
        all_cat_combinations = np.random.permutation(all_cat_combinations)[:n_samples]

        n_combined = 0
        store = {"min_possible": None, "max_possible": None, "combined": None}
        for all_cats in all_cat_combinations:
            batch_val = all_cats[0].tolist()
            cat_vals = all_cats[1:].tolist()

            steps = np.linspace(1, 0, num=int(n_steps / 2), endpoint=False)
            span_values = np.concatenate(
                [steps[:, None] * dim_maxs[None, :], steps[:, None] * dim_mins[None, :]],
                axis=0,
            ).astype(np.float32)  # n_steps x n_latent

            effect_tensors = []
            for gen_output in self.iterate_on_decoded_latent_samples(
                z=span_values,
                lib=np.full(n_steps, 1e4),
                batch_values=np.full(n_steps, batch_val),
                cat_values=np.array([cat_vals] * n_steps) if cat_vals else None,
                cont_values=None,
                batch_size=batch_size,
                map_cat_values=False,
            ):
                effect_tensors.append(gen_output[DRVI_MODULE_KEYS.PX_UNAGGREGATED_PARAMS_KEY])
            effect_tensors = torch.cat(effect_tensors, dim=0)  # n_steps x n_splits x n_genes
            effect_tensors = effect_tensors.reshape(
                2, int(n_steps / 2), effect_tensors.shape[1], effect_tensors.shape[2]
            )

            # extremes of each factor's log-space contribution f_i over the traversal.
            min_per_split = effect_tensors.amin(dim=[0, 1])  # n_splits x n_genes
            max_per_split = effect_tensors.amax(dim=[0, 1])  # n_splits x n_genes
            # max over the +/- half-ranges separately when directional, else over the full range
            directional_max_per_split = (
                effect_tensors.amax(dim=1) if directional else max_per_split
            )

            if self.module.split_aggregation == "mean":
                # log(mu) is the mean of the splits: the LFC does not depend on other factors
                max_possible = min_possible = (
                    directional_max_per_split - min_per_split
                ) / self.module.n_split_latent
            else:
                background = min_per_split.new_tensor(log_add_to_counts)
                # All factors at minimum
                lse_min = torch.logaddexp(min_per_split.logsumexp(dim=0, keepdim=True), background)
                # All factors at maximum
                lse_max = torch.logaddexp(max_per_split.logsumexp(dim=0, keepdim=True), background)
                # effect_max-lfc: other factors held at their minimum (lse_min)
                max_possible = (
                    torch.log(
                        torch.exp(lse_min)
                        - torch.exp(min_per_split)
                        + torch.exp(directional_max_per_split)
                    )
                    - lse_min
                )
                # effect_min-lfc: other factors held at their maximum (lse_max)
                min_possible = torch.log(
                    torch.exp(lse_max)
                    - torch.exp(max_per_split)
                    + torch.exp(directional_max_per_split)
                ) - torch.log(
                    torch.exp(lse_max) - torch.exp(max_per_split) + torch.exp(min_per_split)
                )
            combined = max_possible * min_possible  # effect_combined

            if n_combined == 0:
                store["min_possible"] = min_possible
                store["max_possible"] = max_possible
                store["combined"] = combined
            else:
                store["min_possible"] = store["min_possible"] + min_possible
                store["max_possible"] = store["max_possible"] + max_possible
                store["combined"] = store["combined"] + combined
            n_combined += 1

        store = {k: (v / n_combined).detach().cpu().numpy() for k, v in store.items()}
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
        """Compute per-factor, per-gene interpretability scores and (optionally) store them.

        Top-level entry point for DRVI's latent-factor interpretability. It runs the in- and/or
        out-of-distribution analyses and collects their per-aggregation score matrices (one value
        per latent factor and gene) under a single, consistently named set of keys.

        Parameters
        ----------
        embed
            AnnData of the latent space (one ``var`` per latent factor), as annotated by
            :meth:`set_latent_dimension_and_cell_stats`. Scores are written to its ``varm``
            when ``inplace``.
        methods
            Which analyses to run: ``"IND"`` (in-distribution, over the data via
            :meth:`get_effect_of_splits_within_distribution`), ``"OOD"`` (default; out-of-
            distribution latent traversal via :meth:`get_effect_of_splits_out_of_distribution`), or
            ``"ALL"`` for both. A sequence of these or of specific scores (e.g. ``"OOD_combined"``)
            is also accepted.
        directional
            If ``True`` (default), each factor's positive and negative directions are scored
            separately and the resulting keys gain a ``_positive`` / ``_negative`` suffix. Requires
            ``n_split_latent == n_latent``.
        add_to_counts
            Pseudo-count forwarded to the underlying effect computations (see those methods). If
            ``None`` (default), 10 is used for IND and 100 for OOD.
        inplace
            If ``True`` (default), store each score matrix in ``embed.varm`` and the parameters
            used for it in ``embed.uns["drvi"]["interpretability_scores"][key]``, and return
            ``None``; otherwise return the scores as a dict and leave ``embed`` untouched.
        kwargs
            Extra keyword arguments forwarded to the underlying method(s), each filtered to the
            arguments that method actually accepts. An argument that none of them accepts raises a
            ``TypeError``. Useful ones include ``adata`` / ``dataloader``,
            ``deterministic``, ``compare_to`` and ``skip_threshold`` (IND), and ``n_steps``,
            ``n_samples``, ``seed`` and ``batch_size`` (OOD).

        Returns
        -------
        ``None`` when ``inplace=True`` (scores written to ``embed.varm``), otherwise a dict mapping
        each key to its ``(n_factors, n_genes)`` score matrix.

        Notes
        -----
        Keys are ``"{method}_{aggregation}[_positive|_negative]"``. The aggregations are ``max``,
        ``linear_weighted_mean`` and ``exp_weighted_mean`` for IND, and ``min_possible``,
        ``max_possible`` and ``combined`` for OOD (e.g. ``"OOD_combined_positive"``). These are the
        keys :meth:`get_interpretability_scores` reads back (default ``"OOD_combined"``).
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
        calculate_ind = any(m.startswith("IND") for m in methods)
        calculate_ood = any(m.startswith("OOD") for m in methods)

        all_results, used_params = {}, {}
        if calculate_ind:
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ind_params}
            result_dict = self.get_effect_of_splits_within_distribution(
                directional=directional, aggregations="ALL", **valid_kwargs
            )
            used_params["IND"] = {
                k: kwargs.get(k, ind_params[k].default)
                for k in ("add_to_counts", "compare_to", "skip_threshold")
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
                k: kwargs.get(k, ood_params[k].default)
                for k in ("add_to_counts", "n_steps", "n_samples")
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
                    logger.warning("Key %s already exists in embed.varm, overwriting.", key)
                embed.varm[key] = value
                method = key.split("_")[0]  # IND or OOD
                embed.uns.setdefault(DRVI_EMBED_KEYS.UNS_KEY, {}).setdefault(
                    DRVI_EMBED_KEYS.SCORE_PARAMS_KEY, {}
                )[key] = {**used_params[method]}
            return None
        return all_results

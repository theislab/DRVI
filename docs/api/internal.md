# Internal (developmental)

```{warning}
**For developmental internal use only.** Everything in {mod}`drvi.internal` layers experimental,
unstable extensions on top of the maintained {class}`scvi.external.DRVI` model. Its API may change
or be removed without notice. For general use, import the model as `scvi.external.DRVI` (or its
alias `drvi.model.DRVI`) and use the utilities in {mod}`drvi.utils`.
```

## Overview

`drvi.internal.DRVI` subclasses `scvi.external.DRVI` and adds a few experimental features on top,
inheriting everything else unchanged:

- **Streaming (online) metrics** (`track_streaming_metrics=True`, the default) — per-epoch latent
  statistics (non-vanished dimension counts) and, when the data was set up with a `labels_key`,
  streaming label/latent mutual-information scores, computed during training and logged to the
  model history.
- **Sparse latent representation** — `get_sparse_latent_representation` /
  `generate_sparse_latent_representation`, which threshold small latent means and return
  `scipy.sparse` matrices.
- **Gene-subsampled reconstruction** (`n_genes_to_reconstruct=N`) — each training step reconstructs
  a random subset of `N` genes (`None` = all genes), so the decoder's `n_hidden → n_genes`
  projection runs on the subset only. Useful for scalable training on very wide panels; validation
  and all inference paths stay dense.
- **Gradient scaling** (`gradient_scale`) — multiply the gradient flowing from the decoder heads
  back into the decoder body and encoder by a fixed factor (the forward pass is unchanged); `1.0`
  is a no-op.
- **Interpretability fixes** — `set_latent_dimension_and_cell_stats` replaces
  `set_latent_dimension_stats` and makes the interpretability scores more accurate. This will
  later be merged into scvi-tools.

Residual connections (`residual=True`) are no longer an internal feature: in scvi-tools 1.5.2 they
are an option of `scvi.external.DRVI` itself, which `drvi.internal.DRVI` inherits.

## DRVI (internal)

```{eval-rst}
.. currentmodule:: drvi

.. autosummary::
    :nosignatures:
    :toctree: generated

    internal.DRVI
    internal.drvi.DRVIModule
    internal.drvi.DecoderDRVI
    internal.drvi.DRVITrainingPlan
    internal.drvi.SparseLatentMixin
    internal.drvi.GenerativeMixinPatch
    internal.drvi.InterpretabilityMixinPatch
    internal.drvi.LatentStats
    internal.drvi.StreamingPairwiseMI
```

## Usage Example

```python
import drvi.internal

drvi.internal.DRVI.setup_anndata(
    adata,
    layer="counts",
    batch_key="batch",
    labels_key="cell_type",  # enables streaming MI metrics
)
model = drvi.internal.DRVI(
    adata,
    n_latent=32,
    n_layers=2,
)
model.train()

# streaming metrics are in the training history
model.history["non_vanished_validation"]

# sparse latent representation (useful with a non-negative mean_activation)
z_sparse = model.get_sparse_latent_representation(zero_threshold=0.1)
```

# Porting test fixtures

Real `drvi-py < 0.3.0` DRVI checkpoints used by `tests/utils/test_porting.py` to exercise
`drvi.utils.port_to_scvi_tools`. Each subdirectory is a saved model directory containing a
`model.pt` in the **old** (pre-0.3.0) drvi-py format — the format the porter consumes — and an
`expected.npz` with what the original drvi-py model computes on the recipe's data (see below).

| fixture                 | model configuration                                                                                  |
| ----------------------- | ---------------------------------------------------------------------------------------------------- |
| `default`               | defaults (gene dispersion, `decoder_reuse_weights="everywhere"`)                                     |
| `reuse_nowhere`         | `decoder_reuse_weights="nowhere"`                                                                    |
| `dispersion_gene_batch` | `dispersion="gene-batch"`                                                                            |
| `dispersion_gene_cell`  | `dispersion="gene-cell"`                                                                             |
| `n_split_1`             | `n_split_latent=1` (no latent splitting: a plain decoder)                                            |
| `v021_nb_orig`          | trained with **drvi-py 0.2.1**, `gene_likelihood="nb_orig"` (exercises the 0.2.1 -> 0.2.2 migration) |

`v021_nb_orig` must come from a drvi-py 0.2.1 checkout (it exercises the 0.2.1 -> 0.2.2 hop) with the same
recipe plus `gene_likelihood="nb_orig"`; since `drvi.__version__` is read from the installed package
metadata, set `drvi.__version__ = "0.2.1"` before `setup_anndata` so the checkpoint records the right version.

The in-package DRVI model was removed in 0.3.0, so these cannot be regenerated from the current
tree. To regenerate them, check out a `drvi-py < 0.3.0` tag (which still ships the model), then for
each configuration train a tiny model and `model.save(...)`:

```python
import anndata as ad, numpy as np, pandas as pd
from drvi.model import DRVI

rng = np.random.default_rng(0)
X = rng.poisson(1.0, size=(120, 20)).astype(np.float32)
adata = ad.AnnData(
    X=X,
    obs=pd.DataFrame(
        {"batch": [f"b{i % 2}" for i in range(120)], "cov": [f"c{i % 3}" for i in range(120)]},
        index=[f"cell_{i}" for i in range(120)],
    ),
    var=pd.DataFrame(index=[f"gene_{i}" for i in range(20)]),
)
adata.layers["counts"] = X.copy()
DRVI.setup_anndata(adata, layer="counts", batch_key="batch", categorical_covariate_keys=["cov"])
model = DRVI(adata, n_latent=8, encoder_dims=[32], decoder_dims=[32])  # + config kwargs per fixture
model.train(max_epochs=2, accelerator="cpu", batch_size=128, train_size=0.9)
model.save("tests/data/porting/<fixture>", overwrite=True, save_anndata=False)
```

## Reference outputs (`expected.npz`)

`test_ported_model_matches_drvi_py` loads each ported checkpoint in scvi-tools and compares it numerically
with `expected.npz`, which must be computed **with the drvi-py release that saved the fixture** (not
with the porter or scvi-tools), right after the recipe above:

```python
import torch

model = DRVI.load("tests/data/porting/<fixture>", adata=adata)
model.module.eval()
model.module.fully_deterministic = True  # decode the posterior mean instead of a sample
tensors = next(iter(model._make_data_loader(adata=adata, batch_size=adata.n_obs, shuffle=False)))
with torch.no_grad():
    inference, generative = model.module(tensors, compute_loss=False)
    px = generative["px"]
    np.savez_compressed(
        "tests/data/porting/<fixture>/expected.npz",
        X=X,  # the counts, so the test does not depend on numpy's random stream
        latent=inference["qzm"].numpy(),  # posterior mean
        px_mean=px.mean.numpy(),  # reconstructed mean at the posterior mean
        nll=-px.log_prob(tensors["X"]).sum(-1).numpy(),  # per-cell reconstruction loss
    )
```

from typing import NamedTuple

from scvi.external.drvi._constants import _DRVI_MODULE_KEYS


class _InternalDRVIModuleKeys(_DRVI_MODULE_KEYS):
    # generative-output key carrying the sampled gene indices from a subsampled step to loss()
    RECONSTRUCTION_INDICES_KEY: str = "reconstruction_indices"


class _DRVI_EMBED_KEYS(NamedTuple):
    # ``embed.obs`` column set by ``set_latent_dimension_and_cell_stats``: each cell's total
    # decoder output before the softmax, in log space.
    DECODER_LOG_TOTAL_KEY: str = "drvi_decoder_log_total"
    # ``embed.uns`` entry with the parameters used for the latent dimension stats and for each score
    # in ``embed.varm``.
    UNS_KEY: str = "drvi"
    STATS_PARAMS_KEY: str = "latent_dimension_stats"
    SCORE_PARAMS_KEY: str = "interpretability_scores"


DRVI_MODULE_KEYS = _InternalDRVIModuleKeys()
DRVI_EMBED_KEYS = _DRVI_EMBED_KEYS()

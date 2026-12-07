"""Public API for the multimodal_jepa package."""

from .config import Config, load_config
from .data.containers import MultimodalData, PreparedData, SplitIndices
from .data.loaders import prepare_data
from .experiment import EmbeddingResult, MultimodalJEPAExperiment, ReconstructionResult
from .models.model import MultimodalJEPA

__all__ = [
    "Config",
    "EmbeddingResult",
    "MultimodalData",
    "MultimodalJEPA",
    "MultimodalJEPAExperiment",
    "PreparedData",
    "ReconstructionResult",
    "SplitIndices",
    "load_config",
    "prepare_data",
]

__version__ = "0.1.0"


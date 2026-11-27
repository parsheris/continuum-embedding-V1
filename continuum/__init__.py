"""continuum-embedding-V1: 50M multilingual code+cyber embedding model."""

__version__ = "0.1.0"

from continuum.config import ModelConfig, load_model_config
from continuum.model import ContinuumEmbedding

__all__ = ["ModelConfig", "load_model_config", "ContinuumEmbedding", "__version__"]

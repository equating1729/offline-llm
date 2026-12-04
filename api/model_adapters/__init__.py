"""Inference adapters for supported model backends."""

from model_adapters.base import ModelAdapter
from model_adapters.llama_cpp import LlamaCppAdapter

__all__ = ["ModelAdapter", "LlamaCppAdapter"]

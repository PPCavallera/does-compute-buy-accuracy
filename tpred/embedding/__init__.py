from . import walks
from .base import (
    INDUCTIVE,
    REGISTRY,
    TRANSDUCTIVE,
    Embedding,
    initial_features,
    register,
)


def get(name):
    """The embedding class. KeyError for a name that exists nowhere.

    Kept as a function rather than a bare dict lookup because the panel calls
    it by the string a predictor's `needs_embedding` carries, and a typo there
    IS a wiring bug worth a loud failure.
    """
    if name in REGISTRY:
        return REGISTRY[name]
    raise KeyError(f"unknown embedding: {name}")


def available():
    """Every registered name."""
    return sorted(REGISTRY)


__all__ = [
    "INDUCTIVE",
    "REGISTRY",
    "TRANSDUCTIVE",
    "Embedding",
    "available",
    "get",
    "initial_features",
    "register",
    "walks",
]

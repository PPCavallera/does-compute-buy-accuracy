from . import heuristics, light, recency, temporal
from .base import (
    DEEP,
    FAMILY_ORDER,
    FREE,
    LIGHT,
    RECENCY,
    REGISTRY,
    Context,
    Predictor,
    as_f32,
    by_family,
    register,
)
from .state import GraphState, state_at

from .heuristics.adamic_adar import matrix as adamic_adar
from .heuristics.katz import matrix as katz
from .heuristics.ppr import matrix as ppr
from .heuristics.resource_allocation import matrix as resource_allocation

__all__ = [
    "DEEP",
    "FAMILY_ORDER",
    "FREE",
    "LIGHT",
    "RECENCY",
    "REGISTRY",
    "Context",
    "GraphState",
    "Predictor",
    "adamic_adar",
    "as_f32",
    "by_family",
    "heuristics",
    "katz",
    "light",
    "ppr",
    "recency",
    "register",
    "resource_allocation",
    "state_at",
    "temporal",
]


def all_scores(ctx, u, v, family=None):
    """Prepare and run every applicable CPU predictor. {name: scores}.

    A CONVENIENCE FOR THE CHECKS, NOT AN ORCHESTRATOR. It SILENTLY SKIPS the
    `needs_gpu` models, so the 4 deep ones vanish without a trace --
    acceptable for a check that only wants CPU, unacceptable for a report.
    `tpred.panel` exists for that and emits one row per cell, including those
    that did not run, with their status: an absent row is indistinguishable
    from a model never written.

    Do not build a panel on this function.
    """
    out = {}
    for cls in by_family(family, ctx.corpus):
        model = cls()
        if model.needs_gpu:
            continue
        out[model.name] = model.prepare(ctx).score(u, v)
    return out

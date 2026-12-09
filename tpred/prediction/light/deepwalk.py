from ..base import register
from .common import LightModel


@register
class LightDeepWalk(LightModel):
    name = "light_deepwalk"
    needs_embedding = "deepwalk"

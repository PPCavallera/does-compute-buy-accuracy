from ..base import register
from .common import LightModel


@register
class LightStructural(LightModel):
    name = "light_structural"

from ..base import register
from .common import LightModel


@register
class LightCluster(LightModel):
    name = "light_cluster"
    needs_clustering = "real"

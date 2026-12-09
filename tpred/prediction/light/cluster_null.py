from ..base import register
from .cluster import LightCluster


@register
class LightClusterNull(LightCluster):
    name = "light_cluster_null"
    needs_clustering = "shuffled"

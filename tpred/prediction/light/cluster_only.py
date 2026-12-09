from ..base import register
from .common import LightModel


@register
class LightClusterOnly(LightModel):
    name = "light_cluster_only"
    needs_clustering = "real"
    uses_pair_features = False


@register
class LightClusterOnlyNull(LightClusterOnly):
    """Subclassing, not copying: the two arms must differ in the partition
    alone, and inheritance is the only form of that guarantee that cannot
    drift. Same argument as null.py in the free family and cluster_null.py
    here.
    """

    name = "light_cluster_only_null"
    needs_clustering = "shuffled"

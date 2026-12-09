from ..base import register
from .common import LightModel


@register
class LightNode2Vec(LightModel):
    name = "light_node2vec"
    needs_embedding = "node2vec"

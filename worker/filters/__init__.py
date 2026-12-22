"""The filters, by node id. Importing this package registers them all."""

NODES = {}


def node(node_id):
    """Registers a filter: `request -> (h, w, 4) float32`, premultiplied linear."""

    def register(function):
        NODES[node_id] = function
        return function

    return register


from . import artistic, blur, color, detail, edges, morphology, repair, threshold  # noqa: E402,F401
from . import codes, faces, match, measure, objects, segment, select, text  # noqa: E402,F401

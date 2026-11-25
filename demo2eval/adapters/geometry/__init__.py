"""Select an explicit metric-query implementation."""

from demo2eval.adapters.geometry.cpu import MetricMeshQuery


def make_query(mesh, backend: str):
    if backend == "trimesh":
        return MetricMeshQuery(mesh)
    if backend == "warp":
        from demo2eval.adapters.geometry.warp import WarpQuery

        return WarpQuery(mesh)
    raise ValueError("unknown explicit mesh-query backend")

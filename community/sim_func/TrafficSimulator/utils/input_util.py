from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from .const import *


def filter_has_pedestrian_polys(
    ped_positions: List[Tuple[float, float, float]],
    junc_id_2_walking_poly: Optional[Dict[int, Polygon]] = None,
) -> Tuple[Dict[int, Polygon], Dict[int, List[Point]]]:
    _ped_tree = STRtree([Point(p) for p in ped_positions])  # 只保留xy
    _tid_2_point = {tid: Point(p) for tid, p in enumerate(ped_positions)}
    junc_id_2_poly: Dict[int, Polygon] = {}
    junc_id_2_ped_points: Dict[int, List[Point]] = {}
    if junc_id_2_walking_poly:
        for junc_id, poly in junc_id_2_walking_poly.items():
            poly_coords = list(poly.exterior.coords)
            if all(len(c) == 3 for c in poly_coords):
                # 有z轴
                poly_zs = [c[-1] for c in poly_coords]
            else:
                poly_zs = []
            _tree_ids = _ped_tree.query(poly.buffer(BUFFER_LENGTH))
            near_ped_points = [_tid_2_point[tid] for tid in _tree_ids]
            # 只保留z轴距离足够的
            near_ped_points = [
                p
                for p in near_ped_points
                if not poly_zs
                or any(np.abs(_z - p.z) < Z_AXIS_THRESHOLD for _z in poly_zs)
            ]
            junc_id_2_ped_points[junc_id] = near_ped_points
            if any(p.within(poly) for p in near_ped_points):
                junc_id_2_poly[junc_id] = poly
    return (junc_id_2_poly, junc_id_2_ped_points)

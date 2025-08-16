from collections import defaultdict
from typing import Dict, List

import numpy as np
from shapely.geometry import Point
from shapely.strtree import STRtree

from .const import *


def get_junc_id2overlap_walking_lids(
    walking_lane_tree: STRtree,
    w_lanes_dict: Dict[int, Dict],
    tree_id_2_walking_lane_id: Dict[int, int],
    ped_points: List[Point],
) -> Dict[int, List[int]]:
    junc_id2overlap_walking_lids: Dict[int, List[int]] = defaultdict(list)
    for _point in ped_points:
        _tree_ids = walking_lane_tree.query(_point.buffer(PEDESTRIAN_RADIUS))
        for _tid in _tree_ids:
            w_lane = w_lanes_dict[tree_id_2_walking_lane_id[_tid]]
            if any(np.abs(_z - _point.z) < Z_AXIS_THRESHOLD for _z in w_lane["z_s"]):
                _junc_id, _l_id = [w_lane[_k] for _k in ["parent_junction_id", "id"]]
                junc_id2overlap_walking_lids[_junc_id].append(_l_id)
                break
    return junc_id2overlap_walking_lids

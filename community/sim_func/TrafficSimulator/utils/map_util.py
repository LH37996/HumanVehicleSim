from typing import Dict, List, Tuple

import numpy as np
import pycityproto.city.map.v2.map_pb2 as mapv2
from mosstool.type import Map
from mosstool.util.format_converter import dict2pb, pb2dict
from shapely.geometry import LineString
from shapely.strtree import STRtree

from .const import *


def format_checker(m: Map):
    _lanes_dict = {i.id: i for i in m.lanes}
    for r in m.roads:
        _d_lane_ids = [
            lid
            for lid in r.lane_ids
            if _lanes_dict[lid].type == mapv2.LANE_TYPE_DRIVING
        ]
        if not len(_d_lane_ids) == 1:
            raise ValueError(f"more than 1 driving-lane in road {r.id}!")
    for j in m.junctions:
        for g in j.driving_lane_groups:
            if not len(g.lane_ids) == 1:
                # road只有一条driving lane，那么连接两个road的junc lane自然也只有一条
                raise ValueError(
                    f"more than 1 junc-lane between road {g.in_road_id} and road {g.out_road_id}!"
                )


def pedestrian_map_convert(m: Map) -> Map:
    """
    将步行道转换为特殊的车行道 来适配行人模拟
    """
    m_dict = pb2dict(m)
    # 1. 所有车行道，人行道类型互换
    _road_walk_lanes, _junc_walk_lanes = [], []
    for l_dict in m_dict["lanes"]:
        l_dict["max_speed"] = 15 / 3.6  # 15km/h
        if l_dict["type"] == mapv2.LANE_TYPE_DRIVING:
            l_dict["type"] = mapv2.LANE_TYPE_WALKING
        else:
            l_dict["type"] = mapv2.LANE_TYPE_DRIVING
            if l_dict["parent_id"] < JUNC_START_ID:
                _road_walk_lanes.append(l_dict)
            else:
                _junc_walk_lanes.append(l_dict)
    new_roads: List[Dict] = []
    # 人行道组成的road
    _lane_id2pid = {}
    for road_id, l in enumerate(_road_walk_lanes, start=ROAD_START_ID):
        new_roads.append(
            {
                "id": road_id,
                "lane_ids": [
                    l["id"],
                ],
            }
        )
        l["parent_id"] = road_id
        _lane_id2pid[l["id"]] = road_id
    m_dict["roads"] = new_roads
    return dict2pb(m_dict, Map())


def build_driving_lane_tree(m: Map) -> Tuple[STRtree, Dict[int, int], Dict[int, Dict]]:
    _d_lane_dict = {}
    _geoms = []
    _tree_id_2_lane_id = {}
    _t_id = 0
    for l in m.lanes:
        if l.type != mapv2.LANE_TYPE_DRIVING:
            continue
        else:
            _line = LineString([(n.x, n.y, n.z) for n in l.center_line.nodes])
            _z_s = [n.z for n in l.center_line.nodes]
            _d_lane_dict[l.id] = {
                "id": l.id,
                "geo": _line,
                "z_s": _z_s,
                "parent_road_id": l.parent_id,
                "pre_lane_ids": set({pre.id for pre in l.predecessors}),
                "suc_lane_ids": set({suc.id for suc in l.successors}),
            }
            if True or l.parent_id < JUNC_START_ID:
                _geoms.append(_line)
                _tree_id_2_lane_id[_t_id] = l.id
                _t_id += 1
    return (
        STRtree(_geoms),
        _tree_id_2_lane_id,
        _d_lane_dict,
    )


def build_walking_lane_tree(m: Map) -> Tuple[STRtree, Dict[int, int], Dict[int, Dict]]:
    _w_lane_dict = {}
    _geoms = []
    _tree_id_2_lane_id = {}
    _t_id = 0
    _pb_lanes_dict = {i.id: i for i in m.lanes}
    for j in m.junctions:
        for w_lid in j.lane_ids:
            l = _pb_lanes_dict[w_lid]
            if l.type != mapv2.LANE_TYPE_WALKING:
                continue
            else:
                _overlap_d_lids = [
                    _o.other.lane_id
                    for _o in l.overlaps
                    if _pb_lanes_dict[_o.other.lane_id].type == mapv2.LANE_TYPE_DRIVING
                ]
                _line = LineString([(n.x, n.y, n.z) for n in l.center_line.nodes])
                _z_s = [n.z for n in l.center_line.nodes]
                _w_lane_dict[l.id] = {
                    "id": l.id,
                    "geo": _line,
                    "z_s": _z_s,
                    "parent_junction_id": l.parent_id,
                    "pre_lane_ids": set({pre.id for pre in l.predecessors}),
                    "suc_lane_ids": set({suc.id for suc in l.successors}),
                }
                if len(_overlap_d_lids) > 0:
                    _geoms.append(_line)
                    _tree_id_2_lane_id[_t_id] = l.id
                    _t_id += 1
    return (
        STRtree(_geoms),
        _tree_id_2_lane_id,
        _w_lane_dict,
    )


def get_map_auxiliary_dict(m: Map):
    # 辅助数据结构（各种ID之间的查找）
    _in_out_road_id_2_junc_lid = {}
    for j in m.junctions:
        for g in j.driving_lane_groups:
            _rid_pair = (g.in_road_id, g.out_road_id)
            _in_out_road_id_2_junc_lid[_rid_pair] = g.lane_ids[0]
    _rid_2_unique_drving_lid = {}
    _lanes_dict = {i.id: i for i in m.lanes}
    for r in m.roads:
        _d_lane_ids = [
            lid
            for lid in r.lane_ids
            if _lanes_dict[lid].type == mapv2.LANE_TYPE_DRIVING
        ]
        _rid_2_unique_drving_lid[r.id] = _d_lane_ids[0]
    return (_in_out_road_id_2_junc_lid, _rid_2_unique_drving_lid)

import logging
from typing import Dict, List, Literal, Tuple, Union

import numpy as np
from shapely.geometry import Point
from shapely.strtree import STRtree

from ..entity.entitytype import INVERSE_LANE_START_ID
from ..entity.person.router import Router

from .const import *


def get_new_vehicle_args(
    driving_lane_tree: STRtree,
    d_lanes_dict: Dict[int, Dict],
    tree_id_2_driving_lane_id: Dict[int, int],
    router: Router,
    veh_od: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
) -> Union[Tuple[float, int, float, int, float, List[int], str], None]:
    assert len(veh_od) == 2
    _start_p, _end_p = [Point(_xyz) for _xyz in veh_od]
    _start_tree_ids, _end_tree_ids = driving_lane_tree.query(
        _start_p.buffer(SEARCH_RADIUS)
    ), driving_lane_tree.query(_end_p.buffer(SEARCH_RADIUS))
    _start_lanes, _end_lanes = (
        [d_lanes_dict[tree_id_2_driving_lane_id[tid]] for tid in _tree_ids]
        for _tree_ids in (_start_tree_ids, _end_tree_ids)
    )
    # 按距离排序
    _start_lanes = sorted(_start_lanes, key=lambda x: x["geo"].distance(_start_p))
    _end_lanes = sorted(_end_lanes, key=lambda x: x["geo"].distance(_end_p))
    _candidate_res: List[
        Tuple[Tuple[int, float], Tuple[int, float], List[int], float]
    ] = []  # (start_lane_id,start_s), (end_lane_id,end_s), route_lane_ids, cost
    if sim_type == "vehicle":
        p_length = DEFAULT_VEHICLE_LENGTH
        for _s_lane in _start_lanes:
            _s_zs = _s_lane["z_s"]
            if all(np.abs(_z - _start_p.z) >= Z_AXIS_THRESHOLD for _z in _s_zs):
                continue
            for _e_lane in _end_lanes:
                _e_zs = _e_lane["z_s"]
                if all(np.abs(_z - _end_p.z) >= Z_AXIS_THRESHOLD for _z in _e_zs):
                    continue
                _s_geo, _s_id = _s_lane["geo"], _s_lane["id"]
                _s_proj_s = np.clip(
                    _s_geo.project(_start_p),
                    0.01 * _s_geo.length,
                    0.99 * _s_geo.length,
                )
                start_lane_pos = (_s_id, _s_proj_s)
                _e_geo, _e_id = _e_lane["geo"], _e_lane["id"]
                _e_proj_s = np.clip(
                    _e_geo.project(_end_p),
                    0.01 * _e_geo.length,
                    0.99 * _e_geo.length,
                )
                end_lane_pos = (_e_id, _e_proj_s)
                if _s_id == _e_id:
                    if _e_proj_s > _s_proj_s:
                        route_lane_ids = [_s_id]
                        route_cost = _e_proj_s - _s_proj_s
                        _candidate_res.append(
                            (start_lane_pos, end_lane_pos, route_lane_ids, route_cost)
                        )
                else:
                    route_lane_ids = router.get_lane_route(
                        start_lane=_s_lane["id"],
                        end_lane=_e_lane["id"],
                        route_type="drive",
                    )
                    if len(route_lane_ids) > 0:
                        route_cost = np.sum(router.get_lane_costs(route_lane_ids))

                        _candidate_res.append(
                            (start_lane_pos, end_lane_pos, route_lane_ids, route_cost)
                        )
    else:
        p_length = DEFAULT_PEDESTRIAN_LENGTH
        for _s_lane in _start_lanes:
            _s_zs = _s_lane["z_s"]
            if all(np.abs(_z - _start_p.z) >= Z_AXIS_THRESHOLD for _z in _s_zs):
                continue
            for _e_lane in _end_lanes:
                _e_zs = _e_lane["z_s"]
                if all(np.abs(_z - _end_p.z) >= Z_AXIS_THRESHOLD for _z in _e_zs):
                    continue
                _s_geo, _s_id = _s_lane["geo"], _s_lane["id"]
                _s_proj_s = np.clip(
                    _s_geo.project(_start_p), 0.01 * _s_geo.length, 0.99 * _s_geo.length
                )
                start_lane_pos = (_s_id, _s_proj_s)
                _e_geo, _e_id = _e_lane["geo"], _e_lane["id"]
                _e_proj_s = np.clip(
                    _e_geo.project(_end_p), 0.01 * _e_geo.length, 0.99 * _e_geo.length
                )
                end_lane_pos = (_e_id, _e_proj_s)
                if _s_id == _e_id:
                    route_lane_ids = [_s_id]
                    if _e_proj_s < _s_proj_s:  # 反向
                        start_lane_pos = (
                            _s_id + INVERSE_LANE_START_ID,
                            _s_geo.length - _s_proj_s,
                        )
                        end_lane_pos = (
                            _s_id + INVERSE_LANE_START_ID,
                            _s_geo.length - _e_proj_s,
                        )
                        route_lane_ids = [_s_id + INVERSE_LANE_START_ID]
                        route_cost = _s_proj_s - _e_proj_s
                    route_cost = _e_proj_s - _s_proj_s
                    _candidate_res.append(
                        (start_lane_pos, end_lane_pos, route_lane_ids, route_cost)
                    )
                else:
                    _route_lane_ids = router.get_lane_route(
                        start_lane=_s_lane["id"], end_lane=_e_lane["id"]
                    )
                    _route_costs = router.get_lane_costs(_route_lane_ids)
                    route_cost = np.sum(_route_costs) if _route_costs else 0.0
                    if len(_route_lane_ids) > 0:
                        has_reverse_lane_ids = []
                        for cur_lid, next_lid in zip(
                            _route_lane_ids[:-1], _route_lane_ids[1:]
                        ):
                            cur_lane = d_lanes_dict[cur_lid]
                            if next_lid in cur_lane["suc_lane_ids"]:
                                has_reverse_lane_ids.append(cur_lid)
                            elif next_lid in cur_lane["pre_lane_ids"]:
                                has_reverse_lane_ids.append(
                                    cur_lid + INVERSE_LANE_START_ID
                                )
                            else:
                                raise ValueError(
                                    f"lane {cur_lid} and lane {next_lid} are not connected!"
                                )
                            # 看下一个lane在什么方向决定前进方向
                        end_lane_id = _route_lane_ids[-1]
                        last_lane_id = has_reverse_lane_ids[-1]
                        if last_lane_id >= INVERSE_LANE_START_ID:
                            last_lane = d_lanes_dict[
                                last_lane_id - INVERSE_LANE_START_ID
                            ]
                            assert end_lane_id in last_lane["pre_lane_ids"]
                            has_reverse_lane_ids.append(
                                end_lane_id + INVERSE_LANE_START_ID
                            )
                        else:
                            last_lane = d_lanes_dict[last_lane_id]
                            assert end_lane_id in last_lane["suc_lane_ids"]
                            has_reverse_lane_ids.append(end_lane_id)
                        _candidate_res.append(
                            (
                                start_lane_pos,
                                end_lane_pos,
                                has_reverse_lane_ids,
                                route_cost,
                            )
                        )
    if len(_candidate_res) == 0:
        # 没有路径 不加入这辆车
        # raise ValueError(f"No route between {_start_p} and {_end_p}!")
        s_lids = [l["id"] for l in _start_lanes]
        e_lids = [l["id"] for l in _end_lanes]
        logging.warning(
            f"No route between {_start_p} and {_end_p}! start_lane_ids:{s_lids} end_lane_ids{e_lids}"
        )
        return None
    else:
        min_res = min(_candidate_res, key=lambda x: x[-1])
        (start_lid, start_s), (end_lid, end_s), route_lane_ids, _ = min_res
        return (
            p_length,
            start_lid,
            start_s,
            end_lid,
            end_s,
            route_lane_ids,
            "human",
        )


def cal_nearest_distance(
    driving_lane_tree: STRtree,
    d_lanes_dict: Dict[int, Dict],
    tree_id_2_driving_lane_id: Dict[int, int],
    router: Router,
    start_lane_pos: Tuple[int, float],
    out_position_lists: List[Tuple[float, float, float]],
    vehicle_route_lane_ids: List[int],
    sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
) -> Tuple[float, Tuple[float, float, float]]:
    # if not sim_type == "vehicle":
    #     raise ValueError(f"Invalid sim_type {sim_type}!")
    vehicle_route_lane_ids_set = set(vehicle_route_lane_ids)
    _end_ps = [Point(_xyz) for _xyz in out_position_lists]
    _end_tree_id_lists = [
        [tid for tid in driving_lane_tree.query(_end_p.buffer(SEARCH_RADIUS))]
        for _end_p in _end_ps
    ]
    _end_tree_id_lists = [
        [lid for lid in lids if lid in vehicle_route_lane_ids_set]
        for lids in _end_tree_id_lists
    ]
    _end_lanes_lists = [
        [d_lanes_dict[tree_id_2_driving_lane_id[tid]] for tid in _end_tree_ids]
        for _end_tree_ids in _end_tree_id_lists
    ]
    _candidate_res: List[
        Tuple[
            List[int],
            Tuple[int, float],
            Tuple[int, float],
            Tuple[float, float, float],
            float,
        ]
    ] = (
        []
    )  # route_lane_ids, (start_lane_id,start_s), (end_lane_id,end_s), out_position, route_cost
    _s_id, _s_proj_s = start_lane_pos
    _s_lane = d_lanes_dict[_s_id]
    for _end_lanes, _end_p, _out_pos in zip(
        _end_lanes_lists, _end_ps, out_position_lists
    ):
        for _e_lane in _end_lanes:
            _e_zs = _e_lane["z_s"]
            if all(np.abs(_z - _end_p.z) >= Z_AXIS_THRESHOLD for _z in _e_zs):
                continue
            _e_geo, _e_id = _e_lane["geo"], _e_lane["id"]
            _e_proj_s = np.clip(
                _e_geo.project(_end_p),
                0.01 * _e_geo.length,
                0.99 * _e_geo.length,
            )
            end_lane_pos = (_e_id, _e_proj_s)
            if _s_id == _e_id:
                if _e_proj_s > _s_proj_s:
                    route_lane_ids = [_s_id]
                    route_cost = _e_proj_s - _s_proj_s
                    _candidate_res.append(
                        (
                            route_lane_ids,
                            start_lane_pos,
                            end_lane_pos,
                            _out_pos,
                            route_cost,
                        )
                    )
            else:
                route_lane_ids = router.get_lane_route(
                    start_lane=_s_lane["id"],
                    end_lane=_e_lane["id"],
                    route_type="drive",
                )
                if len(route_lane_ids) > 0:
                    start_length, end_length = router.get_lane_costs([_s_id, _e_id])
                    route_cost = np.sum(router.get_lane_costs(route_lane_ids))
                    # 调整route_cost
                    if _s_id < INVERSE_LANE_START_ID:
                        route_cost -= _s_proj_s
                    else:
                        route_cost -= start_length - _s_proj_s
                    if _e_id < INVERSE_LANE_START_ID:
                        route_cost -= end_length - _e_proj_s
                    else:
                        route_cost -= _e_proj_s
                    _candidate_res.append(
                        (
                            route_lane_ids,
                            start_lane_pos,
                            end_lane_pos,
                            _out_pos,
                            route_cost,
                        )
                    )
    if len(_candidate_res) == 0:
        logging.warning(f"No route between {start_lane_pos} and {_end_ps}!")
        return (-1, (0.0, 0.0, 0.0))
    else:
        min_res = min(_candidate_res, key=lambda x: x[-1])  # cost
        route_lane_ids, start_lane_pos, end_lane_pos, out_pos, route_cost = min_res
        logging.debug(
            f"route_lane_ids: {route_lane_ids} route_cost: {route_cost} start:{start_lane_pos} end:{end_lane_pos}"
        )
        return (route_cost, out_pos)


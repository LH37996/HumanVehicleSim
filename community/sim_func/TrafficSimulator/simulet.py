import logging
from typing import Dict, List, Literal, Optional, Set, Tuple, Union, cast

from mosstool.type import Map
from shapely.geometry import Point, Polygon

from .entity.context import Context
from .entity.person.router import Router
from .utils.const import *
from .utils.input_util import filter_has_pedestrian_polys
from .utils.junction_util import get_junc_id2overlap_walking_lids
from .utils.map_util import (build_driving_lane_tree, build_walking_lane_tree,
                            format_checker, pedestrian_map_convert)
from .utils.person_util import cal_nearest_distance, get_new_vehicle_args


class SimuletPy:
    def __init__(
        self,
        m: Map,
        dt: float = 1.0,
        sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
    ):
        """
        简易车辆模拟器

        Args:
        - m (Map): 模拟使用的地图，要求路网中每个road有且仅有一个driving lane.
        - dt (float): 模拟时间步长，单位s
        """
        # 每条road有且仅有一个driving lane
        if sim_type == "vehicle":
            pass
        elif sim_type == "pedestrian":
            m = pedestrian_map_convert(m)
        else:
            raise ValueError(f"Invalid sim_type {sim_type}!")
        self.sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = sim_type
        format_checker(m)
        self.router = Router(m)
        self.driving_lane_tree, self.tree_id_2_driving_lane_id, self.d_lanes_dict = (
            build_driving_lane_tree(m)
        )
        self.walking_lane_tree, self.tree_id_2_walking_lane_id, self.w_lanes_dict = (
            build_walking_lane_tree(m)
        )
        self._person_id = 0
        self._step = 0
        self.dt = dt
        self.ctx = Context(m, sim_type)
        self.veh_od_and_steps: List[
            Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], int]
        ] = []  # next_one_step上次输出的所有车的起终点坐标以及对应的输入step
        self._veh_od_step_to_id: Dict[
            Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], int],
            int,
        ] = {}  # 起终点坐标和对应的输入step对应的车辆id
        self._id_to_veh_od_step: Dict[
            int,
            Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], int],
        ] = {}  # 车辆id对应的起终点坐标和对应的输入step
        self._finished_veh_ids: Set[int] = set()  # 所有已结束的车辆id

    def next_one_step(
        self,
        orig_veh_ods: List[
            Tuple[Tuple[float, float, float], Tuple[float, float, float]]
        ],
        ped_positions: List[Tuple[float, float, float]],
        junc_id_2_walking_poly: Optional[Dict[int, Polygon]] = None,
        extra_output: bool = False,
        activate_traffic_light: bool = True,
        pause_height_threshold: Optional[float] = None,
        activate_pause: bool = False,
    ) -> Tuple[
        List[
            Tuple[Tuple[float, float, float], Tuple[float, float, float]]
        ],  # 所有车的起终点坐标
        List[Tuple[float, float, float]],  # 所有车的坐标（含z）
    ]:
        """
        模拟推进一个step

        Args:
        - orig_veh_ods (List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]): 当前正在运行的车辆的OD对，车辆抵达终点对应的OD对将从对应位置删除，在上一step输出的基础上在末尾加新的OD对可实现中途加入车辆.
        - ped_positions (List[Tuple[float, float, float]]): 行人在当前step的位置，用于控制路口信控.
        - junc_id_2_walking_poly (Optional[Dict[int, Polygon]]): 路口对应的行人通行区域.
        - extra_output (bool): 是否启用额外的角度输出.
        - activate_traffic_light (bool): 是否启用信控.
        - pause_height_threshold (Optional[float]): 高度低于此值(单位:m)的车辆被暂停
        - activate_pause (bool): 是否启用根据高度暂停车辆/行人的功能.

        Returns:
        - veh_ods (List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]): 当前正在运行的车辆的OD对
        - veh_positions (List[Tuple[float, float, float]]): 所有车的坐标（含z）
        """
        # tuple化
        tuple_veh_ods = []
        for _veh_od in orig_veh_ods:
            _o, _d = _veh_od
            tuple_veh_ods.append(tuple([tuple(_o), tuple(_d)]))
        _added_tuple_veh_ods = tuple_veh_ods[len(self.veh_od_and_steps) :]
        cur_step = self._step
        # 1.加入新的车辆 相比上一次输出多出来的车都是新车
        no_route_indexes: Set[int] = set()
        for _idx, _veh_od in enumerate(
            _added_tuple_veh_ods, start=len(self.veh_od_and_steps)
        ):
            to_add_arg = get_new_vehicle_args(
                driving_lane_tree=self.driving_lane_tree,
                d_lanes_dict=self.d_lanes_dict,
                tree_id_2_driving_lane_id=self.tree_id_2_driving_lane_id,
                sim_type=self.sim_type,
                router=self.router,
                veh_od=_veh_od,
            )
            if to_add_arg is not None:
                self.veh_od_and_steps.append((_veh_od, cur_step))
                self._veh_od_step_to_id[(_veh_od, cur_step)] = self._person_id
                self._id_to_veh_od_step[self._person_id] = (_veh_od, cur_step)
                (
                    _length,
                    _start_lane_id,
                    _start_lane_s,
                    _end_lane_id,
                    _end_lane_s,
                    _route_lane_ids,
                    _v_type,
                ) = to_add_arg
                _v_type = cast(Union[Literal["human"], Literal["auto"]], _v_type)
                self.ctx.person_manager.AddNewVehicle(
                    id=self._person_id,
                    length=_length,
                    start_lane_id=_start_lane_id,
                    start_lane_s=_start_lane_s,
                    end_lane_id=_end_lane_id,
                    end_lane_s=_end_lane_s,
                    route_lane_ids=_route_lane_ids,
                    dt=self.dt,
                    vehicle_type=_v_type,
                    sim_type=self.sim_type,
                )
                self._person_id += 1
            else:
                no_route_indexes.add(_idx)
        orig_veh_ods = [
            one for idx, one in enumerate(orig_veh_ods) if idx not in no_route_indexes
        ]
        tuple_veh_ods = [
            one for idx, one in enumerate(tuple_veh_ods) if idx not in no_route_indexes
        ]
        # 和有行人的人行道相交的车行道设置红灯
        junc_id2overlap_walking_lids = get_junc_id2overlap_walking_lids(
            walking_lane_tree=self.walking_lane_tree,
            w_lanes_dict=self.w_lanes_dict,
            tree_id_2_walking_lane_id=self.tree_id_2_walking_lane_id,
            ped_points=[Point(pos) for pos in ped_positions],
        )
        # 过滤掉没有行人的可通行区域
        junc_id_2_walking_poly, junc_id_2_ped_points = filter_has_pedestrian_polys(
            ped_positions, junc_id_2_walking_poly
        )
        # 2.模拟
        self.ctx.person_manager.Prepare(
            activate_pause=activate_pause, pause_height_threshold=pause_height_threshold
        )
        self.ctx.lane_manager.Prepare()
        self.ctx.junction_manger.Prepare(
            junc_id2overlap_walking_lids,
            junc_id_2_walking_poly,
            junc_id_2_ped_points,
            activate_traffic_light,
        )
        self.ctx.person_manager.Update(
            self.dt,
            activate_pause=activate_pause,
            pause_height_threshold=pause_height_threshold,
        )
        self.ctx.lane_manager.Update(self.dt)
        self.ctx.junction_manger.Update()
        # 3.删除结果中结束的车辆
        _to_delete_veh_od_and_steps: Set[
            Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], int]
        ] = set()
        for _finish_veh_id in self.ctx.person_manager.GetFinishedVehicleIds():
            _to_delete_veh_od_and_steps.add(self._id_to_veh_od_step[_finish_veh_id])
            self._finished_veh_ids.add(_finish_veh_id)
        assert len(orig_veh_ods) == len(tuple_veh_ods) == len(self.veh_od_and_steps)
        output_veh_ods: List[
            Tuple[Tuple[float, float, float], Tuple[float, float, float]]
        ] = []
        new_veh_od_and_steps: List[
            Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], int]
        ] = []
        for orig_od, tuple_od, od_and_step in zip(
            orig_veh_ods, tuple_veh_ods, self.veh_od_and_steps
        ):
            if od_and_step in _to_delete_veh_od_and_steps:
                # 已结束
                pass
            else:
                output_veh_ods.append(orig_od)
                new_veh_od_and_steps.append(od_and_step)
        self.veh_od_and_steps = new_veh_od_and_steps
        _to_output_person_ids = [
            self._veh_od_step_to_id[d] for d in new_veh_od_and_steps
        ]
        _all_veh_positions = self.ctx.person_manager.GetVehiclePositions()
        output_veh_positions = [
            _all_veh_positions[p_id] for p_id in _to_output_person_ids
        ]
        assert len(output_veh_ods) == len(output_veh_positions)
        logging.info(
            f"step:{self._step} (running|added|finished) vehicles: ({len(output_veh_ods)}|{len(_added_tuple_veh_ods)-len(no_route_indexes)}|{len(self._finished_veh_ids)})"
        )
        self._step += 1
        if extra_output:
            logging.debug("Using extra output!")
            _all_veh_directions = self.ctx.person_manager.GetVehicleDirections()
            output_veh_directions = [
                _all_veh_directions[p_id] for p_id in _to_output_person_ids
            ]
            return (
                output_veh_ods,
                output_veh_positions,
                output_veh_directions,
            )  # type:ignore
        return (output_veh_ods, output_veh_positions)

    def vehicle_out_distance(
            self, out_position_lists: List[Tuple[float, float, float]]
    ) -> List[Tuple[float, Tuple[float, float, float]]]:
        """
        返回所有车辆到出口的最近距离

        Args:
        - out_position_lists (List[Tuple[float,float,float]]): 当前正在运行的车辆的可能逃生终点.

        Returns:
        - out_distance_and_positions (List[Tuple[float,Tuple[float,float,float]]]): 所有车辆到达逃生点的距离和对应逃生点的坐标.
        """
        # 所有正在运行的车辆id
        all_veh_ids = [self._veh_od_step_to_id[d] for d in self.veh_od_and_steps]
        all_vehs = [self.ctx.person_manager.Get(p_id) for p_id in all_veh_ids]
        _veh_positions_dict = self.ctx.person_manager.GetLanePositions()
        all_veh_lane_positions = [_veh_positions_dict[p_id] for p_id in all_veh_ids]
        out_distance_and_positions: List[Tuple[float, Tuple[float, float, float]]] = []
        for lane_pos, veh in zip(all_veh_lane_positions, all_vehs):
            _res = cal_nearest_distance(
                driving_lane_tree=self.driving_lane_tree,
                d_lanes_dict=self.d_lanes_dict,
                tree_id_2_driving_lane_id=self.tree_id_2_driving_lane_id,
                sim_type=self.sim_type,
                router=self.router,
                out_position_lists=out_position_lists,
                vehicle_route_lane_ids=veh.routeLaneIDs(),
                start_lane_pos=lane_pos,
            )
            out_distance_and_positions.append(_res)
        return out_distance_and_positions


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    with open("../data/ys_map.pb", "rb") as f:
        pb = Map()
        pb.ParseFromString(f.read())
    engine = SimuletPy(pb, dt=1.0)

    ods = [((19.0, 54.0, 25.0), (71.0, 54.0, 25.0))]
    for _ in range(60):
        ods, poses = engine.next_one_step(
            orig_veh_ods=ods,
            ped_positions=[],
        )

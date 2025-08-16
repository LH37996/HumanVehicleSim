import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from pycityproto.city.map.v2.map_pb2 import Lane as pbLane

from ..contexttype import ITaskContext
from ..entitytype import ILane, IPerson, LaneType, LightState, pbLane


class Runtime:
    def __init__(
        self,
    ):
        self.in_vehicle_cnt = 0  # 本轮循环进入的车辆
        self.out_vehicle_cnt = 0  # 本轮循环离开的车辆
        self.cnt = 0  # 总车数


class Lane(ILane):
    def __init__(self, ctx: ITaskContext, pb: pbLane):
        self.ctx = ctx
        self._vehicles: Dict[IPerson, bool] = {}  # IPerson->bool, lane上的所有车
        self._remove_vehicles_buffers: List[IPerson] = []  # 待移除的车
        self._add_vehicles_buffers: List[IPerson] = []  # 待加入的车
        self._base = pb
        # 基础属性
        self.id = pb.id
        self.type = pb.type
        self.max_v = pb.max_speed
        self.in_road = pb.parent_id < 3_0000_0000
        self.in_junction = pb.parent_id >= 3_0000_0000
        self.lane_points: List[Tuple[float, float, float]] = [
            (n.x, n.y, n.z) for n in pb.center_line.nodes
        ]
        self.light_state = LightState.GREEN
        self.light_remaining_time = 0.0
        self.length = pb.length
        self._line_lengths: List[float] = [
            0.0 for _ in range(len(self.lane_points))
        ]  # 中心线折线点对应的的长度列表
        _s = 0.0
        for i, (cur_p, next_p) in enumerate(
            zip(self.lane_points[:-1], self.lane_points[1:])
        ):
            _s += math.hypot(next_p[0] - cur_p[0], next_p[1] - cur_p[1])
            self._line_lengths[i + 1] = _s
        self._line_directions: List[Tuple[float, float]] = (
            []
        )  # 中心线折线段每一段的方向（direction,pitch）
        for i, (cur_p, next_p) in enumerate(
            zip(self.lane_points[:-1], self.lane_points[1:])
        ):
            _direction = math.atan2(next_p[1] - cur_p[1], next_p[0] - cur_p[0])
            _pitch = math.atan2(
                next_p[2] - cur_p[2],
                math.hypot(next_p[0] - cur_p[0], next_p[1] - cur_p[1]),
            )
            self._line_directions.append((_direction, _pitch))
        # 运行时数据
        self.runtime = Runtime()
        self.snapshot = Runtime()

    def ID(self) -> int:
        return self._base.id

    def Type(self) -> LaneType:
        return self.type

    def InRoad(self) -> bool:
        return self.in_road

    def Length(self) -> float:
        return self.length

    def MaxV(self) -> float:
        return self.max_v

    def InJunction(self) -> bool:
        return self.in_junction

    def GetDirectionByS(self, s: float) -> Tuple[float, float]:
        s = np.clip(s, self._line_lengths[0], self._line_lengths[-1])
        for prev_s, cur_s, direcs in zip(
            self._line_lengths[:-1], self._line_lengths[1:], self._line_directions
        ):
            if prev_s <= s < cur_s:
                return direcs
        return self._line_directions[-1]

    def GetPositionByS(self, s: float) -> Tuple[float, float, float]:
        s = np.clip(s, self._line_lengths[0], self._line_lengths[-1])
        for prev_s, prev_p, cur_s, cur_p in zip(
            self._line_lengths[:-1],
            self.lane_points[:-1],
            self._line_lengths[1:],
            self.lane_points[1:],
        ):
            if prev_s <= s < cur_s:
                _delta_x, _delta_y, _delta_z = [
                    cur_p[_idx] - prev_p[_idx] for _idx in [0, 1, 2]
                ]
                _blend_x, _blend_y, _blend_z = [prev_p[_idx] for _idx in [0, 1, 2]]
                _ratio = (s - prev_s) / (cur_s - prev_s)
                return (
                    _blend_x + _ratio * _delta_x,
                    _blend_y + _ratio * _delta_y,
                    _blend_z + _ratio * _delta_z,
                )
        return self.lane_points[-1]

    def FirstVehicle(self) -> IPerson:
        # ATTENTION:在使用前要判断有没有车
        return min([_p for _p, _ in self._vehicles.items()], key=lambda x: x.S())

    def LastVehicle(self) -> IPerson:
        # ATTENTION:在使用前要判断有没有车
        return max([_p for _p, _ in self._vehicles.items()], key=lambda x: x.S())

    def Vehicles(self) -> List[IPerson]:
        return list(self._vehicles.keys())

    def AddVehicle(self, veh: IPerson) -> bool:
        self.runtime.in_vehicle_cnt += 1
        self._add_vehicles_buffers.append(veh)
        return True

    def RemoveVehicle(self, veh: IPerson) -> bool:
        self.runtime.out_vehicle_cnt += 1
        self._remove_vehicles_buffers.append(veh)
        return True

    def hasVehicle(
        self,
    ) -> bool:
        return len(self._vehicles) > 0

    def prepare(
        self,
    ):
        # 删除离开的车
        for _remove_veh in self._remove_vehicles_buffers:
            assert (
                _remove_veh in self._vehicles
            ), f"{_remove_veh.ID()} not in lane {self.id}!"
            del self._vehicles[_remove_veh]
        self._remove_vehicles_buffers = []
        # 添加进入的车
        for _add_veh in self._add_vehicles_buffers:
            assert (
                _add_veh not in self._vehicles
            ), f"{_add_veh.ID()} already in lane {self.id}!"
            self._vehicles[_add_veh] = True
        self._add_vehicles_buffers = []
        # 维护runtime
        self.snapshot = self.runtime
        self.runtime = Runtime()

    def update(self, dt: float):
        self.runtime.cnt = len(self._vehicles)
        self.light_remaining_time -= dt

    def getLightState(self) -> LightState:
        return self.light_state

    def setLightState(self, light: LightState):
        self.light_state = light
        return

    def basePB(self) -> pbLane:
        return self._base

    def getLightRemainingTime(self) -> float:
        return self.light_remaining_time

    def setLightRemainingTime(self, time: float):
        self.light_remaining_time = time
        return

    def uniquePredecessor(self) -> Union[int, None]:
        pres = self.basePB().predecessors
        for pre in pres:
            return pre.id
        return None

    def uniqueSuccessor(self) -> Union[int, None]:
        sucs = self.basePB().successors
        for suc in sucs:
            return suc.id
        return None

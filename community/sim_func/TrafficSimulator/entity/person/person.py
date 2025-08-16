from typing import List, Literal, Optional, Tuple, Union

import numpy as np

from ..contexttype import ITaskContext
from ..entitytype import (INVERSE_LANE_START_ID, ILane, IPerson, LightState,
                          PersonStatus)
from .const import *


class Runtime:
    def __init__(self, position: Tuple[float, float, float], lane: ILane, s: float):
        self.position = position
        self.lane = lane
        self.s = s
        self.v = 0.0
        self.direction = lane.GetDirectionByS(s) if lane else (0.0, 0.0)


class Env:
    def __init__(
        self,
        ahead_veh: Optional[IPerson] = None,
        distance: float = 1e99,
        ahead_lanes: Optional[List[Tuple[ILane, float]]] = None,
    ):
        self.vehicle = ahead_veh
        self.distance = distance
        self.ahead_lanes = ahead_lanes if ahead_lanes else []


class Action:
    def __init__(
        self,
    ):
        self.acc = 1e10

    def Update(self, acc: float):
        if acc < self.acc:
            self.acc = acc


class Person(IPerson):
    def __init__(
        self,
        ctx: ITaskContext,
        id: int,
        length: float,
        start_lane_id: int,
        start_lane_s: float,
        end_lane_id: int,
        end_lane_s: float,
        dt: float,
        route_lane_ids: List[int],
        seed: int = 0,
        vehicle_type: Union[Literal["human"], Literal["auto"]] = "human",
        sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
    ):
        self.ctx = ctx
        assert vehicle_type in {"human", "auto"}
        assert len(route_lane_ids) >= 1
        # 基础属性
        self.id = id
        self.length = length
        self.min_gap = MIN_GAP
        self.rng = rng = np.random.default_rng(seed)
        # idm参数初始化
        self.max_acc = rng.choice(MAX_ACC_VALUES, p=MAX_ACC_PDF_DICT[vehicle_type])
        self.brake_acc = rng.choice(
            BRAKE_ACC_VALUES, p=BRAKE_ACC_PDF_DICT[vehicle_type]
        )
        self.headway = rng.choice(HEADWAY_VALUES, p=HEADWAY_PDF_DICT[vehicle_type])
        if sim_type == "pedestrian":
            self.status = PersonStatus.RUNNING_PEDESTRIAN
            # 修正行人的参数
            self.max_acc = self.max_acc / 2
            self.brake_acc = self.brake_acc / 2
            if start_lane_id != route_lane_ids[0]:
                start_lane_id = start_lane_id + INVERSE_LANE_START_ID
                start_lane_s = (
                    ctx.LaneManager().Get(start_lane_id).Length() - start_lane_s
                )
            if end_lane_id != route_lane_ids[-1]:
                end_lane_id = end_lane_id + INVERSE_LANE_START_ID
                end_lane_s = ctx.LaneManager().Get(end_lane_id).Length() - end_lane_s
            self.max_speed = PEDESTRIAN_MAX_SPEED * (
                1 + 0.1 * np.clip(rng.normal(), -1, 1)
            )
        else:
            self.status = PersonStatus.RUNNING_VEHICLE
            self.max_speed = VEHICLE_MAX_SPEED * (
                1 + 0.1 * np.clip(rng.normal(), -1, 1)
            )
        # 设置起始点
        start_lane = ctx.LaneManager().Get(start_lane_id)
        start_pos = start_lane.GetPositionByS(start_lane_s)
        start_lane.AddVehicle(self)
        self.snapshot = Runtime(start_pos, start_lane, start_lane_s)
        self.runtime = Runtime(start_pos, start_lane, start_lane_s)
        self.route_lanes = [ctx.LaneManager().Get(lid) for lid in route_lane_ids]
        self.cur_lane_to_next_lane = {}
        for cur_lane, next_lane in zip(self.route_lanes[:-1], self.route_lanes[1:]):
            self.cur_lane_to_next_lane[cur_lane] = next_lane
        self.cur_lane_to_next_lane[self.route_lanes[-1]] = None
        self.start_pair = (start_lane_id, start_lane_s)
        self.end_pair = (end_lane_id, end_lane_s)
        self._time = -dt
        self.dt = dt

    def ID(self) -> int:
        return self.id

    def Length(self) -> float:
        return self.length

    def Status(self) -> PersonStatus:
        return self.status

    def LaneID(self) -> int:
        return self.snapshot.lane.ID()

    def S(self) -> float:
        return self.snapshot.s

    def XYZ(self) -> Tuple[float, float, float]:
        return self.snapshot.position

    def V(self) -> float:
        return self.snapshot.v

    def Direction(self) -> Tuple[float, float]:
        return self.snapshot.direction

    def prepare(self):
        self.snapshot = self.runtime
        self.runtime = Runtime(
            self.snapshot.position, self.snapshot.lane, self.snapshot.s
        )

    def get_env(
        self,
    ) -> Env:
        cur_lane = self.runtime.lane
        view_distance = max(
            self.runtime.v * VIEW_DIS_FACTOR,
            MIN_VIEW_DIS,
            cur_lane.Length() - self.runtime.s,
        )
        scan_dis = cur_lane.Length() - self.runtime.s
        ahead_vehs: List[Tuple[IPerson, float]] = []
        _ahead_lanes: List[Tuple[ILane, float]] = []
        while scan_dis <= view_distance:
            if not cur_lane:
                break
            else:
                _ahead_lanes.append((cur_lane, scan_dis))
                for veh in cur_lane.Vehicles():
                    if not veh.ID() == self.ID():
                        if veh.LaneID() == self.LaneID():
                            # 在同一车道
                            if veh.S() > self.S():
                                _ahead_dis = veh.S() - self.S() - veh.Length()
                                ahead_vehs.append((veh, _ahead_dis))
                        else:
                            _ahead_dis = scan_dis + veh.S() - veh.Length()
                            ahead_vehs.append((veh, _ahead_dis))
                scan_dis += cur_lane.Length()
            cur_lane = self.cur_lane_to_next_lane[cur_lane]
        if len(ahead_vehs) > 0:
            _min_veh, _min_dis = min(ahead_vehs, key=lambda x: x[1])
            return Env(_min_veh, _min_dis, _ahead_lanes)
        return Env(ahead_lanes=_ahead_lanes)

    def get_ped_env(
        self,
    ) -> Env:
        cur_lane = self.runtime.lane
        view_distance = max(
            self.runtime.v * VIEW_DIS_FACTOR,
            MIN_PEDESTRIAN_VIEW_DIS,
            cur_lane.Length() - self.runtime.s,
        )
        scan_dis = cur_lane.Length() - self.runtime.s
        ahead_vehs: List[Tuple[IPerson, float]] = []
        _ahead_lanes: List[Tuple[ILane, float]] = []
        while scan_dis <= view_distance:
            if not cur_lane:
                break
            else:
                _ahead_lanes.append((cur_lane, scan_dis))
                for veh in cur_lane.Vehicles():
                    if not veh.ID() == self.ID():
                        if veh.LaneID() == self.LaneID():
                            # 在同一车道
                            if veh.S() > self.S():
                                _ahead_dis = veh.S() - self.S() - veh.Length()
                                ahead_vehs.append((veh, _ahead_dis))
                        else:
                            _ahead_dis = scan_dis + veh.S() - veh.Length()
                            ahead_vehs.append((veh, _ahead_dis))
                scan_dis += cur_lane.Length()
            cur_lane = self.cur_lane_to_next_lane[cur_lane]
        if len(ahead_vehs) > 0:
            _min_veh, _min_dis = min(ahead_vehs, key=lambda x: x[1])
            return Env(_min_veh, _min_dis, _ahead_lanes)
        return Env(ahead_lanes=_ahead_lanes)

    def _follow_impl(
        self,
        self_v: float,
        target_v: float,
        ahead_v: float,
        ahead_distance: float,
        min_gap: float,
        headway: float,
    ) -> float:
        # 跟车模型
        if ahead_distance <= 0:
            acc = -1e10
        else:
            s_star = min_gap + max(
                0,
                self_v * headway
                + self_v
                * (self_v - ahead_v)
                / 2
                / (-self.brake_acc * self.max_acc) ** 0.5,
            )
            acc = self.max_acc * (
                1 - (self_v / target_v) ** IDM_THETA - (s_star / ahead_distance) ** 2
            )
        return np.clip(acc, self.brake_acc, self.max_acc)

    def _stop(
        self, distance: float, lane_max_v: float, min_gap: float
    ) -> float:  # 停车
        return self._follow_impl(
            self_v=self.V(),
            target_v=min(self.snapshot.lane.MaxV(), self.max_speed),
            ahead_v=0,
            ahead_distance=distance,
            min_gap=min_gap,
            headway=self.dt,
        )

    def policy_car_follow(self, env: Env):
        # 跟车策略
        ahead_v = env.vehicle.V() if env.vehicle is not None else 0.0
        acc = self._follow_impl(
            self_v=self.V(),
            target_v=min(self.snapshot.lane.MaxV(), self.max_speed),
            ahead_v=ahead_v,
            ahead_distance=env.distance,
            min_gap=self.min_gap,
            headway=self.headway,
        )
        return acc

    def policy_ped_follow(self, env: Env):
        # 行人加速度调整策略
        ahead_v = 0.0
        ahead_dis = 1e99  # 行人不看前方有没有人
        acc = self._follow_impl(
            self_v=self.V(),
            target_v=min(self.snapshot.lane.MaxV(), self.max_speed),
            ahead_v=ahead_v,
            ahead_distance=ahead_dis,
            min_gap=self.min_gap,
            headway=self.headway,
        )
        return acc

    def policy_lane(self, env: Env) -> float:
        # 路口策略
        acc = 1e10
        # 如果还没有完全进入当前车道且当前车道是红灯，那么别急着走（闯红灯了赶紧停）
        cur_lane = self.snapshot.lane
        if self.S() < cur_lane.Length():
            if self.snapshot.lane.getLightState() == LightState.RED:
                return self.brake_acc
        # 下一车道
        if len(env.ahead_lanes) == 0:
            return acc
        for env_lane, dis in env.ahead_lanes:
            # 假设要在路口停车，加速度是多少
            stop_acc = self._stop(dis, env_lane.MaxV(), self.min_gap + 2)
            if True or env_lane.InJunction():
                # 需要开始判断路口信控情况
                _light_state = env_lane.getLightState()
                if _light_state == LightState.RED:
                    # 红灯要刹车
                    self.action.Update(stop_acc)
                else:
                    # 绿灯或没灯，跳过
                    pass
        return acc

    def drive_straight_and_refresh_location(self, ds: float) -> bool:
        # 向前更新位置
        rt = self.runtime  # shallow copy
        lane, s = rt.lane, rt.s
        s += ds
        if s > lane.Length():
            while s > lane.Length():
                s -= lane.Length()
                lane = self.cur_lane_to_next_lane[lane]
                if not lane:
                    return True
        rt.lane = lane
        rt.s = s
        return False

    def refresh_runtime(self, ac: Action, dt: float) -> bool:
        self.dt = dt

        def _compute_v_and_dis(v: float, a: float, dt: float) -> Tuple[float, float]:
            dv = a * dt
            if v + dv < 0:
                return 0, v * v / 2 / -a
            else:
                return v + dv, (v + dv / 2) * dt

        v, d = _compute_v_and_dis(self.V(), ac.acc, dt)
        ds = d  # 纵向距离
        skip_to_end = self.drive_straight_and_refresh_location(ds)
        new_runtime = self.runtime
        # 更新xyz坐标
        xyz = new_runtime.lane.GetPositionByS(new_runtime.s)
        new_runtime.position = xyz
        # 更新车辆方向角
        direc = new_runtime.lane.GetDirectionByS(new_runtime.s)
        new_runtime.direction = direc
        # 更新runtime
        self.runtime = new_runtime
        # 更新车辆速度
        self.runtime.v = v
        return skip_to_end

    def maintain_vehicles_in_lane(
        self,
    ):
        # 维护lane上的车
        if self.snapshot.lane != self.runtime.lane:
            self.snapshot.lane.RemoveVehicle(self)
            self.runtime.lane.AddVehicle(self)

    def check_close_to_end_and_refresh_runtime(self, skip_to_end: bool):
        # 检查是否到达终点，更新person状态
        (end_lane_id, end_lane_s) = self.end_pair
        if skip_to_end or (
            self.snapshot.lane == self.runtime.lane  # 说明加入vehicle有效
            and self.runtime.lane.ID() == end_lane_id
            and end_lane_s - self.runtime.s <= CLOSE_TO_END
        ):
            # 到达终点
            self.runtime.lane.RemoveVehicle(self)
            self.status = PersonStatus.REACH_END

    def update(self, dt: float):
        if self.Status() == PersonStatus.REACH_END:
            return
        elif self.Status() == PersonStatus.RUNNING_VEHICLE:
            # 环境检测
            env = self.get_env()
            # 执行纵向决策（加速度）
            self.action = Action()
            self.action.Update(self.policy_car_follow(env))
            self.action.Update(self.policy_lane(env))
            # 根据加速度更新runtime
            skip_to_end = self.refresh_runtime(self.action, dt)
            self.maintain_vehicles_in_lane()
            # 检测是否抵达终点
            self.check_close_to_end_and_refresh_runtime(skip_to_end)
            self._time += dt
        elif self.Status() == PersonStatus.RUNNING_PEDESTRIAN:
            # 环境检测
            env = self.get_ped_env()
            # 执行纵向决策（加速度）
            self.action = Action()
            self.action.Update(self.policy_ped_follow(env))
            self.action.Update(self.policy_lane(env))
            # 根据加速度更新runtime
            skip_to_end = self.refresh_runtime(self.action, dt)
            self.maintain_vehicles_in_lane()
            # 检测是否抵达终点
            self.check_close_to_end_and_refresh_runtime(skip_to_end)
            self._time += dt

    def runningTime(self) -> float:
        return self._time

    def routeLaneIDs(self) -> List[int]:
        return [l.ID() for l in self.route_lanes]

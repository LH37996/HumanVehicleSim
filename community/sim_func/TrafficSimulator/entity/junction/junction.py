from collections import defaultdict
from typing import List, Literal, Optional, Union

from shapely.geometry import LineString, Point, Polygon

from ..contexttype import ITaskContext
from ..entitytype import (INVERSE_LANE_START_ID, IJunction, ILane, LaneType,
                          LightState, pbJunction)


class Junction(IJunction):
    def __init__(self, ctx: ITaskContext, pb: pbJunction):
        self.ctx = ctx
        self._base = pb
        self.id = pb.id
        self.lanes: List[ILane] = [ctx.LaneManager().Get(lid) for lid in pb.lane_ids]
        self.lanes_shapely: List[LineString] = [
            LineString([(n.x, n.y, n.z) for n in l.basePB().center_line.nodes])
            for l in self.lanes
        ]
        # 添加邻接的road lane
        self.road_and_junc_lanes: List[ILane] = [d for d in self.lanes]
        self.road_and_junc_lanes_shapely: List[LineString] = [
            d for d in self.lanes_shapely
        ]
        for l in list(self.lanes):
            pre = l.uniquePredecessor()
            if pre is not None:
                _road_l = ctx.LaneManager().Get(pre)
                self.road_and_junc_lanes.append(_road_l)
                self.road_and_junc_lanes_shapely.append(
                    LineString(
                        [(n.x, n.y, n.z) for n in _road_l.basePB().center_line.nodes]
                    )
                )
        self.walking_lane_id_2_overlap_lanes = defaultdict(
            list[ILane]
        )  # walking lane id->List[ILane]
        for lid in pb.lane_ids:
            l = ctx.LaneManager().Get(lid)
            if l.Type() != LaneType.LANE_TYPE_WALKING:
                continue
            else:
                for _o in l.basePB().overlaps:
                    _overlap_lane = ctx.LaneManager().Get(_o.other.lane_id)
                    if _overlap_lane.Type() == LaneType.LANE_TYPE_DRIVING:
                        self.walking_lane_id_2_overlap_lanes[lid].append(_overlap_lane)

    def prepare(
        self,
        has_pedestrian_lane_ids: List[int],
        ped_points: List[Point],
        sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
        activate_traffic_light: bool = False,
        restrict_poly: Optional[Polygon] = None,
    ):
        # 最小红灯持续时间
        MIN_RED_DURATION_TIME = 3.0
        if activate_traffic_light:
            if sim_type == "vehicle":
                # 车辆模拟
                # 先把所有lane设置成绿灯
                for l in self.road_and_junc_lanes:
                    if l.getLightRemainingTime() <= 0:
                        l.setLightState(LightState.GREEN)
                # 人行道上有人，则overlap车道设红灯
                _has_pedestrian_lids_set = set(has_pedestrian_lane_ids)
                _red_lids_set = set()
                for lid, _overlap_lanes in self.walking_lane_id_2_overlap_lanes.items():
                    if lid in _has_pedestrian_lids_set:
                        for _lane in _overlap_lanes:
                            _red_lids_set.add(_lane.ID())
                            _lane.setLightState(LightState.RED)
                            _lane.setLightRemainingTime(MIN_RED_DURATION_TIME)
                # 和当前可通行区域有交集的车道设红灯
                if restrict_poly:
                    for l, l_shapely in zip(
                        self.road_and_junc_lanes, self.road_and_junc_lanes_shapely
                    ):
                        if l_shapely.intersects(restrict_poly) or l_shapely.within(
                            restrict_poly
                        ):
                            l.setLightState(LightState.RED)
                            l.setLightRemainingTime(MIN_RED_DURATION_TIME)
                # 和附近行人距离较近的情况下设红灯
                PEDESTRIAN_RADIUS = 2.5  # m
                for ped_p in ped_points:
                    ped_poly = ped_p.buffer(PEDESTRIAN_RADIUS)
                    for l, l_shapely in zip(
                        self.road_and_junc_lanes, self.road_and_junc_lanes_shapely
                    ):
                        if l_shapely.intersects(ped_poly) or l_shapely.within(ped_poly):
                            l.setLightState(LightState.RED)
                            l.setLightRemainingTime(MIN_RED_DURATION_TIME)
            else:
                # 行人模拟
                available_poly = restrict_poly
                # 先把所有lane设置成绿灯
                for l in self.road_and_junc_lanes:
                    if l.getLightRemainingTime() <= 0:
                        l.setLightState(LightState.GREEN)
                        # 反向道路
                        self.ctx.LaneManager().Get(
                            l.ID() + INVERSE_LANE_START_ID
                        ).setLightState(LightState.GREEN)
                for l, l_shapely in zip(self.lanes, self.lanes_shapely):
                    # 行人此时并不走在可通过区上，赶紧设置信控让行人停下
                    if not l_shapely.intersects(
                        available_poly
                    ) and not l_shapely.within(available_poly):
                        l.setLightState(LightState.RED)
                        # 反向道路
                        self.ctx.LaneManager().Get(
                            l.ID() + INVERSE_LANE_START_ID
                        ).setLightState(LightState.RED)
                        l.setLightRemainingTime(MIN_RED_DURATION_TIME)
        else:
            for l in self.road_and_junc_lanes:
                l.setLightState(LightState.GREEN)

    def ID(self) -> int:
        return self.id

    def update(self):
        return

    def basePB(self) -> pbJunction:
        return self._base

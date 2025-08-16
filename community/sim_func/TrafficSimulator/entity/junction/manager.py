from typing import Dict, List, Literal, Optional, Union

from mosstool.type import Map
from shapely.geometry import Point, Polygon

from ...entity.entitytype import IJunction

from ..contexttype import ITaskContext
from ..managertype import IJunctionManager
from .junction import Junction


class JunctionManager(IJunctionManager):
    def __init__(
        self,
        ctx: ITaskContext,
        m: Map,
        sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
    ):
        self.ctx = ctx
        self._data: Dict[int, IJunction] = {}
        self.sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = sim_type
        for j in m.junctions:
            self._data[j.id] = Junction(ctx, j)

    def Prepare(
        self,
        junc_id2overlap_walking_lids: Dict[int, List[int]],
        junc_id_2_walking_poly: Optional[Dict[int, Polygon]] = None,
        junc_id_2_ped_points: Optional[Dict[int, List[Point]]] = None,
        activate_traffic_light: bool = False,
    ):
        _poly_dict = junc_id_2_walking_poly if junc_id_2_walking_poly else {}
        _points_dict = junc_id_2_ped_points if junc_id_2_ped_points else {}
        for junc_id, j in self._data.items():
            _has_ped_lane_ids = junc_id2overlap_walking_lids.get(junc_id, [])
            _ped_points = _points_dict.get(junc_id, [])
            _restrict_poly = _poly_dict.get(junc_id, None)
            j.prepare(
                _has_ped_lane_ids,
                _ped_points,
                self.sim_type,
                activate_traffic_light,
                _restrict_poly,
            )

    def Update(self):
        for _, j in self._data.items():
            j.update()

    def Get(self, id: int) -> IJunction:
        return self._data[id]

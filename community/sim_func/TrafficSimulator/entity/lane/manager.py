from typing import Dict

from mosstool.type import Map
from mosstool.util.format_converter import dict2pb, pb2dict

from ..entitytype import ILane

from ..contexttype import ITaskContext
from ..entitytype import INVERSE_LANE_START_ID, pbLane
from ..managertype import ILaneManager
from .lane import Lane


class LaneManager(ILaneManager):
    def __init__(self, ctx: ITaskContext, m: Map):
        self.ctx = ctx
        self._data: Dict[int, ILane] = {}
        for l in m.lanes:
            self._data[l.id] = Lane(ctx, l)
            reverse_l_dict = pb2dict(l)
            reverse_l_dict["center_line"]["nodes"].reverse()
            self._data[l.id + INVERSE_LANE_START_ID] = Lane(
                ctx, dict2pb(reverse_l_dict, pbLane())
            )  # 反向lane

    def Prepare(self):
        for _, l in self._data.items():
            l.prepare()

    def Update(self, dt: float):
        for _, l in self._data.items():
            l.update(dt)

    def Get(self, id: int) -> ILane:
        return self._data[id]

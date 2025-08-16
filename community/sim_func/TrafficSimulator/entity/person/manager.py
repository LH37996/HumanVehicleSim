from typing import Dict, List, Literal, Optional, Tuple, Union

from ..contexttype import ITaskContext
from ..entitytype import IPerson, PersonStatus
from ..managertype import IPersonManager
from .person import Person


class PersonManager(IPersonManager):
    def __init__(self, ctx: ITaskContext):
        self.ctx = ctx
        self._data: Dict[int, IPerson] = {}

    def Prepare(
        self,
        pause_height_threshold: Optional[float] = None,
        activate_pause: bool = False,
    ):
        for _, p in self._data.items():
            if activate_pause:
                assert pause_height_threshold is not None
                if p.runningTime() <= 0 or p.XYZ()[-1] >= pause_height_threshold:
                    p.prepare()
                else:
                    pass
            else:
                p.prepare()
        to_delete_vehs = [
            pid for pid, p in self._data.items() if p.Status() == PersonStatus.REACH_END
        ]
        # 已经结束的车辆经由此处删除
        for pid in to_delete_vehs:
            del self._data[pid]

    def Update(
        self,
        dt: float,
        pause_height_threshold: Optional[float] = None,
        activate_pause: bool = False,
    ):
        for _, p in self._data.items():
            if activate_pause:
                assert pause_height_threshold is not None
                if p.runningTime() <= 0 or p.XYZ()[-1] >= pause_height_threshold:
                    p.update(dt)
                else:
                    pass
            else:
                p.update(dt)

    def Get(self, id: int) -> IPerson:
        return self._data[id]

    def GetFinishedVehicleIds(self) -> List[int]:
        return [
            pid for pid, p in self._data.items() if p.Status() == PersonStatus.REACH_END
        ]

    def GetLanePositions(self) -> Dict[int,Tuple[int,float]]:
        return {p_id: (p.LaneID(),p.S()) for p_id, p in self._data.items()}

    def GetVehiclePositions(self) -> Dict[int, Tuple[float, float, float]]:
        return {p_id: p.XYZ() for p_id, p in self._data.items()}

    def AddNewVehicle(
        self,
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
        self._data[id] = Person(
            ctx=self.ctx,
            id=id,
            length=length,
            start_lane_id=start_lane_id,
            start_lane_s=start_lane_s,
            end_lane_id=end_lane_id,
            end_lane_s=end_lane_s,
            dt=dt,
            route_lane_ids=route_lane_ids,
            seed=seed,
            vehicle_type=vehicle_type,
            sim_type=sim_type,
        )
        return

    def GetVehicleDirections(self) -> Dict[int, Tuple[float, float]]:
        return {p_id: p.Direction() for p_id, p in self._data.items()}

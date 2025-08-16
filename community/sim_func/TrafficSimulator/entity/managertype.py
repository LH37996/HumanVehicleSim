from abc import abstractmethod
from typing import Dict, List, Literal, Optional, Tuple, Union

from shapely.geometry import Point, Polygon

from .entitytype import IJunction, ILane, IPerson


# 接口函数与golang版本设置为同名
class ILaneManager:
    @abstractmethod
    def Prepare(
        self,
    ):
        """prepare阶段"""
        pass

    @abstractmethod
    def Update(self, dt: float):
        """update阶段"""
        pass

    @abstractmethod
    def Get(self, id: int) -> ILane:
        pass


class IJunctionManager:
    @abstractmethod
    def Prepare(
        self,
        junc_id2overlap_walking_lids: Dict[int, List[int]],
        junc_id_2_walking_poly: Optional[Dict[int, Polygon]] = None,
        junc_id_2_ped_points: Optional[Dict[int, List[Point]]] = None,
        activate_traffic_light: bool = False,
    ):
        """prepare阶段"""
        pass

    @abstractmethod
    def Update(
        self,
    ):
        """update阶段"""
        pass

    @abstractmethod
    def Get(self, id: int) -> IJunction:
        pass


class IPersonManager:
    @abstractmethod
    def Prepare(
        self,
        pause_height_threshold: Optional[float] = None,
        activate_pause: bool = False,
    ):
        """prepare阶段"""
        pass

    @abstractmethod
    def Update(
        self,
        dt: float,
        pause_height_threshold: Optional[float] = None,
        activate_pause: bool = False,
    ):
        """update阶段"""
        pass

    @abstractmethod
    def Get(self, id: int) -> IPerson:
        pass

    @abstractmethod
    def GetFinishedVehicleIds(
        self,
    ) -> List[int]:
        pass

    @abstractmethod
    def GetVehiclePositions(
        self,
    ) -> Dict[int, Tuple[float, float, float]]:
        pass

    @abstractmethod
    def GetLanePositions(
        self,
    ) -> Dict[int, Tuple[int, float]]:
        pass

    @abstractmethod
    def GetVehicleDirections(
        self,
    ) -> Dict[int, Tuple[float, float]]:
        pass

    @abstractmethod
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
        pass

from abc import abstractmethod
from enum import Enum
from typing import List, Literal, Optional, Tuple, Union

from pycityproto.city.map.v2.map_pb2 import Junction as pbJunction
from pycityproto.city.map.v2.map_pb2 import Lane as pbLane
from pycityproto.city.map.v2.map_pb2 import LaneType
from shapely.geometry import Point, Polygon

INVERSE_LANE_START_ID = 1_0000_0000


class PersonStatus(Enum):
    RUNNING_VEHICLE = 0
    RUNNING_PEDESTRIAN = 1
    REACH_END = 2


class IPerson:
    @abstractmethod
    def ID(self) -> int:
        pass

    @abstractmethod
    def Length(self) -> float:
        pass

    @abstractmethod
    def Status(self) -> PersonStatus:
        pass

    @abstractmethod
    def LaneID(self) -> int:
        pass

    @abstractmethod
    def S(self) -> float:
        pass

    @abstractmethod
    def XYZ(self) -> Tuple[float, float, float]:
        """位置坐标"""
        pass

    @abstractmethod
    def V(self) -> float:
        """速度"""
        pass

    @abstractmethod
    def Direction(self) -> Tuple[float, float]:
        """获取人的方向（弧度，逆时针，0为正东）"""
        pass

    @abstractmethod
    def prepare(
        self,
    ):
        pass

    @abstractmethod
    def update(self, dt: float):
        pass

    @abstractmethod
    def runningTime(self) -> float:
        pass

    @abstractmethod
    def routeLaneIDs(self) -> List[int]:
        pass


class LightState(Enum):
    RED = 0
    GREEN = 1


class ILane:
    @abstractmethod
    def ID(self) -> int:
        pass

    @abstractmethod
    def Type(self) -> LaneType:
        pass

    @abstractmethod
    def InRoad(self) -> bool:
        pass

    @abstractmethod
    def Length(self) -> float:
        pass

    @abstractmethod
    def MaxV(self) -> float:
        pass

    @abstractmethod
    def InJunction(self) -> bool:
        pass

    @abstractmethod
    def GetDirectionByS(self, s: float) -> Tuple[float, float]:
        """
        Direction float64 // 水平方向（数值范围-pi~pi），与Yaw有差别，Yaw顺时针为正，而Direction逆时针为正
        Pitch     float64 // 俯仰方向（数值范围-pi/2~pi/2）
        """
        pass

    @abstractmethod
    def GetPositionByS(self, s: float) -> Tuple[float, float, float]:
        """"""
        pass

    @abstractmethod
    def FirstVehicle(self) -> IPerson:
        pass

    @abstractmethod
    def LastVehicle(self) -> IPerson:
        pass

    @abstractmethod
    def Vehicles(self) -> List[IPerson]:
        pass

    @abstractmethod
    def AddVehicle(self, veh: IPerson) -> bool:
        pass

    @abstractmethod
    def RemoveVehicle(self, veh: IPerson) -> bool:
        pass

    @abstractmethod
    def hasVehicle(
        self,
    ) -> bool:
        pass

    @abstractmethod
    def prepare(
        self,
    ):
        pass

    @abstractmethod
    def update(self, dt: float):
        pass

    @abstractmethod
    def getLightState(
        self,
    ) -> LightState:
        pass

    @abstractmethod
    def setLightState(self, light: LightState):
        pass

    @abstractmethod
    def getLightRemainingTime(
        self,
    ) -> float:
        pass

    @abstractmethod
    def setLightRemainingTime(self, time: float):
        pass

    @abstractmethod
    def uniqueSuccessor(self) -> Union[int, None]:
        pass

    @abstractmethod
    def uniquePredecessor(self) -> Union[int, None]:
        pass

    @abstractmethod
    def basePB(self) -> pbLane:
        pass


class IJunction:
    @abstractmethod
    def ID(self) -> int:
        pass

    @abstractmethod
    def prepare(
        self,
        has_pedestrian_lane_ids: List[int],
        ped_points: List[Point],
        sim_type: Union[Literal["vehicle"], Literal["pedestrian"]] = "vehicle",
        activate_traffic_light: bool = False,
        restrict_poly: Optional[Polygon] = None,
    ):
        """
        将信控写入lane
        """
        pass

    @abstractmethod
    def update(
        self,
    ):
        pass

    @abstractmethod
    def basePB(self) -> pbJunction:
        pass

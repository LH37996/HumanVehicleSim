from typing import Literal, Union

from mosstool.type import Map

from .contexttype import ITaskContext
from .junction.manager import JunctionManager
from .lane.manager import LaneManager
from .person.manager import PersonManager


class Context(ITaskContext):
    def __init__(
        self, m: Map, sim_type: Union[Literal["vehicle"], Literal["pedestrian"]]
    ):
        self.lane_manager = LaneManager(self, m)
        self.junction_manger = JunctionManager(self, m, sim_type)
        self.person_manager = PersonManager(self)

    def PersonManager(self):
        return self.person_manager

    def LaneManager(self):
        return self.lane_manager

    def JunctionManager(self):
        return self.junction_manger

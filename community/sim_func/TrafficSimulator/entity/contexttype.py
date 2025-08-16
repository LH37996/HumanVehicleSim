from abc import abstractmethod

from .managertype import IJunctionManager, ILaneManager, IPersonManager


class ITaskContext:
    @abstractmethod
    def LaneManager(self) -> ILaneManager:
        pass

    @abstractmethod
    def JunctionManager(self) -> IJunctionManager:
        pass

    @abstractmethod
    def PersonManager(self) -> IPersonManager:
        pass

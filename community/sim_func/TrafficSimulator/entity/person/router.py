from typing import List, Tuple

import networkx as nx
import pycityproto.city.map.v2.map_pb2 as mapv2
from igraph import Graph
from mosstool.type import Map

LANE_END_OFFSET = 1_0000_0000


class Router:
    def __init__(self, m: Map):
        self.lanes_dict = {i.id: i for i in m.lanes}
        # # road 导航
        # ## 用2i和2i+1分别表示道路i的起点和终点
        # edges = [(2 * i, 2 * i + 1) for i in range(len(m.roads))]
        # _rid2index = {r.id: i for i, r in enumerate(m.roads)}
        # _lanes_dict = {i.id: i for i in m.lanes}
        # for r in m.roads:
        #     s = set()
        #     for lid in r.lane_ids:
        #         l = _lanes_dict[lid]
        #         if l.type == mapv2.LANE_TYPE_DRIVING:
        #             for suc in l.successors:
        #                 ll = _lanes_dict[suc.id]
        #                 for suc in ll.successors:
        #                     lll = _lanes_dict[suc.id]
        #                     _p_index = _rid2index.get(lll.parent_id, None)
        #                     if _p_index is not None:
        #                         s.add(_p_index)
        #     edges += ((2 * _rid2index[r.id] + 1, 2 * i) for i in s)
        # length = [_lanes_dict[r.lane_ids[0]].length for r in m.roads] + [0] * (
        #     len(edges) - len(m.roads)
        # )
        # self.G = Graph(edges, directed=True)
        # self.G.es["length"] = length
        # self.id2index = _rid2index
        # self.index2id = [r.id for r in m.roads]
        # lane 导航
        ## 单向lane图
        self.diLaneG = diLaneG = nx.DiGraph()
        for l in m.lanes:
            if l.type != mapv2.LANE_TYPE_DRIVING:
                continue
            for suc in l.successors:
                # l起始节点 -> suc起始节点
                diLaneG.add_edge(l.id, suc.id, weight=l.length)
        ## 双向lane图
        self.laneG = laneG = nx.DiGraph()
        for l in m.lanes:
            if l.type != mapv2.LANE_TYPE_DRIVING:
                continue
            for suc in l.successors:
                # 开始node id = 2*lane.id, 结束node id = 2*lane.id + 1
                laneG.add_edge(2 * l.id, 2 * l.id + 1, weight=l.length)
                # l的结尾和suc的起始连接
                laneG.add_edge(2 * l.id + 1, 2 * suc.id, weight=0.0)

    # def get_route(self, start_road: int, end_road: int) -> List[int]:
    #     """
    #     Get the route from `start_road` to `end_road` in the form of a list of road ids
    #     """
    #     if start_road == end_road:
    #         return [start_road]
    #     path = self.G.get_shortest_paths(
    #         self.id2index[start_road] * 2 + 1,
    #         self.id2index[end_road] * 2,
    #         weights="length",
    #         output="vpath",
    #     )[0]
    #     if not path:
    #         return []
    #     path = [path[0] // 2] + [i // 2 for i in path[1::2]]
    #     if not sum(self.G.es[i]["length"] for i in path) < 1e999:
    #         return []
    #     return [self.index2id[i] for i in path]

    def get_lane_route(
        self, start_lane: int, end_lane: int, route_type: str = "walk"
    ) -> List[int]:
        if route_type == "walk":
            try:
                res, _added_l = [], set()
                for l in list(
                    nx.shortest_path(
                        self.laneG, source=2 * start_lane, target=2 * end_lane + 1
                    )
                ):
                    l_id = l // 2
                    if l_id not in _added_l:
                        _added_l.add(l_id)
                        res.append(l_id)
                    else:
                        pass
                return res
            except:
                pass
        else:
            try:
                res = list(
                    nx.shortest_path(self.diLaneG, source=start_lane, target=end_lane)
                )
                return res
            except:
                pass
        return []

    def get_lane_costs(self, lane_ids: List[int]) -> List[float]:
        return [self.lanes_dict[lid].length for lid in lane_ids]

    # def set_road_cost(self, road_id: int, cost: float):
    #     self.G.es[self.id2index[road_id]]["length"] = cost

    # def set_road_costs(self, road_costs: List[Tuple[int, float]]):
    #     for i, c in road_costs:
    #         self.G.es[self.id2index[i]]["length"] = c

    # def get_road_costs(self, roads: List[int]) -> List[float]:
    #     return [self.G.es[self.id2index[i]]["length"] for i in roads]

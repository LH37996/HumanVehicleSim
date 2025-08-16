# 用于将地图数据导出为UE Z坐标校准的GeoJSON文件
from copy import deepcopy

import geojson
from utils.map.vis import VisMap

from mosstool.type import Map

MAP_PB_PATH = "data/hk_map.pb"
GEOJSON_FILE = "data/hk_map_for_ue.geojson"


def main():
    with open(MAP_PB_PATH, "rb") as f:
        m = Map()
        m.ParseFromString(f.read())
    lanes_dict = {i.id: i for i in m.lanes}
    vis = VisMap(m)
    new_features = []
    for _, feature in vis.lane_features.items():
        l = lanes_dict[feature["id"]]
        new_fc = deepcopy(feature)
        new_fc["geometry"]["coordinates"] = [
            tuple([n.x, n.y, n.z]) for n in l.center_line.nodes
        ]
        new_features.append(new_fc)
    fc = geojson.FeatureCollection(new_features)
    with open(GEOJSON_FILE, "w") as f:
        geojson.dump(fc, f, indent=2)


if __name__ == "__main__":
    main()

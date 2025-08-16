# 将UE校准后的GeoJSON文件导入MongoDB中
import json

from pycityproto.city.geo.v2.geo_pb2 import XYPosition
from pycityproto.city.map.v2.map_pb2 import Polyline

from mosstool.type import Map

# 原地图存储路径
ORIGINAL_MAP_PATH = "data/ys_map_modified_for_ue.pb"
# UE校准后的GeoJSON文件路径(可拆分为多个GeoJSON进行校准)
FIXED_GEOJSON_FILE_PATHS = ["data/ys_map_modified_for_ue.geojson"]
# 输出路径
OUTPUT_MAP_PATH = "data/ys_map_modified.pb"


def main():
    with open(ORIGINAL_MAP_PATH, "rb") as f:
        m = Map()
        m.ParseFromString(f.read())
    lane_map = {lane.id: lane for lane in m.lanes}
    features = []
    for file in FIXED_GEOJSON_FILE_PATHS:
        with open(file, "r") as f:
            calz = json.load(f)
            features += calz["features"]
    feature_ids = set()
    for one in features:
        id = one["id"]
        if id in feature_ids:
            raise ValueError(f"ID重复: {id}")
        feature_ids.add(id)
    for one in features:
        id = one["id"]
        target_lane = lane_map[id]
        coordinates = one["geometry"]["coordinates"]
        nodes = []
        for x, y, z in coordinates:
            nodes.append(XYPosition(x=x, y=y, z=z))
        target_lane.center_line.CopyFrom(Polyline(nodes=nodes))
    m.ClearField("lanes")
    m.lanes.extend(lane_map.values())
    with open(OUTPUT_MAP_PATH, "wb") as f:
        f.write(m.SerializeToString())


if __name__ == "__main__":
    main()

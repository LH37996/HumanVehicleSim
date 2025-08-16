from community.sim_func.ys_a_star import load_data
from community.sim_func.TrafficSimulator.simulet import SimuletPy

import numpy as np
import pandas as pd
from enum import Enum
import logging
from mosstool.type import Map
import json


class Algo(Enum):
    SOCIAL_FORCE = 1
    CITY_SIMULATOR = 2
    CITY_SIMULATOR_PED = 3
    CITY_SIMULATOR_CAR = 4


class ReportData:
    drainage_measures = ""
    rain_level = ""
    max_flood_speed = 0
    max_surface_runoff_range = 0
    max_surface_runoff_speed = 0
    weather_index = 0
    water_level = 0
    average_escape_time = 0
    max_water_height = 0
    trapped_car = 0
    trapped_ped = 0

    def set_drainage_measures(self, waterpump_alarm, sandbag, waterline_alarm):
        if waterpump_alarm:
            self.drainage_measures = "水泵部署"
        elif sandbag:
            self.drainage_measures = "沙袋部署"
        elif waterline_alarm:
            self.drainage_measures = "水位报警"
        else:
            self.drainage_measures = "无措施"

    def set_rain_level(self, rain_level):
        if rain_level == 1:
            self.rain_level = "一级"
        elif rain_level == 2:
            self.rain_level = "二级"
        elif rain_level == 3:
            self.rain_level = "三级"
        else:
            raise ValueError("rain_level must be 1 or 2 or 3")

    def set_max_flood_speed(self, max_flood_speed):
        self.max_flood_speed = max_flood_speed

    def set_max_surface_runoff_range(self, max_surface_runoff_range):
        self.max_surface_runoff_range = max_surface_runoff_range

    def set_max_surface_runoff_speed(self, max_surface_runoff_speed):
        self.max_surface_runoff_speed = max_surface_runoff_speed

    def set_weather_index(self, weather_index):
        self.weather_index = weather_index

    def set_water_level(self, water_level):
        self.water_level = water_level

    def set_average_escape_time(self, average_escape_time):
        self.average_escape_time = average_escape_time

    def set_max_water_height(self, max_water_height):
        self.max_water_height = max_water_height

    def set_trapped_car(self, trapped_car):
        self.trapped_car = trapped_car

    def set_trapped_ped(self, trapped_ped):
        self.trapped_ped = trapped_ped

    def save_report_as_json(self, json_file_path):
        report_data_dict = {
            "drainage_measures": self.drainage_measures,
            "rain_level": self.rain_level,
            "max_flood_speed": self.max_flood_speed,
            "max_surface_runoff_range": self.max_surface_runoff_range,
            "max_surface_runoff_speed": self.max_surface_runoff_speed,
            "weather_index": self.weather_index,
            "water_level": self.water_level,
            "average_escape_time": self.average_escape_time,
            "max_water_height": self.max_water_height / 100.0,
            "trapped_car": self.trapped_car,
            "trapped_ped": self.trapped_ped,
        }
        try:
            with open(json_file_path, 'w', encoding='utf-8') as json_file:
                # 将字典写入 JSON 文件，确保中文不转义，并设置缩进格式化
                json.dump(report_data_dict, json_file, ensure_ascii=False, indent=4)
            print(f"report已成功保存为json文件: {json_file_path}")
        except Exception as e:
            print(f"保存json文件失败: {e}")

# 全局变量
community = "hk"  # "ys"/"hk"/"xy", 若再扩展，必须是两个字符
flood = False  # 设置是洪水场景还是常态场景
sim_len = 0 * (60 * 60) + 10 * 60 + 0  # 以秒为单位

debug_han = True
escape_time = {}
average_escape_time = []
if community == "ys":
    z_ground = 25.0
    z_basement = 19.0
elif community == "hk":
    z_ground = 35.94
    z_basement = 29.94
elif community == "xy":
    z_ground = 35.04
    z_basement = 31.3
else:
    raise ValueError("Community must be either ys or hk or xy")
if community == "ys":
    ramp_out_positions = [
        (260.689, 174.313, z_ground),
        (213.562, 19.002, z_ground),
        (175.652, 13.282, z_ground),
        (5.545, 52.977, z_ground)
    ]
elif community == "hk":
    ramp_out_positions = [
        (38.05, 239.46, z_ground),
        (314.61, 254.04, z_ground),
        (307.62, 209.0, z_ground),
        (436.55, 262.37, z_ground)
    ]
elif community == "xy":
    ramp_out_positions = [
        (222.37999999999988, 221.3800000000001, z_ground),
        (39.789999999999964, 177.55999999999995, z_ground)
    ]
else:
    raise ValueError("Community must be either ys or hk or xy")
car_max_speed = 3.0
demo = False
demo_ped_route = False
demo_simulation_speed = False
demo_flood_sim_speed = False
demo_car = False
simulation_speed = 30
current_state_ground = np.empty((0, 6))
current_state_basement = np.empty((0, 6))
state_info_ground = []
state_info_basement = []
latter_destinations_ground = []
latter_destinations_basement = []
s1 = None
s2 = None

report_data = ReportData()

# 城市模拟器算法相关变量
algo = Algo.CITY_SIMULATOR
ped_ods = []
ped_poses = []
peds_arrived = {}
od_info_ped = []
current_algo = {}  # 位置数据的算法来源，按照ID查询
car_ods = []
car_poses = []
cars_arrived = {}
od_info_car = []
parking_pool = []
ped_direcs = []
car_direcs = []
has_changed_between_basement_and_ground = {}
if community == "ys":
    ped_map_file_path = "community/sim_func/data/ys_map_ped.pb"
    car_map_file_path = "community/sim_func/data/ys_map_modified.pb"
elif community == "hk":
    ped_map_file_path = "community/sim_func/data/hk/hk_map_ped.pb"
    car_map_file_path = "community/sim_func/data/hk/hk_map.pb"
elif community == "xy":
    ped_map_file_path = "community/sim_func/data/xy/xy_map_fine_tuned.pb"
    car_map_file_path = "community/sim_func/data/xy/xy_map_fine_tuned.pb"
else:
    raise ValueError("Community must be either ys or hk or xy")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
with open(car_map_file_path, "rb") as f:
    pb = Map()
    pb.ParseFromString(f.read())
with open(ped_map_file_path, "rb") as f:
    pb_ped = Map()
    pb_ped.ParseFromString(f.read())
engine_car = SimuletPy(pb, dt=0.05)
# engine_ped = SimuletPy(pb, dt=1.0, sim_type="pedestrian")
if community == "ys":
    engine_ped = SimuletPy(pb_ped, dt=0.05)
else:
    engine_ped = SimuletPy(pb_ped, dt=0.05, sim_type="pedestrian")
# 用于城市模拟器算法可视化
pb_lanes_dict = {i.id: i for i in pb.lanes}
lanes_in_range = {
    l.id: {"xys": [[one.x, one.y] for one in l.center_line.nodes]}
    for _, l in pb_lanes_dict.items()
}
LANES = [np.array(l["xys"]) for _, l in lanes_in_range.items()]

pb_ped_lanes_dict = {i.id: i for i in pb_ped.lanes}
lanes_in_range_ped = {
    l.id: {"xys": [[one.x, one.y] for one in l.center_line.nodes]}
    for _, l in pb_ped_lanes_dict.items()
}
LANES_PED = [np.array(l["xys"]) for _, l in lanes_in_range_ped.items()]


# 文件路径
if community == "ys":
    lanes_json_path = (
        "community/sim_func/data/basement/lanes_new.json"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/basement/lanes_new.json"
    )
    parking_spaces_csv_path = (
        "community/sim_func/data/basement/parking_spaces.csv"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/basement/parking_spaces.csv"
        )
    )
    parking_spaces_df = pd.read_csv(parking_spaces_csv_path)
    intention_list_csv_path = (
        "community/sim_func/data/intention_list_new.csv"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/intention_list_new.csv"
    )
    intention_list_df = pd.read_csv(
        intention_list_csv_path
    )
    ys_dest_file_path = (
        "community/sim_func/data/ys_dest_new.csv"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/ys_dest_new.csv"
    )
    basement_dest_file_path = (
        "community/sim_func/data/basement/basement_dest_new.csv"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/basement/basement_dest_new.csv"
        )
    )
    ys_dest_df = pd.read_csv(basement_dest_file_path)
    # Load data
    G_ground, points_df_ground = (
        load_data(
            "community/sim_func/data/ys_graph.gpickle",
            ys_dest_file_path,
        )
        if debug_han
        else load_data(
            "/root/water_sim/community/community/sim_func/data/ys_graph.gpickle",
            ys_dest_file_path,
        )
    )
    basement_peds_df = (
        pd.read_csv(
            "community/sim_func/data/basement/basement_peds.csv"
        )
        if debug_han
        else pd.read_csv(
            "/root/water_sim/community/community/sim_func/data/basement/basement_peds.csv"
        )
    )
    water_sample_json_path = (
        "community/sim_func/data/water_sample.json"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/water_sample.json"
    )
    sampled_points_file_path = (
        "community/sim_func/data/sampled_points.json"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/sampled_points.json"
        )
    )
    sampled_points_light_file_path = (
        "community/sim_func/data/sampled_points_light.json"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/sampled_points_light.json"
        )
    )

elif community == "hk":
    lanes_json_path = (
        "community/sim_func/data/hk/basement/hk_lanes.json"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/hk/basement/hk_lanes.json"
    )
    parking_spaces_csv_path = (
        "community/sim_func/data/hk/basement/hk_parking_spaces_extended.csv"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/hk/basement/hk_parking_spaces_extended.csv"
        )
    )
    parking_spaces_df = pd.read_csv(parking_spaces_csv_path)
    intention_list_csv_path = (
        "community/sim_func/data/hk/hk_intention_list.csv"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/hk/hk_intention_list.csv"
    )
    intention_list_df = pd.read_csv(
        intention_list_csv_path
    )
    ys_dest_file_path = (
        "community/sim_func/data/hk/hk_dest.csv"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/hk/hk_dest.csv"
    )
    basement_dest_file_path = (
        "community/sim_func/data/hk/basement/hk_basement_dest.csv"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/hk/basement/hk_basement_dest.csv"
        )
    )
    ys_dest_df = pd.read_csv(basement_dest_file_path)
    # Load data
    G_ground, points_df_ground = (
        load_data(
            "community/sim_func/data/hk/hk_graph.gpickle",
            ys_dest_file_path,
        )
        if debug_han
        else load_data(
            "/root/water_sim/community/community/sim_func/data/hk/hk_graph.gpickle",
            ys_dest_file_path,
        )
    )
    water_sample_json_path = (
        "community/sim_func/data/water_sample.json"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/water_sample.json"
    )
    sampled_points_file_path = (
        "community/sim_func/data/hk/hk_sampled_points.json"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/hk/hk_sampled_points.json"
        )
    )
    sampled_points_light_file_path = (
        "community/sim_func/data/hk/hk_sampled_points.json"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/hk/hk_sampled_points.json"
        )
    )

elif community == "xy":
    lanes_json_path = (
        "community/sim_func/data/xy/basement/xy_lanes.json"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/xy/basement/xy_lanes.json"
    )
    parking_spaces_csv_path = (
        "community/sim_func/data/xy/basement/xy_parking_spaces_extended.csv"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/xy/basement/xy_parking_spaces_extended.csv"
        )
    )
    parking_spaces_df = pd.read_csv(parking_spaces_csv_path)
    intention_list_csv_path = (
        "community/sim_func/data/xy/xy_intention_list.csv"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/xy/xy_intention_list_new.csv"
    )
    intention_list_df = pd.read_csv(
        intention_list_csv_path
    )
    ys_dest_file_path = (
        "community/sim_func/data/xy/xy_dest.csv"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/xy/xy_dest.csv"
    )
    basement_dest_file_path = (
        "community/sim_func/data/xy/basement/xy_basement_dest.csv"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/xy/basement/xy_basement_dest.csv"
        )
    )
    ys_dest_df = pd.read_csv(basement_dest_file_path)
    # Load data
    G_ground, points_df_ground = (
        load_data(
            "community/sim_func/data/xy/xy_graph.gpickle",
            ys_dest_file_path,
        )
        if debug_han
        else load_data(
            "/root/water_sim/community/community/sim_func/data/xy/xy_graph.gpickle",
            ys_dest_file_path,
        )
    )
    water_sample_json_path = (
        "community/sim_func/data/water_sample.json"
        if debug_han
        else "/root/water_sim/community/community/sim_func/data/water_sample.json"
    )
    sampled_points_file_path = (
        "community/sim_func/data/xy/xy_sampled_points.json"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/xy/xy_sampled_points.json"
        )
    )
    sampled_points_light_file_path = (
        "community/sim_func/data/xy/xy_sampled_points.json"
        if debug_han
        else (
            "/root/water_sim/community/community/sim_func/data/xy/xy_sampled_points.json"
        )
    )
else:
    raise ValueError("community取值有问题")

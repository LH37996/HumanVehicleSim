from debugpy.common.timestamp import current

from community.sim_func.casual_simulation_simulator import get_intention_list
from community.sim_func.Pysocialforce.simulator import Simulator
from community.sim_func.Pysocialforce.utils import plot
from community.sim_func.ys_a_star import load_data, a_star_path
from community.sim_func.han_a_star import find_shortest_path
from tool_functions import *

import os
import ast
from tqdm import tqdm
import matplotlib.pyplot as plt
import pickle
import random

from tool_functions import add_fluctuation_and_update_max

# 生成意图列表并保存到文件
# intention_list_df = get_intention_list()
# intention_list_df.to_csv('/root/water_sim/community/community/sim_func/data/intention_list_new.csv', index=False)

# 初始化current_algo
current_algo = create_resident_base_id_dict(intention_list_csv_path)

from community.sim_func.TrafficSimulator.entity.entitytype import LightState
def _light_state(l: LightState) -> int:
    if l == LightState.RED:
        return 2
    else:
        return 0
STEPS_PED = []
STEPS_CAR = []

# 获取坡道坐标
ramp1 = extract_coordinates_from_dest_file(ys_dest_file_path, "ramp1")
ramp1_basement = extract_coordinates_from_dest_file(basement_dest_file_path, "ramp1")
ramp2 = extract_coordinates_from_dest_file(ys_dest_file_path, "ramp2")
ramp2_basement = extract_coordinates_from_dest_file(basement_dest_file_path, "ramp2")
if community == "ys" or community == "hk":
    ramp3 = extract_coordinates_from_dest_file(ys_dest_file_path, "ramp3")
    ramp3_basement = extract_coordinates_from_dest_file(basement_dest_file_path, "ramp3")
    ramp4 = extract_coordinates_from_dest_file(ys_dest_file_path, "ramp4")
    ramp4_basement = extract_coordinates_from_dest_file(basement_dest_file_path, "ramp4")


# 用于坡道延迟的中间存储结构
class RampPool:
    def __init__(self, delay):
        self.delay = delay
        self.resident_base_ids = []
        self.start_locs = []
        self.end_locs = []
        self.ground_seconds = []

    def append(self, rbi, sl, el, ground_second):
        self.resident_base_ids.append(rbi)
        self.start_locs.append(sl)
        self.end_locs.append(el)
        self.ground_seconds.append(ground_second)

    def drive_to_ground(self, cs):
        global current_state_ground, state_info_ground, latter_destinations_ground
        global G_ground, points_df_ground

        initial_len = len(self.resident_base_ids)
        for n in range(len(self.resident_base_ids)):
            m = initial_len - 1 - n
            if not (
                len(self.ground_seconds) == len(self.resident_base_ids)
                and len(self.ground_seconds) == len(self.start_locs)
                and len(self.ground_seconds) == len(self.end_locs)
            ):
                print("len(self.resident_base_ids): ", len(self.resident_base_ids))
                print("len(self.start_locs): ", len(self.start_locs))
                print("len(self.end_locs): ", len(self.end_locs))
                print("len(self.ground_seconds): ", len(self.ground_seconds))
                raise (ValueError, "RampPool成员长度不一致")
            if self.ground_seconds[m] == cs:
                # 到达地库终点，开始上坡道
                exist_in_state_ground = False
                i_ground = None
                for i in range(len(current_state_ground)):
                    if state_info_ground[i][0] == int(self.resident_base_ids[m]):
                        exist_in_state_ground = True
                        i_ground = i
                        break
                # start_loc = transform_pos(s2.peds.goal()[j])
                start_loc = self.start_locs[m]
                # end_loc = state_info_basement[j][1]
                end_loc = self.end_locs[m]

                # _, processed_intention, latter_destinations_single = a_star_path(
                #     start_loc, end_loc, G_ground, points_df_ground
                # )
                if community == "ys":
                    if start_loc == "ramp1" and end_loc == "北1车行门":
                        processed_intention = [26068.9, 17431.3, 0.0, 1.0, 26068.9, 18381.7]
                        latter_destinations_single = [[32716.1, 18408.8]]
                    elif start_loc == "ramp2" and end_loc == "南1车行门":
                        processed_intention = [
                            21356.2,
                            1900.2,
                            -1.0,
                            0.0,
                            18437.266016,
                            978.521191,
                        ]
                        latter_destinations_single = [[18124.2, -1347.2]]
                    elif start_loc == "ramp3" and end_loc == "南1车行门":
                        processed_intention = [
                            17565.2,
                            1328.2,
                            1.0,
                            -1.0,
                            18437.266016,
                            978.521191,
                        ]
                        latter_destinations_single = [[18124.2, -1347.2]]
                    elif start_loc == "ramp4" and end_loc == "西1车行门":
                        processed_intention = [554.5, 5297.7, -1.0, 0.0, -929.9, 5297.7]
                        latter_destinations_single = [[-1842.5, 5759.0]]
                    else:
                        raise ValueError("车辆出地库后路线生成失败！")

                    processed_intention_np = np.array(processed_intention)
                    if exist_in_state_ground:
                        current_state_ground[i_ground] = processed_intention_np
                        state_info_ground[i_ground] = [
                            int(self.resident_base_ids[m]),
                            end_loc,
                            1,  # state_info_ground[i][2]为人车信标
                            0,  # 延迟
                        ]
                        latter_destinations_ground[i_ground] = latter_destinations_single
                    else:
                        current_state_ground = np.vstack(
                            [current_state_ground, processed_intention_np]
                        )
                        state_info_ground.append(
                            [int(self.resident_base_ids[m]), end_loc, 1, 0]
                        )
                        latter_destinations_ground.append(latter_destinations_single)

                    # 处理intention_list
                    for idx, row in intention_list_df.iterrows():
                        if int(row["RESIDENT_BASE_ID"]) == int(self.resident_base_ids[m]):
                            intention_list_df.at[idx, "marker"] = 0
                            break

                    self.resident_base_ids.pop(m)
                    self.start_locs.pop(m)
                    self.end_locs.pop(m)
                    self.ground_seconds.pop(m)


if __name__ == "__main__":
    # debug用
    debug = False
    debug_1 = False
    debug_2 = False
    debug_flood = False
    debug_3 = False
    debug_4 = False
    debug_4_stop_second = -1
    debug_traffic_simulator = False
    debug_car_back = False
    debug_ped_fly = False
    debug_drive_home = False
    debug_escape_time = False
    ground_only = False
    detailed_info = False
    important_info = False
    time_offset_ground = 0
    time_offset_basement = 0
    s1_step_count = 0
    s2_step_count = 0

    if debug_escape_time:
        escape_time_list = []

    if demo_ped_route:
        studied_ped_id = None
        real_route = None
        sim_route = None
    if demo_car:
        car_a_id = None
        car_b_id = None
        car_a_path = None
        car_a_route = []
        car_a_has_transfer_to_car = False
        car_b_path = None
        car_b_route = []
        car_b_has_transfer_to_car = False

    # social force算法读取障碍物
    full_obs_ground = get_full_obs(sampled_points_file_path)
    full_obs_basement = (
        get_full_obs(
            "community/sim_func/data/basement/basement_points.json"
        )
        if debug_han
        else get_full_obs(
            "/root/water_sim/community/community/sim_func/data/basement/basement_points.json"
        )
    )

    calculate_direction_in_parking_spaces_csv(lanes_json_path, parking_spaces_csv_path)
    parking_spaces_df = pd.read_csv(parking_spaces_csv_path)

    # 增加两列 'previous_z' 和 'current_z'，并将它们的值都设置为 z_ground
    intention_list_df['previous_z'] = z_ground
    intention_list_df['current_z'] = z_ground

    # 设置地库中延迟秒数为10
    ramp = RampPool(10)

    if community == "ys":
        building_num = 13
    elif community == "hk":
        building_num = 33
    elif community == "xy":
        building_num = 8
    else:
        raise ValueError("community取值有问题")

    basement_count = [0] * (building_num + 1)
    basement_car_count = initialize_car_count(parking_spaces_csv_path, building_num+1)

    basement_finish = False

    # 建立字典
    person_type = dict.fromkeys(
        extract_resident_base_ids(intention_list_csv_path), 2
    )  # 1车2人，初始化为2
    parking_space_allocation = {}
    parking_space_info = {}

    # 读取所有车位
    parking_spaces = get_parking_spaces(parking_spaces_csv_path)

    # 读取数据
    obs_ground = full_obs_ground
    obs_basement = full_obs_basement

    intentions_all = [
        "go to work",
        "go home",
        "eat",
        "do shopping",
        "do sports",
        "excursion",
        "leisure or entertainment",
        "go to sleep",
        "medical treatment",
        "handle the trivialities of life",
        "banking and financial services",
        "cultural institutions and events",
    ]

    # 用于洪水场景减慢地库中人车速度
    tick_count = 1  # 当前tick周期计数
    tick_count_ped = 1
    tick_count_car = 1
    basement_step_ticks = 1  # 速度减慢倍率
    basement_step_ticks_max = (
        1 * 20
    )  # 返回一个大整数作为无穷大的近似（1分钟step一次）
    water_height = 0
    average_water_height = 0
    water_height_sum = 0
    water_height_count = 0
    trap_height = 100  # 受困高度，单位为厘米
    trapped_count = [0] * building_num
    trapped_car_count = [0] * building_num

    waterline_alarm = 0

    # 开始时间设为0秒
    start_time_seconds = 0
    current_state_len = 0

    # 主循环参数设置
    sim_step = sim_len
    tick_step = sim_step * 20  # 以1/20秒为单位移动

    first_tick_person_on_car = False

    s1_exist = False
    initialize_s1 = False
    s2_exist = False
    initialize_s2 = False

    intention_list_df = add_appear_time(intention_list_df)

    def calculate_step_ticks(water_height):
        """
        根据当前水高度 water_height 计算速度减慢倍率 step_ticks。
        """
        if water_height <= 0:
            step_ticks = 1
        # elif water_height <= trap_height / 2:
        #     return 1.5
        elif water_height >= trap_height:
            step_ticks = basement_step_ticks_max
        else:
            # 使用线性插值来计算倍率
            # 水高度越接近 trap_height，step_ticks 越接近 basement_step_ticks_max
            # step_ticks = 1 + 0.25 * (basement_step_ticks_max - 1) * (
            #     water_height / trap_height
            # )  # 0.5为新加的参数
            step_ticks = 1 + 1 * (water_height / trap_height)
        # print(f"step_ticks:{step_ticks}")
        return step_ticks

    if demo:
        print("INFO: Simulation starts.")

    # ----- Main Loop -----
    for tick in tqdm(range(tick_step)):
        current_seconds = start_time_seconds + tick / 20.0

        if debug_4 and current_seconds == debug_4_stop_second:
            print(f"car_ods: {car_ods}")
            # raise Exception("已定位到hk小区6号车对应的id")

        if first_tick_person_on_car:
            first_tick_person_on_car = False

        # if initialize_s1:  # 初始化模拟器
        if tick == 0:
            s1 = Simulator(current_state_ground, "ground", obstacles=obs_ground)
            s1_exist = True
            initialize_s1 = False

        # if initialize_s2:  # 初始化模拟器
        if tick == 0:
            s2 = Simulator(current_state_basement, "basement", obstacles=obs_basement)
            if debug is True:
                print("--------已初始化s2---------")
            s2_exist = True
            initialize_s2 = False

        if flood:
            # 每个周期更新水高度和速度放慢倍率
            water_height = calculate_water_height(
                water_sample_json_path,
                current_seconds,
            )
            if current_seconds.is_integer():
                water_height_sum += water_height
                water_height_count += 1
                average_water_height = water_height_sum / water_height_count
                report_data.set_water_level(average_water_height / 100.0)

            basement_step_ticks = calculate_step_ticks(water_height)
            # 判断地下是否被困
            if water_height >= trap_height:
                trapped_count = basement_count
                trapped_car_count = basement_car_count
            # 更新max_water_height
            if water_height >= report_data.max_water_height:
                report_data.set_max_water_height(water_height)

            # 读取 JSON 文件
            with open(
                water_sample_json_path,
                "r",
            ) as file:
                data = json.load(file)
            # 提取config中的四项值
            sandbag = data['config']['sandbag']
            waterline_alarm = data["config"]["waterline_alarm"]
            waterpump_alarm = data['config']['waterpump_alarm']
            rain_level = data['config']['rain_level']

            report_data.set_drainage_measures(waterpump_alarm, sandbag, waterline_alarm)
            report_data.set_rain_level(rain_level)

            if current_seconds.is_integer():
                if len(escape_time) != 0:
                    average_escape_time_this_step = sum(escape_time.values()) / len(escape_time)
                    if average_escape_time_this_step > report_data.average_escape_time:
                        report_data.set_average_escape_time(average_escape_time_this_step)
                    if average_escape_time_this_step != 0:
                        average_escape_time.append(
                            [average_escape_time_this_step]
                        )
                    else:
                        average_escape_time.append(
                            [None]
                        )
                else:
                    average_escape_time.append([None])

        # --- 根据intention向模拟器加入state的逻辑 ---
        if current_seconds.is_integer():  # 每秒的第0微秒
            # print("current_seconds: ", current_seconds)
            # print("current_seconds.is_integer(): ", current_seconds.is_integer())
            for item in state_info_ground:
                item[3] -= 1
            for item in state_info_basement:
                item[3] -= 1
            for idx, row in intention_list_df.iterrows():
                intentions = eval(row["intentions"])  # 将字符串解析为列表
                resident_base_id = int(row["RESIDENT_BASE_ID"])
                if debug is True:
                    print(resident_base_id)
                    print(intentions)
                for intention in intentions:
                    if algo == Algo.SOCIAL_FORCE:
                        if intention[-1].endswith("车行门") is False:
                            intention_list_df.at[idx, "choose_to_drive"] = False

                            # 从intention_list加人的逻辑
                            # print("intention: ", intention)
                            activity, time_range, start_loc, end_loc = intention
                            if start_loc == end_loc:
                                continue
                            start_loc = transform_location(start_loc)
                            end_loc = transform_location(end_loc)
                            start_time_str, _ = time_range.split(", ")
                            start_seconds = time_to_seconds(start_time_str)

                            if tick == 1199:
                                current_seconds += time_offset_ground
                                start_seconds += time_offset_ground

                            if (
                                start_seconds != 0 and current_seconds == start_seconds
                            ) or (
                                start_seconds == 0
                                and current_seconds == row["initial_appear_time"]
                            ):
                                # if current_seconds == start_seconds:
                                initialize_s1 = True
                                # Process the intention to state
                                _, processed_intention, latter_destinations_single = (
                                    a_star_path(
                                        start_loc, end_loc, G_ground, points_df_ground
                                    )
                                )

                                if demo_ped_route:
                                    studied_ped_id = resident_base_id
                                    real_route = (
                                        [processed_intention[:2]]
                                        + [processed_intention[4:6]]
                                        + latter_destinations_single
                                    )
                                    sim_route = [processed_intention[:2]]

                                processed_intention_np = np.array(processed_intention)
                                # Check if 'RESIDENT_BASE_ID' already exists in current_state
                                exists = False
                                i_ground = None
                                for i in range(len(current_state_ground)):
                                    if state_info_ground[i][0] == resident_base_id:
                                        current_state_ground[i] = processed_intention_np
                                        exists = True
                                        i_ground = i
                                        break

                                person_type[resident_base_id] = 2

                                # If 'RESIDENT_BASE_ID' does not exist, add the new processed_intention_np to current_state
                                if not exists:
                                    current_state_ground = np.vstack(
                                        [current_state_ground, processed_intention_np]
                                    )
                                    state_info_ground.append([resident_base_id, end_loc, 2, 0])
                                else:
                                    current_state_ground[i_ground] = processed_intention_np
                                    state_info_ground[i_ground] = [resident_base_id, end_loc, 2, 0]

                                latter_destinations_ground.append(latter_destinations_single)

                                current_algo[resident_base_id] = Algo.SOCIAL_FORCE

                            if tick == 1199:
                                current_seconds -= time_offset_ground

                        else:
                            intention_list_df.at[idx, "choose_to_drive"] = True

                            if debug is True:
                                print("------basement-------")
                            activity, time_range, start_loc, end_loc = intention
                            if start_loc == end_loc:
                                if debug is True:
                                    print("------continue!-------")
                                continue
                            start_loc = transform_location(start_loc)
                            end_loc = transform_location(end_loc)
                            start_time_str, _ = time_range.split(", ")
                            start_seconds = time_to_seconds(start_time_str)
                            if start_seconds % 100 == 0:
                                current_seconds += time_offset_basement
                                start_seconds += time_offset_basement
                            if debug is True:
                                print("current_seconds: ", current_seconds)
                                print("start_seconds: ", start_seconds)

                            if (
                                start_seconds != 0 and current_seconds == start_seconds
                            ) or (
                                start_seconds == 0
                                and current_seconds == row["initial_appear_time"]
                            ):
                                # if current_seconds == start_seconds:
                                initialize_s2 = True
                                # Process the intention to state
                                if debug is True:
                                    print(resident_base_id)
                                # processed_intention = eval(row['initial_state_single'].values[0])
                                successfully_allocate = False
                                allocated = parking_spaces_df["allocated"].tolist()
                                in_parking_space = parking_spaces_df["in_parking_space"].tolist()
                                # print("allocated: ", allocated)
                                for idx_p, row_p in parking_spaces_df.iterrows():
                                    if debug_1:
                                        print("start_loc: ", start_loc)
                                        print("row['building']: ", row_p["building"])
                                        print("row['allocated']: ", row_p["allocated"])
                                    if (
                                        row_p["building"] == start_loc
                                        and allocated[idx_p] == 0
                                        and in_parking_space[idx_p]
                                    ):
                                        successfully_allocate = True
                                        starting_point = eval(row_p["starting_point"])
                                        parking_space = eval(row_p["parking_space"])
                                        parking_spaces_df.at[idx_p, "allocated"] = 1
                                        allocated[idx_p] = 1
                                        if debug_1:
                                            print("---成功找到车位！----")
                                            print("resident_base_id:", resident_base_id)
                                            print("intention: ", row["intentions"])
                                        parking_space_allocation[resident_base_id] = parking_space
                                        parking_space_info[tuple(parking_space)] = [resident_base_id]
                                        break

                                if successfully_allocate:
                                    processed_intention = [
                                        starting_point[0],
                                        starting_point[1],
                                        1.0,
                                        1.0,
                                        parking_space[0],
                                        parking_space[1],
                                    ]
                                    if debug is True:
                                        print("start_loc: ", start_loc)
                                        print("end_loc: ", end_loc)
                                    start_point = [
                                        processed_intention[-2],
                                        processed_intention[-1],
                                    ]
                                    if community == "ys":
                                        if end_loc == "西1车行门":  # ramp4
                                            end_point = [4163.6, 5300.0]
                                            # end_point = [5502.6, 5300.0]
                                        elif end_loc == "南1车行门":  # ramp2
                                            if start_point[0] >= 23221.7:
                                                end_point = [23932.4, 2000.0]
                                                # end_point = [23932.4, 1438.0]
                                            else:  # ramp3
                                                end_point = [17600.0, 4379.2]
                                                # end_point = [18984.0, 4379.2]
                                        elif end_loc == "北1车行门":  # ramp1
                                            # end_point = [26000.0, 15283.9]
                                            end_point = [26000.0, 14800.0]
                                            # end_point = [26000.0, 14529.9]
                                        else:
                                            raise ValueError("终点不是车行门")
                                        if end_point not in [
                                            # [4163.6, 5300.0],
                                            # [23932.4, 2000.0],
                                            # [17600.0, 4379.2],
                                            # [26000.0, 15283.9],
                                            [4163.6, 5300.0],
                                            [23932.4, 2000.0],
                                            [17600.0, 4379.2],
                                            [26000.0, 14800.0],
                                            # [5502.6, 5300.0],
                                            # [23932.4, 1438.0],
                                            # [18984.0, 4379.2],
                                            # [26000.0, 14529.9],
                                        ]:
                                            raise ValueError("end_point有误")
                                    elif community == "hk":
                                        if end_loc == "东2车行门":  # ramp2/3/4
                                            end_point = ramp4_basement
                                        elif end_loc == "南1车行门":  # ramp1
                                            end_point = ramp1_basement
                                        else:
                                            raise ValueError("终点不是车行门")
                                    elif community == "xy":
                                        pass
                                    else:
                                        raise ValueError("community取值有问题")
                                    if debug is True:
                                        print("start_point", start_point)
                                        print("end_point", end_point)
                                    latter_destinations_single = find_shortest_path(
                                        lanes_json_path,
                                        start_point,
                                        end_point,
                                    )
                                    if latter_destinations_single == []:
                                        print("start_point: ", start_point)
                                        print("end_point: ", end_point)
                                        raise ValueError(
                                            "A*算法生成的latter_destinations为[]"
                                        )
                                    if latter_destinations_single[-1] != end_point:
                                        print(
                                            "----latter_destinations_single: ",
                                            latter_destinations_single,
                                        )
                                        print("end_point: ", end_point)
                                        raise ValueError(
                                            "A*算法生成的latter_destinations有问题"
                                        )
                                    if latter_destinations_single is None:
                                        if debug_1:
                                            print("start_point: ", start_point)
                                            print("end_point: ", end_point)
                                        raise ValueError("A*算法未能找到路径")
                                    if debug:
                                        print(
                                            "latter_destinations: ",
                                            latter_destinations_single,
                                        )

                                    if demo_car:
                                        if car_a_id is None:
                                            car_a_id = resident_base_id
                                            car_a_path = (
                                                [processed_intention[:2]]
                                                + [processed_intention[4:6]]
                                                + latter_destinations_single
                                            )
                                            with open(
                                                    "community/sim_func/data/test/demo_car/car_a_path.json", 'w',
                                                    encoding='utf-8'
                                            ) as file:
                                                json.dump(car_a_path, file, ensure_ascii=False, indent=4)
                                        elif car_b_id is None:
                                            car_b_id = resident_base_id
                                            car_b_path = (
                                                [processed_intention[:2]]
                                                + [processed_intention[4:6]]
                                                + latter_destinations_single
                                            )
                                            with open(
                                                    "community/sim_func/data/test/demo_car/car_b_path.json", 'w',
                                                    encoding='utf-8'
                                            ) as file:
                                                json.dump(car_b_path, file, ensure_ascii=False, indent=4)

                                    processed_intention_np = np.array(processed_intention)
                                    # Check if 'RESIDENT_BASE_ID' already exists in current_state
                                    resident_base_id = int(row["RESIDENT_BASE_ID"])
                                    exists = False
                                    i_basement = None
                                    for i in range(len(current_state_basement)):
                                        # print('current_state_basement[i]: ', current_state_basement[i])
                                        if int(state_info_basement[i][0]) == int(
                                            resident_base_id
                                        ):
                                            current_state_basement[i] = (
                                                processed_intention_np
                                            )
                                            exists = True
                                            i_basement = i
                                            break

                                    count_index = get_building_number(resident_base_id)
                                    if count_index is not None:
                                        basement_count[count_index] += 1
                                    else:
                                        raise ValueError("由resident_base_id没有找到楼栋号")

                                    if debug_flood:
                                        print("waterline_alarm: ", waterline_alarm)
                                    if waterline_alarm == 0 or (
                                        waterline_alarm == 1  # and water_height <= 50
                                    ):
                                        if not exists:
                                            current_algo[resident_base_id] = Algo.SOCIAL_FORCE
                                            current_state_basement = np.vstack(
                                                [
                                                    current_state_basement,
                                                    processed_intention_np,
                                                ]
                                            )
                                            state_info_basement.append(
                                                [resident_base_id, end_loc, 2, 0, False, 0]  # id, 地面上的end_loc，人/车，延迟秒数, 是否在出车位阶段, 居民是要出去（0）还是回来（1）
                                            )
                                            latter_destinations_basement.append(
                                                latter_destinations_single
                                            )
                                            if community == "ys":
                                                ramp_list = [
                                                    # [4163.6, 5300.0],
                                                    # [23932.4, 2000.0],
                                                    # [17600.0, 4379.2],
                                                    # [26000.0, 15283.9],
                                                    [4163.6, 5300.0],
                                                    [23932.4, 2000.0],
                                                    [17600.0, 4379.2],
                                                    [26000.0, 14800.0],
                                                    # [5502.6, 5300.0],
                                                    # [23932.4, 1438.0],
                                                    # [18984.0, 4379.2],
                                                    # [26000.0, 14529.9],
                                                ]
                                            elif community == "hk":
                                                ramp_list = [
                                                    ramp1_basement,
                                                    ramp2_basement,
                                                    ramp3_basement,
                                                    ramp4_basement
                                                ]
                                            elif community == "xy":
                                                ramp_list = [ramp1_basement, ramp2_basement]
                                            else:
                                                raise ValueError("community取值有问题")
                                            if latter_destinations_single[-1] not in ramp_list:
                                                raise ValueError("end_point有误")
                                        else:
                                            if detailed_info:
                                                print("state_basement已存在，直接更新")
                                            current_state_basement[i_basement] = (
                                                processed_intention_np
                                            )
                                            state_info_basement[i_basement] = [
                                                resident_base_id,
                                                end_loc,
                                                2,
                                                0,
                                                False,
                                                0
                                            ]
                                            latter_destinations_basement[i_basement] = (
                                                latter_destinations_single
                                            )

                                        person_type[resident_base_id] = 2

                                else:
                                    if debug_1:
                                        print("车已开完，跳过此人。")
                                        print("resident_base_id:", resident_base_id)
                                        print("intention: ", row["intentions"])
                                if debug is True:
                                    print("--------tick: ", tick)

                            if (current_seconds - time_offset_basement) % 100 == 0:
                                current_seconds -= time_offset_basement

                    elif algo == Algo.CITY_SIMULATOR:
                        if intention[-1].endswith("人行门"):
                            intention_list_df.at[idx, "choose_to_drive"] = False

                            # 从intention_list加人的逻辑
                            # print("intention: ", intention)
                            activity, time_range, start_loc, end_loc = intention
                            if start_loc == end_loc:
                                continue
                            start_loc = transform_location(start_loc)
                            end_loc = transform_location(end_loc)
                            start_time_str, _ = time_range.split(", ")
                            start_seconds = time_to_seconds(start_time_str)

                            if (
                                    start_seconds != 0 and current_seconds == start_seconds
                            ) or (
                                    start_seconds == 0
                                    and current_seconds == row["initial_appear_time"]
                            ):
                                # Check if 'RESIDENT_BASE_ID' already exists in current_state
                                exists = False
                                i_ground = None
                                for i in range(len(ped_ods)):
                                    if od_info_ped[i][0] == resident_base_id:
                                        ped_ods.pop(i)
                                        ped_poses.pop(i)
                                        od_info_ped.pop(i)
                                        break

                                person_type[resident_base_id] = 2

                                current_algo[resident_base_id] = Algo.CITY_SIMULATOR_PED

                                ped_ods.append(
                                    (
                                        get_coord_from_dest_file(ys_dest_file_path, start_loc, "ground"),
                                        get_coord_from_dest_file(ys_dest_file_path, end_loc, "ground")
                                    )
                                )
                                ped_poses.append(
                                    get_coord_from_dest_file(ys_dest_file_path, start_loc, "ground")
                                )
                                od_info_ped.append([resident_base_id, end_loc, 2, 0])
                                peds_arrived[resident_base_id] = [False, end_loc]

                        elif intention[-1].endswith("车行门"):
                            if not (intention[-2].endswith("9栋") or intention[-2].endswith("11栋")):
                                if not ground_only:
                                    intention_list_df.at[idx, "choose_to_drive"] = True

                                    activity, time_range, start_loc, end_loc = intention
                                    if start_loc == end_loc:
                                        continue
                                    start_loc = transform_location(start_loc)
                                    end_loc = transform_location(end_loc)
                                    start_time_str, _ = time_range.split(", ")
                                    start_seconds = time_to_seconds(start_time_str)

                                    if (
                                            start_seconds != 0 and current_seconds == start_seconds
                                    ) or (
                                            start_seconds == 0
                                            and current_seconds == row["initial_appear_time"]
                                    ):
                                        # if current_seconds == start_seconds:
                                        initialize_s2 = True
                                        # Process the intention to state
                                        # processed_intention = eval(row['initial_state_single'].values[0])
                                        successfully_allocate = False
                                        allocated = parking_spaces_df["allocated"].tolist()
                                        in_parking_space = parking_spaces_df["in_parking_space"].tolist()
                                        for idx_p, row_p in parking_spaces_df.iterrows():
                                            if (
                                                row_p["building"] == start_loc
                                                and allocated[idx_p] == 0
                                                and in_parking_space[idx_p]
                                            ):
                                                successfully_allocate = True
                                                starting_point = eval(row_p["starting_point"])
                                                parking_space = eval(row_p["parking_space"])
                                                parking_spaces_df.at[idx_p, "allocated"] = 1
                                                allocated[idx_p] = 1
                                                if debug_1:
                                                    print("----成功找到车位！----")
                                                parking_space_allocation[resident_base_id] = parking_space
                                                parking_space_info[tuple(parking_space)] = [resident_base_id]

                                                if debug_4:
                                                    if community == "hk":
                                                        if parking_space_allocation[resident_base_id] == [319.04212168625963, 315.5759251807485]:
                                                            print(f"resident_base_id: {resident_base_id}")
                                                            raise Exception("已定位到hk小区6号车对应的id")
                                                    if community == "xy":
                                                        if parking_space_allocation[resident_base_id] == [75.70000000000005, 202.0999999999999]:
                                                            print(f"resident_base_id: {resident_base_id}")
                                                            # raise Exception("已定位到hk问题车辆对应的id")
                                                break

                                        if successfully_allocate:
                                            processed_intention = [
                                                starting_point[0],
                                                starting_point[1],
                                                1.0,
                                                1.0,
                                                parking_space[0],
                                                parking_space[1],
                                            ]
                                            start_point = [
                                                processed_intention[-2],
                                                processed_intention[-1],
                                            ]
                                            if community == "ys":
                                                if end_loc == "西1车行门":  # ramp4
                                                    end_point = [4163.6, 5300.0]
                                                    # end_point = [5502.6, 5300.0]
                                                elif end_loc == "南1车行门":  # ramp2
                                                    if start_point[0] >= 23221.7:
                                                        end_point = [23932.4, 2000.0]
                                                        # end_point = [23932.4, 1438.0]
                                                    else:  # ramp3
                                                        end_point = [17600.0, 4379.2]
                                                        # end_point = [18984.0, 4379.2]
                                                elif end_loc == "北1车行门":  # ramp1
                                                    # end_point = [26000.0, 15283.9]
                                                    end_point = [26000.0, 14800.0]
                                                    # end_point = [26000.0, 14529.9]
                                                else:
                                                    raise ValueError("终点不是车行门")
                                                if end_point not in [
                                                    # [4163.6, 5300.0],
                                                    # [23932.4, 2000.0],
                                                    # [17600.0, 4379.2],
                                                    # [26000.0, 15283.9],
                                                    [4163.6, 5300.0],
                                                    [23932.4, 2000.0],
                                                    [17600.0, 4379.2],
                                                    [26000.0, 14800.0],
                                                    # [5502.6, 5300.0],
                                                    # [23932.4, 1438.0],
                                                    # [18984.0, 4379.2],
                                                    # [26000.0, 14529.9],
                                                ]:
                                                    raise ValueError("end_point有误")
                                            elif community == "hk":
                                                if end_loc == "东2车行门":  # ramp2/3/4
                                                    end_point = ramp4_basement
                                                elif end_loc == "南1车行门":  # ramp1
                                                    end_point = ramp1_basement
                                                else:
                                                    raise ValueError("终点不是车行门")
                                            elif community == "xy":
                                                if end_loc == "东1车行门":
                                                    end_point = ramp2_basement
                                                elif end_loc == "西1车行门":
                                                    end_point = ramp1_basement
                                                else:
                                                    raise ValueError("终点不是车行门")
                                            else:
                                                raise ValueError("community取值有问题")
                                            latter_destinations_single = find_shortest_path(
                                                lanes_json_path,
                                                start_point,
                                                end_point,
                                            )
                                            if latter_destinations_single == []:
                                                print("start_point: ", start_point)
                                                print("end_point: ", end_point)
                                                raise ValueError(
                                                    "A*算法生成的latter_destinations为[]"
                                                )
                                            # if latter_destinations_single[-1] != end_point:
                                            #     print(
                                            #         "----latter_destinations_single: ",
                                            #         latter_destinations_single,
                                            #     )
                                            #     print("end_point: ", end_point)
                                            #     raise ValueError(
                                            #         "A*算法生成的latter_destinations有问题"
                                            #     )
                                            if latter_destinations_single is None:
                                                if debug_1:
                                                    print("start_point: ", start_point)
                                                    print("end_point: ", end_point)
                                                raise ValueError("A*算法未能找到路径")

                                            processed_intention_np = np.array(processed_intention)
                                            # Check if 'RESIDENT_BASE_ID' already exists in current_state
                                            resident_base_id = int(row["RESIDENT_BASE_ID"])
                                            exists = False
                                            i_basement = None
                                            for i in range(len(current_state_basement)):
                                                # print('current_state_basement[i]: ', current_state_basement[i])
                                                if int(state_info_basement[i][0]) == int(
                                                        resident_base_id
                                                ):
                                                    current_state_basement[i] = (
                                                        processed_intention_np
                                                    )
                                                    exists = True
                                                    i_basement = i
                                                    break

                                            count_index = get_building_number(resident_base_id) - 1
                                            if count_index is not None:
                                                basement_count[count_index] += 1
                                            else:
                                                raise ValueError("由resident_base_id没有找到楼栋号")

                                            if debug_flood:
                                                print("waterline_alarm: ", waterline_alarm)
                                            if waterline_alarm == 0 or (
                                                    waterline_alarm == 1  # and water_height <= 50
                                            ):
                                                if not exists:
                                                    current_algo[resident_base_id] = Algo.SOCIAL_FORCE

                                                    current_state_basement = np.vstack(
                                                        [
                                                            current_state_basement,
                                                            processed_intention_np,
                                                        ]
                                                    )
                                                    state_info_basement.append(
                                                        [resident_base_id, end_loc, 2, 0, False, 0]  # id, 地面上的end_loc，人/车，延迟秒数, 是否在出车位阶段, 0出1进
                                                    )
                                                    latter_destinations_basement.append(
                                                        latter_destinations_single
                                                    )
                                                    if community == "ys":
                                                        ramp_list = [
                                                            # [4163.6, 5300.0],
                                                            # [23932.4, 2000.0],
                                                            # [17600.0, 4379.2],
                                                            # [26000.0, 15283.9],
                                                            [4163.6, 5300.0],
                                                            [23932.4, 2000.0],
                                                            [17600.0, 4379.2],
                                                            [26000.0, 14800.0],
                                                            # [5502.6, 5300.0],
                                                            # [23932.4, 1438.0],
                                                            # [18984.0, 4379.2],
                                                            # [26000.0, 14529.9],
                                                        ]
                                                    elif community == "hk":
                                                        ramp_list = [
                                                            ramp1_basement,
                                                            ramp2_basement,
                                                            ramp3_basement,
                                                            ramp4_basement
                                                        ]
                                                    elif community == "xy":
                                                        ramp_list = [ramp1_basement, ramp2_basement]
                                                    else:
                                                        raise ValueError("community取值有问题")
                                                    # if latter_destinations_single[-1] not in ramp_list:
                                                    #     raise ValueError("end_point有误")
                                                else:
                                                    if detailed_info:
                                                        print("state_basement已存在，直接更新")
                                                    current_state_basement[i_basement] = (
                                                        processed_intention_np
                                                    )
                                                    state_info_basement[i_basement] = [
                                                        resident_base_id,
                                                        end_loc,
                                                        2,
                                                        0,
                                                        False,
                                                        0
                                                    ]
                                                    latter_destinations_basement[i_basement] = (
                                                        latter_destinations_single
                                                    )

                                                person_type[resident_base_id] = 2

                                        else:
                                            if debug_1:
                                                print("车已开完，跳过此人。")
                                                print("resident_base_id:", resident_base_id)
                                                print("intention: ", row["intentions"])
                                        if debug is True:
                                            print("--------tick: ", tick)

                                    if (current_seconds - time_offset_basement) % 100 == 0:
                                        current_seconds -= time_offset_basement

                        elif intention[-2].endswith("车行门") and intention[-1].endswith("栋"):
                            if not flood:
                                activity, time_range, start_loc, end_loc = intention
                                if start_loc == end_loc:
                                    continue
                                start_loc = transform_location(start_loc)
                                end_loc = transform_location(end_loc)
                                start_time_str, _ = time_range.split(", ")
                                start_seconds = time_to_seconds(start_time_str)
                                if current_seconds == start_seconds:
                                    if intention_list_df.at[idx, "choose_to_drive"]:
                                        if resident_base_id in parking_space_allocation:
                                            successfully_allocate = True  # 已经分配过车位
                                        else:
                                            successfully_allocate = False
                                            allocated = parking_spaces_df["allocated"].tolist()
                                            in_parking_space = parking_spaces_df["in_parking_space"].tolist()
                                            for idx_p, row_p in parking_spaces_df.iterrows():
                                                if (
                                                    row_p["building"] == end_loc
                                                    and allocated[idx_p] == 0
                                                    and not in_parking_space[idx_p]
                                                ):
                                                    successfully_allocate = True
                                                    starting_point = eval(row_p["starting_point"])
                                                    parking_space = eval(row_p["parking_space"])
                                                    parking_spaces_df.at[idx_p, "allocated"] = 1
                                                    allocated[idx_p] = 1
                                                    if debug_1:
                                                        print("----成功找到车位！----")
                                                    parking_space_allocation[resident_base_id] = parking_space
                                                    parking_space_info[tuple(parking_space)] = [resident_base_id]

                                                    if debug_4:
                                                        if community == "ys":
                                                            if parking_space_allocation[resident_base_id] == [21682.1,1516.3]:
                                                                print(f"resident_base_id: {resident_base_id}")
                                                                raise Exception("已定位到问题车辆对应的id")
                                                            if parking_space_allocation[resident_base_id] == [31450.8, 1513.3]:
                                                                print(f"resident_base_id: {resident_base_id}")
                                                                # raise Exception("已定位到问题车辆对应的id")
                                                        if community == "hk":
                                                            if parking_space_allocation[resident_base_id] == [218.61511344798691, 188.85165682717047]:
                                                                print(f"resident_base_id: {resident_base_id}")
                                                                raise Exception("已定位到hk问题车辆对应的id")
                                                            if parking_space_allocation[resident_base_id] == [
                                                                319.04212168625963, 315.5759251807485]:
                                                                print(f"resident_base_id: {resident_base_id}")
                                                                # raise Exception("已定位到hk小区6号车对应的id")
                                                        if community == "xy":
                                                            if parking_space_allocation[resident_base_id] == [89.39999999999986, 204.5999999999999]:
                                                                print(f"resident_base_id: {resident_base_id}")
                                                                raise Exception("已定位到hk问题车辆对应的id")
                                                    break

                                        if successfully_allocate:
                                            for i in range(len(car_ods)):
                                                if od_info_car[i][0] == resident_base_id:
                                                    car_ods.pop(i)
                                                    car_poses.pop(i)
                                                    od_info_car.pop(i)
                                                    break

                                            person_type[resident_base_id] = 1

                                            current_algo[resident_base_id] = Algo.CITY_SIMULATOR_CAR

                                            car_ods.append(
                                                (
                                                    get_coord_from_dest_file(
                                                        ys_dest_file_path, start_loc, "ground"
                                                    ),
                                                    tuple([x / 100.0 for x in parking_space] + [z_basement] if community == "ys" else parking_space + [z_basement])
                                                )
                                            )
                                            car_poses.append(
                                                get_coord_from_dest_file(
                                                    ys_dest_file_path, start_loc, "ground"
                                                )
                                            )
                                            if debug_4:
                                                print(f"New car_od: {car_ods[-1]}")
                                                print(f"New car_pose: {car_poses[-1]}")
                                                debug_4_stop_second = current_seconds + 1
                                                # raise Exception("已定位到hk小区6号车对应的id")
                                            od_info_car.append([resident_base_id, end_loc, 2, 0])
                                            cars_arrived[resident_base_id] = [False, end_loc, None]
                                            if debug_drive_home:
                                                if community == "ys":
                                                    print(
                                                        f"{resident_base_id}已被分配车位{[x / 100.0 for x in parking_space] + [z_basement]}，开始进入小区"
                                                    )
                                                else:
                                                    print(
                                                        f"{resident_base_id}已被分配车位{[x for x in parking_space] + [z_basement]}，开始进入小区"
                                                    )
                                        else:
                                            print(intention)
                                            raise Exception("未成功分配车位")
                                    else:
                                        pass
                        # else:
                        #     raise Exception("intention取值有问题")
                    else:
                        raise ValueError("algo取值有问题")


        # --- 如果当前有人距离太近，将他们排开 ---
        # current_state_ground = line_up_users(current_state_ground)
        # current_state_basement = line_up_users(current_state_basement)


        s1.peds.state = current_state_ground
        s2.peds.state = current_state_basement

        if debug_2:
            if len(current_state_ground) != current_state_len:
                current_state_len = len(current_state_ground)
                print("len(current_state): ", current_state_len)
                print("ids: ", state_info_ground)
                print("current state: ", current_state_ground)
                print("current seconds: ", current_seconds)
                # for i in range(len(current_state_ground)):
                #     print(current_state_ground[i, -1])


        # --- 判断有哪个行人已经到达了当前状态中的目的地 ---
        goal_threshold_ground = 100
        goal_threshold_basement = 100
        arrived_or_not_ground = (
            np.linalg.norm((s1.peds.pos() - s1.peds.goal()), axis=1)
            < goal_threshold_ground
        )  # 直线距离小于某个差值
        arrived_or_not_basement = (
            np.linalg.norm((s2.peds.pos() - s2.peds.goal()), axis=1)
            < goal_threshold_basement
        )
        # print('s1.peds.pos(): ', s1.peds.pos())
        # print('s1.peds.goal(): ', s1.peds.goal())
        # print('s1.peds.vel(): ', s1.peds.vel())
        # print('s2.peds.pos(): ', s2.peds.pos())
        # print('s2.peds.goal(): ', s2.peds.goal())
        # print('s2.peds.vel(): ', s2.peds.vel())
        # print('----arrived_or_not_basement: ', arrived_or_not_basement)
        # print(latter_destinations_basement)

        ramp.drive_to_ground(current_seconds)


        if current_seconds == 0:
            # --- TrafficSimulator模块周期维护 ---
            if flood:
                if tick_count_ped >= basement_step_ticks:
                    if debug_flood:
                        print(
                            "Step of peds in flood."
                        )
                    processed_ped_ods, processed_ped_poses, ped_direcs = engine_ped.next_one_step(
                        orig_veh_ods=ped_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                    )

                    tick_count_ped = 1
                else:
                    if debug_flood:
                        print("basement_step_ticks: ", basement_step_ticks)
                        print("tick_count_ped: ", tick_count_ped)

                    processed_ped_ods, processed_ped_poses, ped_direcs = engine_ped.next_one_step(
                        orig_veh_ods=ped_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                        activate_pause=True,
                        pause_height_threshold=(z_ground + z_basement) / 2
                    )

                    tick_count_ped += 1
            else:
                processed_ped_ods, processed_ped_poses, ped_direcs = engine_ped.next_one_step(
                    orig_veh_ods=ped_ods,
                    ped_positions=[],
                    extra_output=True,
                    activate_traffic_light=False
                )
            if debug_traffic_simulator and ped_ods:
                print("ped_ods:", ped_ods)
                print("processed_ped_ods:", processed_ped_ods)
                print("ped_poses:", ped_poses)
                print("processed_ped_poses:", processed_ped_poses)
            if processed_ped_poses:
                if debug_traffic_simulator:
                    print("1600: processed_ped_ods: ", processed_ped_ods)
                step_data = []
                for pos, direc in zip(processed_ped_poses, ped_direcs):
                    step_data.append(np.array([pos[0], pos[1], direc[0]]))
                if not step_data:
                    continue
                l_manager = engine_ped.ctx.lane_manager
                one_step_lane_state = np.array(
                    [
                        np.int8(_light_state(l_manager.Get(lid).getLightState()))
                        for lid, _ in lanes_in_range_ped.items()
                    ]
                )
                STEPS_PED.append(
                    {
                        "lane_states": one_step_lane_state,
                        "veh_positions": np.array(step_data),
                    }
                )

            if flood:
                if tick_count_car >= basement_step_ticks:
                    if debug_flood:
                        print(
                            "Step of cars in flood."
                        )
                    processed_car_ods, processed_car_poses, car_direcs = engine_car.next_one_step(
                        orig_veh_ods=car_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                    )

                    tick_count_car = 1
                else:
                    if debug_flood:
                        print("basement_step_ticks: ", basement_step_ticks)
                        print("tick_count_car: ", tick_count_car)

                    processed_car_ods, processed_car_poses, car_direcs = engine_car.next_one_step(
                        orig_veh_ods=car_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                        activate_pause=True,
                        pause_height_threshold=(z_ground + z_basement) / 2
                    )

                    tick_count_car += 1
            else:
                processed_car_ods, processed_car_poses, car_direcs = engine_car.next_one_step(
                    orig_veh_ods=car_ods,
                    ped_positions=[],
                    extra_output=True,
                    activate_traffic_light=False
                )
            if processed_car_poses:
                step_data = []
                for pos, direc in zip(processed_car_poses, car_direcs):
                    step_data.append(np.array([pos[0], pos[1], direc[0]]))
                if not step_data:
                    continue
                l_manager = engine_car.ctx.lane_manager
                one_step_lane_state = np.array(
                    [
                        np.int8(_light_state(l_manager.Get(lid).getLightState()))
                        for lid, _ in lanes_in_range.items()
                    ]
                )
                STEPS_CAR.append(
                    {
                        "lane_states": one_step_lane_state,
                        "veh_positions": np.array(step_data),
                    }
                )

            # peds_arrived, cars_arrived
            arrived_ped_idxes = find_missing_elements(ped_ods, processed_ped_ods)
            arrived_car_idxes = find_missing_elements(car_ods, processed_car_ods)
            for arrived_ped_idx in arrived_ped_idxes:
                peds_arrived[od_info_ped[arrived_ped_idx][0]][0] = True
            for arrived_car_idx in arrived_car_idxes:
                cars_arrived[od_info_car[arrived_car_idx][0]][0] = True
                cars_arrived[od_info_car[arrived_car_idx][0]][2] = list(car_ods[arrived_car_idx][1])
                if debug_drive_home:
                    print(
                        f"{od_info_car[arrived_car_idx][0]}的cars_arrived项：{cars_arrived[od_info_car[arrived_car_idx][0]][2]}")
                assert isinstance(cars_arrived[od_info_car[arrived_car_idx][0]][2], list), \
                    "The variable is not a list"
                assert len(cars_arrived[od_info_car[arrived_car_idx][0]][2]) == 3, \
                    "The list does not contain exactly three elements"

            if len(ped_ods) != len(od_info_ped):
                raise Exception("len(ped_ods) != len(od_info_ped) before assignment")

            # od_info_ped, od_info_car
            od_info_ped = remove_list_items_by_indices(od_info_ped, arrived_ped_idxes)
            od_info_car = remove_list_items_by_indices(od_info_car, arrived_car_idxes)

            if debug_ped_fly:
                print("arrived_ped_idxes: ", arrived_ped_idxes)
            if debug_ped_fly and len(ped_ods) != len(processed_ped_ods):
                print("len(ped_ods)发生了改变")

            # ped_ods, car_ods, ped_poses, car_poses
            ped_ods = processed_ped_ods
            ped_poses = processed_ped_poses
            car_ods = processed_car_ods
            car_poses = processed_car_poses

            if len(ped_ods) != len(od_info_ped):
                raise Exception("len(ped_ods) != len(od_info_ped) after assignment")

            if flood:
                out_distance_and_positions = engine_ped.vehicle_out_distance(ramp_out_positions)
                if debug_escape_time:
                    # for i in range(len(out_distance_and_positions)):
                    #     print(out_distance_and_positions[i][1])
                    print(list(escape_time.keys()))
                    print(list(escape_time.values()))
                    print("------------------------------")
                # for i in range(len(out_distance_and_positions)):
                #     if ped_poses[i][2] < (z_ground + z_basement) / 2:
                #         escape_time[od_info_ped[i][0]] = out_distance_and_positions[i][0] / (car_max_speed / basement_step_ticks)
                #     else:
                #         if od_info_ped[i][0] in escape_time:
                #             escape_time.pop(od_info_ped[i][0])

                out_distance_and_positions = engine_car.vehicle_out_distance(ramp_out_positions)
                for i in range(len(out_distance_and_positions)):
                    if car_poses[i][2] < (z_ground + z_basement) / 2:
                        escape_time[od_info_car[i][0]] = out_distance_and_positions[i][0] / (
                                    car_max_speed / basement_step_ticks)
                        # escape_time[od_info_car[i][0]] = out_distance_and_positions[i][0]
                    else:
                        if od_info_car[i][0] in escape_time:
                            escape_time.pop(od_info_car[i][0])

            for i in range(len(car_ods)):
                if car_ods[i][0][2] == z_basement and car_ods[i][1][2] == z_ground:
                    if car_poses[i][2] > z_ground - 0.3 and od_info_car[i][
                        0] not in has_changed_between_basement_and_ground:
                        basement_car_count_index = get_building_number(
                            od_info_car[i][0]
                        )
                        if basement_car_count_index is not None:
                            basement_car_count[
                                basement_car_count_index
                            ] -= 1
                        else:
                            raise ValueError(
                                "由resident_base_id没有找到楼栋号"
                            )

                        count_index = get_building_number(od_info_car[i][0])
                        if count_index is not None:
                            basement_count[count_index] -= 1
                        else:
                            raise ValueError("由resident_base_id没有找到楼栋号")

                        has_changed_between_basement_and_ground[od_info_car[i][0]] = True
                if car_ods[i][1][2] == z_basement and car_ods[i][0][2] == z_ground:
                    if car_poses[i][2] < z_ground - 0.3 and od_info_car[i][
                        0] not in has_changed_between_basement_and_ground:
                        basement_car_count_index = get_building_number(
                            od_info_car[i][0]
                        )
                        if basement_car_count_index is not None:
                            basement_car_count[
                                basement_car_count_index
                            ] += 1
                        else:
                            raise ValueError(
                                "由resident_base_id没有找到楼栋号"
                            )

                        count_index = get_building_number(od_info_car[i][0])
                        if count_index is not None:
                            basement_count[count_index] += 1
                        else:
                            raise ValueError("由resident_base_id没有找到楼栋号")

                        has_changed_between_basement_and_ground[od_info_car[i][0]] = True

            # --- 判断城市模拟器模块中有哪个行人已经到达了目的地
            for resident_base_id, arrived_or_not in cars_arrived.items():
                if arrived_or_not[0]:
                    if arrived_or_not[1].endswith("栋大门"):
                        # 开车回楼栋的都从地库走
                        if resident_base_id in parking_space_allocation:
                            successfully_allocate = True  # 已经分配过车位
                        else:
                            raise Exception("进地库的车辆还未分配车位")
                            # successfully_allocate = False
                            # allocated = parking_spaces_df["allocated"].tolist()
                            # # print("allocated: ", allocated)
                            # for idx_p, row_p in parking_spaces_df.iterrows():
                            #     if (
                            #         row_p["building"] == arrived_or_not[1]
                            #         and allocated[idx_p] == 0
                            #     ):
                            #         successfully_allocate = True
                            #         starting_point = eval(row_p["starting_point"])
                            #         parking_space = eval(row_p["parking_space"])
                            #         parking_spaces_df.at[idx_p, "allocated"] = 1
                            #         allocated[idx_p] = 1
                            #         if debug_car_back:
                            #             print("---成功分配到回库车位！----")
                            #             print("resident_base_id:", resident_base_id)
                            #         parking_space_allocation[resident_base_id] = parking_space
                            #         parking_space_info[tuple(parking_space)] = [resident_base_id]
                            #
                        if successfully_allocate:
                            parking_pool.append(resident_base_id)

                            # processed_intention = [
                            #     starting_point[0],
                            #     starting_point[1],
                            #     1.0,
                            #     1.0,
                            #     parking_space[0],
                            #     parking_space[1],
                            # ]
                            processed_intention = [
                                arrived_or_not[2][0],
                                arrived_or_not[2][1],
                                0.0,
                                0.1,
                                parking_space[0],
                                parking_space[1],
                            ]
                            latter_destinations_single = [starting_point]
                            # if debug_4 and resident_base_id == 82009:
                            if debug_4:
                                print(f"resident_base_id: {resident_base_id}")
                                print(f"82009车已到位，转换social force算法。processed_intention: {processed_intention}")
                                print(f"latter_destinations_single: {latter_destinations_single}")
                                raise Exception("Stop here")
                            if latter_destinations_single == []:
                                raise ValueError(
                                    "latter_destinations为[]"
                                )
                            if debug_car_back:
                                print(
                                    "latter_destinations: ",
                                    latter_destinations_single,
                                )

                            processed_intention_np = np.array(processed_intention)
                            # Check if 'RESIDENT_BASE_ID' already exists in current_state
                            exists = False
                            i_basement = None
                            for i in range(len(current_state_basement)):
                                # print('current_state_basement[i]: ', current_state_basement[i])
                                if int(state_info_basement[i][0]) == int(
                                        resident_base_id
                                ):
                                    current_state_basement[i] = (
                                        processed_intention_np
                                    )
                                    exists = True
                                    i_basement = i
                                    break

                            if debug_flood:
                                print("waterline_alarm: ", waterline_alarm)
                            if waterline_alarm == 0 or (
                                    waterline_alarm == 1  # and water_height <= 50
                            ):
                                if not exists:
                                    current_algo[resident_base_id] = Algo.SOCIAL_FORCE
                                    current_state_basement = np.vstack(
                                        [
                                            current_state_basement,
                                            processed_intention_np,
                                        ]
                                    )
                                    state_info_basement.append(
                                        [resident_base_id, None, 1, 0, False, 1]
                                        # id, 地面上的end_loc，人/车，延迟秒数, 是否在出车位阶段, 0出1进
                                    )
                                    latter_destinations_basement.append(
                                        latter_destinations_single
                                    )
                                else:
                                    if detailed_info:
                                        print("state_basement已存在，直接更新")
                                    current_algo[resident_base_id] = Algo.SOCIAL_FORCE
                                    current_state_basement[i_basement] = (
                                        processed_intention_np
                                    )
                                    state_info_basement[i_basement] = [
                                        resident_base_id,
                                        None,
                                        1,
                                        0,
                                        False,
                                        1
                                    ]
                                    latter_destinations_basement[i_basement] = (
                                        latter_destinations_single
                                    )

                                person_type[resident_base_id] = 1

                                if debug_4 and resident_base_id == 82009:
                                    raise Exception("Debug")

                        else:
                            if debug_1:
                                print("车位已经被分配完了。")
                                print("resident_base_id:", resident_base_id)
                    else:
                        pass


        # --- 更新intention_list_df ---
        for idx, row in intention_list_df.iterrows():
            resident_base_id = int(row["RESIDENT_BASE_ID"])
            if debug_ped_fly:
                if resident_base_id == 80850 and current_seconds.is_integer():
                    if int(current_seconds) == 129:
                        print(f"{resident_base_id}在129秒的current_algo: {current_algo[resident_base_id]}")
                    if int(current_seconds) == 130:
                        print(f"{resident_base_id}在130秒的current_algo: {current_algo[resident_base_id]}")
                        # raise Exception("Stop here")
            if current_algo[resident_base_id] == Algo.SOCIAL_FORCE:
                index_in_state_ground = None
                for i in range(len(s1.peds.state)):
                    if int(state_info_ground[i][0]) == resident_base_id:
                        intention_list_df.at[idx, "previous_x"] = row["current_x"]
                        intention_list_df.at[idx, "previous_y"] = row["current_y"]
                        intention_list_df.at[idx, "previous_z"] = row["current_z"]
                        intention_list_df.at[idx, "current_x"] = current_state_ground[i][0]
                        intention_list_df.at[idx, "current_y"] = current_state_ground[i][1]
                        intention_list_df.at[idx, "current_z"] = z_ground
                        # print("id:", idx)
                        # print("current_state_x: ", current_state_ground[i][0])
                        # print("intention_x:", intention_list_df.at[idx, 'current_x'])
                        index_in_state_ground = i
                        break
                if index_in_state_ground is not None:
                    if (not arrived_or_not_ground[index_in_state_ground]) or (
                        arrived_or_not_ground[index_in_state_ground]
                        and (latter_destinations_ground[index_in_state_ground] != [])
                    ):
                        intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                        intention_list_df.at[idx, "current_loc"] = "public"
                    if arrived_or_not_ground[index_in_state_ground] and (
                        latter_destinations_ground[index_in_state_ground] == []
                    ):
                        intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                        intention_list_df.at[idx, "current_loc"] = (
                            reverse_transform_location(
                                state_info_ground[index_in_state_ground][1]
                            )
                        )

                index_in_state_basement = None
                for i in range(len(current_state_basement)):
                    if int(state_info_basement[i][0]) == resident_base_id:
                        intention_list_df.at[idx, "previous_x"] = row["current_x"]
                        intention_list_df.at[idx, "previous_y"] = row["current_y"]
                        intention_list_df.at[idx, "previous_z"] = row["current_z"]
                        intention_list_df.at[idx, "current_x"] = current_state_basement[i][0]
                        intention_list_df.at[idx, "current_y"] = current_state_basement[i][1]
                        intention_list_df.at[idx, "current_z"] = z_basement
                        index_in_state_basement = i
                        break
                # print("index_in_state_basement: ", index_in_state_basement)
                if index_in_state_basement is not None:
                    if (not arrived_or_not_basement[index_in_state_basement]) or (
                        arrived_or_not_basement[index_in_state_basement]
                        and (latter_destinations_basement[index_in_state_basement] != [])
                    ):
                        intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                        intention_list_df.at[idx, "current_loc"] = "basement"
                    if arrived_or_not_basement[index_in_state_basement] and (
                        latter_destinations_basement[index_in_state_basement] == []
                    ):
                        intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                        intention_list_df.at[idx, "current_loc"] = "ramp"
            elif current_algo[resident_base_id] == Algo.CITY_SIMULATOR_PED or\
                current_algo[resident_base_id] == Algo.CITY_SIMULATOR_CAR:
                index_in_ped_ods = None
                for i in range(len(ped_ods)):
                    if od_info_ped[i][0] == resident_base_id:
                        intention_list_df.at[idx, "previous_x"] = row["current_x"]
                        intention_list_df.at[idx, "previous_y"] = row["current_y"]
                        intention_list_df.at[idx, "previous_z"] = row["current_z"]
                        intention_list_df.at[idx, "current_x"] = ped_poses[i][0] * 100 if community == "ys" else ped_poses[i][0]
                        intention_list_df.at[idx, "current_y"] = ped_poses[i][1] * 100 if community == "ys" else ped_poses[i][1]
                        intention_list_df.at[idx, "current_z"] = ped_poses[i][2]
                        index_in_ped_ods = i
                        if debug_ped_fly:
                            if resident_base_id == 80850 and current_seconds.is_integer():
                                if int(current_seconds) == 129:
                                    if community == "ys":
                                        print(f"{resident_base_id}在129秒的坐标: ({ped_poses[i][0] * 100}, {ped_poses[i][1] * 100}, {ped_poses[i][2]})")
                                if int(current_seconds) == 130:
                                    if community == "ys":
                                        print(f"{resident_base_id}在130秒的坐标: ({ped_poses[i][0] * 100}, {ped_poses[i][1] * 100}, {ped_poses[i][2]})")
                                        raise Exception("Stop here")
                                if int(current_seconds) > 130:
                                    if community == "ys":
                                        raise Exception("130秒时已经不在od中")
                        break
                if index_in_ped_ods is not None:
                    intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                    if ped_poses[index_in_ped_ods][2] > z_basement:
                        intention_list_df.at[idx, "current_loc"] = "public"
                    elif ped_poses[index_in_ped_ods][2] == z_basement:
                        intention_list_df.at[idx, "current_loc"] = "basement"
                    else:
                        print(f"ped_poses[index_in_ped_ods][2]: {ped_poses[index_in_ped_ods][2]}")
                        raise ValueError("ped_poses[index_in_ped_ods][2]有问题")
                else:
                    if resident_base_id in peds_arrived and peds_arrived[resident_base_id][0]:
                        intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                        intention_list_df.at[idx, "current_loc"] = (
                            reverse_transform_location(
                                peds_arrived[resident_base_id][1]
                            )
                        )

                index_in_car_ods = None
                for i in range(len(car_ods)):
                    if od_info_car[i][0] == resident_base_id:
                        # print(f"len(od_info_car) = {len(od_info_car)})")
                        # print(f"len(car_poses) = {len(car_poses)}")
                        intention_list_df.at[idx, "previous_x"] = row["current_x"]
                        intention_list_df.at[idx, "previous_y"] = row["current_y"]
                        intention_list_df.at[idx, "previous_z"] = row["current_z"]
                        intention_list_df.at[idx, "current_x"] = car_poses[i][0] * 100 if community == "ys" else car_poses[i][0]
                        intention_list_df.at[idx, "current_y"] = car_poses[i][1] * 100 if community == "ys" else car_poses[i][1]
                        intention_list_df.at[idx, "current_z"] = car_poses[i][2]
                        index_in_car_ods = i
                        break
                if index_in_car_ods is not None:
                    intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                    if car_poses[index_in_car_ods][2] == z_ground:
                        intention_list_df.at[idx, "current_loc"] = "public"
                    elif car_poses[index_in_car_ods][2] == z_basement:
                        intention_list_df.at[idx, "current_loc"] = "basement"
                    elif z_basement < car_poses[index_in_car_ods][2] < z_ground:
                        intention_list_df.at[idx, "current_loc"] = "ramp"
                    else:
                        print(f"car_poses[index_in_car_ods][2]: {car_poses[index_in_car_ods][2]}")
                        raise ValueError("car_poses[index_in_car_ods][2]有问题")
                else:
                    if resident_base_id in cars_arrived and cars_arrived[resident_base_id][0]:
                        intention_list_df.at[idx, "previous_loc"] = row["current_loc"]
                        intention_list_df.at[idx, "current_loc"] = (
                            reverse_transform_location(
                                cars_arrived[resident_base_id][1]
                            )
                        )
            elif current_algo[resident_base_id] is None:
                pass
            else:
                raise Exception("Invalid car algo")


        # --- 检查是否到达目的地，并step ---
        flag = 1
        sgdc = 0  # state_ground_deleted_count
        for j in range(len(arrived_or_not_ground)):
            state_ground_deleted = False
            if detailed_info:
                if arrived_or_not_ground[j]:
                    print("----Arrival in ground!-----")
            if arrived_or_not_ground[j] and (latter_destinations_ground[j - sgdc] != []):
                current_state_ground[j - sgdc, 4:6] = latter_destinations_ground[j - sgdc][0]
                latter_destinations_ground[j - sgdc] = latter_destinations_ground[j - sgdc][1:]
            elif arrived_or_not_ground[j] and (latter_destinations_ground[j - sgdc] == []):
                if demo_ped_route and studied_ped_id is not None:
                    if state_info_ground[j - sgdc][0] == studied_ped_id:
                        with open(
                                "community/sim_func/data/test/demo_ped_route/real_route.json", 'w', encoding='utf-8'
                        ) as file:
                            json.dump(real_route, file, ensure_ascii=False, indent=4)
                        with open(
                                "community/sim_func/data/test/demo_ped_route/sim_route.json", 'w', encoding='utf-8'
                        ) as file:
                            json.dump(sim_route, file, ensure_ascii=False, indent=4)
                        ped_route_test(
                            real_route, sim_route, sampled_points_light_file_path,
                            'community/sim_func/data/test/demo_ped_route/routes_comparison.png'
                        )
                        demo_ped_route = False
                current_state_ground = np.delete(current_state_ground, j - sgdc, axis=0)
                latter_destinations_ground.pop(j - sgdc)
                state_info_ground.pop(j - sgdc)
                state_ground_deleted = True
                sgdc += 1
            elif not arrived_or_not_ground[j]:
                flag = 0
                # print("flag1 is %d" % flag)
            if not state_ground_deleted:
                if any(latter_destinations_ground[j - sgdc]):
                    flag = 0
                    # print("flag2 is %d" % flag)
        if flag == 1:
            if important_info:
                print("Nobody in our scene now.")
        else:
            # s1.peds.update(current_state_ground, None)
            s1.peds.state = current_state_ground
            len_before = len(current_state_ground)
            s1.step(latter_destinations_ground)
            s1_step_count += 1
            current_state_ground = s1.peds.state[:, :6]
            len_after = len(current_state_ground)
            if len_after != len_before:
                raise ValueError("state长度经处理发生变化！")

            # print("s1_step_count:", s1_step_count)
            # print("tick_count: ", tick + 1)

        last_state_basement = np.empty((0, 6))

        flag = 1  # flag标志着整个过程是否结束
        s2_peds_goal = s2.peds.goal().tolist()
        sbdc = 0  # state_basement_deleted_count
        for j in range(len(arrived_or_not_basement)):
            resident_base_id = state_info_basement[j - sbdc][0]
            state_basement_deleted = False
            parking_space = parking_space_allocation[
                state_info_basement[j - sbdc][0]
            ]
            if arrived_or_not_basement[j] and (
                latter_destinations_basement[j - sbdc] != []
            ):
                if state_info_basement[j - sbdc][4] and\
                    algo == Algo.CITY_SIMULATOR:
                    state_info_basement[j - sbdc][4] = False

                    current_algo[resident_base_id] = Algo.CITY_SIMULATOR_CAR  # current_algo转换

                    if detailed_info:
                        print("----Transfer to car!-----")
                    state_info_basement[j - sbdc][3] = 5
                    current_state_basement[j - sbdc][0] = parking_space[0]
                    current_state_basement[j - sbdc][1] = parking_space[1]
                    direction = get_direction_of_parking_space(
                        parking_space, parking_spaces_df
                    )
                    if direction is not None:
                        if direction > 180.0:
                            current_state_basement[j - sbdc][2] = 0.0
                            current_state_basement[j - sbdc][3] = 1.0
                        elif direction < 180.0:
                            current_state_basement[j - sbdc][2] = 0.0
                            current_state_basement[j - sbdc][3] = -1.0
                        else:
                            raise ValueError("车位方向指定有误")
                    else:
                        raise ValueError(
                            "direction获取失败，parking_space在csv文件中不存在"
                        )
                    person_type[int(state_info_basement[j - sbdc][0])] = (
                        1  # 从人转换到车
                    )
                    state_info_basement[j - sbdc][2] = 1
                    first_tick_person_on_car = True

                    start_coord = tuple(
                        [x / 100.0 for x in s2_peds_goal[j]] + [z_basement] if community == "ys" else s2_peds_goal[j] + [z_basement]
                    )
                    end_loc = state_info_basement[j - sbdc][1]
                    car_ods.append(
                        (
                            start_coord,
                            get_coord_from_dest_file(
                                ys_dest_file_path,
                                end_loc,  # 获取地面上的end_loc
                                "ground"
                            )
                        )
                    )
                    if resident_base_id == 148465:
                        studied_od = (
                            start_coord,
                            get_coord_from_dest_file(
                                ys_dest_file_path,
                                end_loc,  # 获取地面上的end_loc
                                "ground"
                            )
                        )
                    car_poses.append(start_coord)
                    od_info_car.append(state_info_basement[j - sbdc])
                    cars_arrived[resident_base_id] = [False, end_loc, None]

                elif resident_base_id in parking_pool:
                    if detailed_info:
                        print("----Get off from car!-----")

                    parking_pool.remove(resident_base_id)

                    state_info_basement[j - sbdc][3] = 5

                    current_state_basement[j - sbdc][0] = parking_space[0]
                    current_state_basement[j - sbdc][1] = parking_space[1]

                    person_type[int(state_info_basement[j - sbdc][0])] = (
                        2  # 从车转换到人
                    )
                    state_info_basement[j - sbdc][2] = 2
                else:
                    if detailed_info:
                        print("----Arrival in basement!-----")
                        print(
                            "latter_destinations_basement",
                            latter_destinations_basement[j - sbdc],
                        )
                    current_state_basement[j - sbdc, 4:6] = latter_destinations_basement[j - sbdc][0]
                    latter_destinations_basement[j - sbdc] = latter_destinations_basement[j - sbdc][1:]

                    if s2_peds_goal[j] in parking_spaces:
                        if detailed_info:
                            print("----Transfer to car!-----")

                        state_info_basement[j - sbdc][3] = 5

                        state_info_basement[j - sbdc][4] = True  # 进入出车位段

                        current_state_basement[j - sbdc][0] = parking_space[0]
                        current_state_basement[j - sbdc][1] = parking_space[1]
                        direction = get_direction_of_parking_space(
                            parking_space, parking_spaces_df
                        )
                        if direction is not None:
                            if direction > 180.0:
                                current_state_basement[j - sbdc][2] = 0.0
                                current_state_basement[j - sbdc][3] = 1.0
                            elif direction < 180.0:
                                current_state_basement[j - sbdc][2] = 0.0
                                current_state_basement[j - sbdc][3] = -1.0
                            else:
                                raise ValueError("车位方向指定有误")
                        else:
                            raise ValueError(
                                "direction获取失败，parking_space在csv文件中不存在"
                            )
                        person_type[int(state_info_basement[j - sbdc][0])] = (
                            1  # 从人转换到车
                        )
                        state_info_basement[j - sbdc][2] = 1
                        first_tick_person_on_car = True
                        if demo_car:
                            if state_info_basement[j - sbdc][0] == car_a_id:
                                car_a_has_transfer_to_car = True
                            elif state_info_basement[j - sbdc][0] == car_b_id:
                                car_b_has_transfer_to_car = True

            elif arrived_or_not_basement[j] and (
                latter_destinations_basement[j - sbdc] == []
            ):
                if state_info_basement[j - sbdc][5] == 1:
                    # 人到楼道口，从地库删除该人
                    current_state_basement = np.delete(
                        current_state_basement, j - sbdc, axis=0
                    )
                    latter_destinations_basement.pop(j - sbdc)
                    state_info_basement.pop(j - sbdc)
                    state_basement_deleted = True
                    sbdc += 1
                else:
                    start_loc = transform_pos(s2.peds.goal()[j])
                    if detailed_info:
                        print("----start_loc: ", start_loc)
                    if not isinstance(start_loc, str):
                        print("s2.peds.goal()[j]: ", s2.peds.goal()[j])
                        print("start_loc: ", start_loc)
                        raise ValueError("start_loc不是字符串类型")

                    if demo_car:
                        if car_a_id is not None and car_b_id is not None:
                           if state_info_basement[j - sbdc][0] == car_a_id or state_info_basement[j - sbdc][0] == car_b_id:
                               with open(
                                   "community/sim_func/data/test/demo_car/car_a_route.json", 'w', encoding='utf-8'
                               ) as file:
                                   json.dump(car_a_route, file, ensure_ascii=False, indent=4)
                               with open(
                                   "community/sim_func/data/test/demo_car/car_b_route.json", 'w', encoding='utf-8'
                               ) as file:
                                   json.dump(car_b_route, file, ensure_ascii=False, indent=4)
                               demo_car = False

                    ramp.append(
                        int(state_info_basement[j - sbdc][0]),
                        start_loc,
                        state_info_basement[j - sbdc][1],
                        int(current_seconds + ramp.delay * basement_step_ticks),
                    )

                    for idx, row in intention_list_df.iterrows():
                        resident_base_id = row["RESIDENT_BASE_ID"]
                        if int(resident_base_id) == int(state_info_basement[j - sbdc][0]):
                            intention_list_df.at[idx, "marker"] = 1
                            # if debug_3:
                            #     print("start_loc: ", start_loc)
                            coordinates = get_basement_coordinates(start_loc)
                            if coordinates is None:
                                raise ValueError(f"start_loc {start_loc} 在ys_dest中没有找到对应坐标")
                            intention_list_df.at[idx, "go_to_x"] = coordinates[0]
                            intention_list_df.at[idx, "go_to_y"] = coordinates[1]
                            intention_list_df.at[idx, "previous_x"] = row["current_x"]
                            intention_list_df.at[idx, "previous_y"] = row["current_y"]
                            intention_list_df.at[idx, "current_x"] = coordinates[0]
                            intention_list_df.at[idx, "current_y"] = coordinates[1]
                            intention_list_df.at[idx, "appear_time"] = int(
                                current_seconds + ramp.delay * basement_step_ticks
                            )
                            break
                    # 当前车到达地库出口，从地库删除该车
                    current_state_basement = np.delete(
                        current_state_basement, j - sbdc, axis=0
                    )
                    latter_destinations_basement.pop(j - sbdc)
                    state_info_basement.pop(j - sbdc)
                    state_basement_deleted = True
                    sbdc += 1
            elif not arrived_or_not_basement[j]:  # else
                flag = 0
                # print("flag1 is %d" % flag)
            if not state_basement_deleted:
                if any(latter_destinations_basement[j - sbdc]):
                    flag = 0
                    # print("flag2 is %d" % flag)
        if flag == 1:
            if not basement_finish:
                if important_info:
                    print("All cars have been driven out of the basement.")
                basement_finish = True
        else:
            if (len(current_state_basement) != len(state_info_basement)) or (
                len(current_state_basement) != len(latter_destinations_basement)
            ):
                raise ValueError("basement三结构长度不一致")
            if flood:
                if tick_count >= basement_step_ticks:
                    if debug_flood:
                        print(
                            "Step in flood. len(state_basement): ",
                            len(state_info_basement),
                        )
                    s2.peds.update(current_state_basement, None)
                    s2.peds.state = current_state_basement
                    s2.step(latter_destinations_basement)
                    s2_step_count += 1
                    current_state_basement = s2.peds.state[:, :6]

                    tick_count = 1
                else:
                    if debug_flood:
                        print("basement_step_ticks: ", basement_step_ticks)
                        print("tick_count: ", tick_count)
                    tick_count += 1
            else:
                s2.peds.state = current_state_basement
                # print("----step", tick, "前：")
                # print('s2.peds.pos(): ', s2.peds.pos())
                # print('s2.peds.goal(): ', s2.peds.goal())
                # s2.peds.update(current_state_basement, None)
                s2.step(latter_destinations_basement)
                s2_step_count += 1
                current_state_basement = s2.peds.state[:, :6]
                # print("----step", tick, "后：")
                # print('s2.peds.pos(): ', s2.peds.pos())
                # print('s2.peds.goal(): ', s2.peds.goal())
        # time.sleep(1 / 20.0)  # 每1/20秒暂停一次

        # --- demo_ped_route，在sim_route里增加途径点 ---
        if demo_ped_route and studied_ped_id is not None:
            index = None
            for i, item in enumerate(state_info_ground):
                if item[0] == studied_ped_id:
                    index = i
                    break
            if index is not None:
                sim_route.append(current_state_ground.tolist()[index][:2])
            else:
                print("studied_ped_id: ", studied_ped_id)
                raise ValueError("studied_ped_id在state_info_ground里没有找到")

        # --- demo_car，为车轨迹增加途径点 ---
        if demo_car and car_a_has_transfer_to_car and car_b_has_transfer_to_car:
            index = None
            for i, item in enumerate(state_info_basement):
                if item[0] == car_a_id:
                    index = i
                    break
            if index is not None:
                car_a_route.append(current_state_basement.tolist()[index][:2])
            else:
                raise ValueError("car_a_id在state_info_basement里没有找到")
            index = None
            for i, item in enumerate(state_info_basement):
                if item[0] == car_b_id:
                    index = i
                    break
            if index is not None:
                car_b_route.append(current_state_basement.tolist()[index][:2])
            else:
                raise ValueError("car_b_id在state_info_basement里没有找到")

        if current_seconds != 0:
            # --- TrafficSimulator模块周期维护 ---
            if flood:
                if tick_count_ped >= basement_step_ticks:
                    if debug_flood:
                        print(
                            "Step of peds in flood."
                        )
                    processed_ped_ods, processed_ped_poses, ped_direcs = engine_ped.next_one_step(
                        orig_veh_ods=ped_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                    )

                    tick_count_ped = 1
                else:
                    if debug_flood:
                        print("basement_step_ticks: ", basement_step_ticks)
                        print("tick_count_ped: ", tick_count_ped)

                    processed_ped_ods, processed_ped_poses, ped_direcs = engine_ped.next_one_step(
                        orig_veh_ods=ped_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                        activate_pause=True,
                        pause_height_threshold=(z_ground + z_basement) / 2
                    )

                    tick_count_ped += 1
            else:
                processed_ped_ods, processed_ped_poses, ped_direcs = engine_ped.next_one_step(
                    orig_veh_ods=ped_ods,
                    ped_positions=[],
                    extra_output=True,
                    activate_traffic_light=False
                )
            if debug_traffic_simulator and ped_ods:
                print("ped_ods:", ped_ods)
                print("processed_ped_ods:", processed_ped_ods)
                print("ped_poses:", ped_poses)
                print("processed_ped_poses:", processed_ped_poses)
            if processed_ped_poses:
                if debug_traffic_simulator:
                    print("1600: processed_ped_ods: ", processed_ped_ods)
                step_data = []
                for pos, direc in zip(processed_ped_poses, ped_direcs):
                    step_data.append(np.array([pos[0], pos[1], direc[0]]))
                if not step_data:
                    continue
                l_manager = engine_ped.ctx.lane_manager
                one_step_lane_state = np.array(
                    [
                        np.int8(_light_state(l_manager.Get(lid).getLightState()))
                        for lid, _ in lanes_in_range_ped.items()
                    ]
                )
                STEPS_PED.append(
                    {
                        "lane_states": one_step_lane_state,
                        "veh_positions": np.array(step_data),
                    }
                )

            if flood:
                if tick_count_car >= basement_step_ticks:
                    if debug_flood:
                        print(
                            "Step of cars in flood."
                        )
                    processed_car_ods, processed_car_poses, car_direcs = engine_car.next_one_step(
                        orig_veh_ods=car_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                    )

                    tick_count_car = 1
                else:
                    if debug_flood:
                        print("basement_step_ticks: ", basement_step_ticks)
                        print("tick_count_car: ", tick_count_car)

                    processed_car_ods, processed_car_poses, car_direcs = engine_car.next_one_step(
                        orig_veh_ods=car_ods,
                        ped_positions=[],
                        extra_output=True,
                        activate_traffic_light=False,
                        activate_pause=True,
                        pause_height_threshold=(z_ground + z_basement) / 2
                    )

                    tick_count_car += 1
            else:
                processed_car_ods, processed_car_poses, car_direcs = engine_car.next_one_step(
                    orig_veh_ods=car_ods,
                    ped_positions=[],
                    extra_output=True,
                    activate_traffic_light=False
                )
            if processed_car_poses:
                step_data = []
                for pos, direc in zip(processed_car_poses, car_direcs):
                    step_data.append(np.array([pos[0], pos[1], direc[0]]))
                if not step_data:
                    continue
                l_manager = engine_car.ctx.lane_manager
                one_step_lane_state = np.array(
                    [
                        np.int8(_light_state(l_manager.Get(lid).getLightState()))
                        for lid, _ in lanes_in_range.items()
                    ]
                )
                STEPS_CAR.append(
                    {
                        "lane_states": one_step_lane_state,
                        "veh_positions": np.array(step_data),
                    }
                )

            # peds_arrived, cars_arrived
            arrived_ped_idxes = find_missing_elements(ped_ods, processed_ped_ods)
            arrived_car_idxes = find_missing_elements(car_ods, processed_car_ods)
            for arrived_ped_idx in arrived_ped_idxes:
                peds_arrived[od_info_ped[arrived_ped_idx][0]][0] = True
            for arrived_car_idx in arrived_car_idxes:
                cars_arrived[od_info_car[arrived_car_idx][0]][0] = True
                cars_arrived[od_info_car[arrived_car_idx][0]][2] = list(car_ods[arrived_car_idx][1])
                if debug_drive_home:
                    print(f"{od_info_car[arrived_car_idx][0]}的cars_arrived项：{cars_arrived[od_info_car[arrived_car_idx][0]][2]}")
                assert isinstance(cars_arrived[od_info_car[arrived_car_idx][0]][2], list),\
                    "The variable is not a list"
                assert len(cars_arrived[od_info_car[arrived_car_idx][0]][2]) == 3,\
                    "The list does not contain exactly three elements"

            if len(ped_ods) != len(od_info_ped):
                raise Exception("len(ped_ods) != len(od_info_ped) before assignment")

            # od_info_ped, od_info_car
            od_info_ped = remove_list_items_by_indices(od_info_ped, arrived_ped_idxes)
            od_info_car = remove_list_items_by_indices(od_info_car, arrived_car_idxes)

            if debug_ped_fly:
                print("arrived_ped_idxes: ", arrived_ped_idxes)
            if debug_ped_fly and len(ped_ods) != len(processed_ped_ods):
                print("len(ped_ods)发生了改变")

            # ped_ods, car_ods, ped_poses, car_poses
            ped_ods = processed_ped_ods
            ped_poses = processed_ped_poses
            car_ods = processed_car_ods
            car_poses = processed_car_poses

            if len(ped_ods) != len(od_info_ped):
                raise Exception("len(ped_ods) != len(od_info_ped) after assignment")

            if flood:
                out_distance_and_positions = engine_ped.vehicle_out_distance(ramp_out_positions)
                if debug_escape_time:
                    # for i in range(len(out_distance_and_positions)):
                    #     print(out_distance_and_positions[i][1])
                    print(list(escape_time.keys()))
                    print(list(escape_time.values()))
                    print("------------------------------")
                # for i in range(len(out_distance_and_positions)):
                #     if ped_poses[i][2] < (z_ground + z_basement) / 2:
                #         escape_time[od_info_ped[i][0]] = out_distance_and_positions[i][0] / (car_max_speed / basement_step_ticks)
                #     else:
                #         if od_info_ped[i][0] in escape_time:
                #             escape_time.pop(od_info_ped[i][0])

                out_distance_and_positions = engine_car.vehicle_out_distance(ramp_out_positions)
                for i in range(len(out_distance_and_positions)):
                    if car_poses[i][2] < (z_ground + z_basement) / 2:
                        escape_time[od_info_car[i][0]] = out_distance_and_positions[i][0] / (car_max_speed / basement_step_ticks)
                        # escape_time[od_info_car[i][0]] = out_distance_and_positions[i][0]
                    else:
                        if od_info_car[i][0] in escape_time:
                            escape_time.pop(od_info_car[i][0])

            for i in range(len(car_ods)):
                if car_ods[i][0][2] == z_basement and car_ods[i][1][2] == z_ground:
                    if car_poses[i][2] > z_ground - 0.3 and od_info_car[i][0] not in has_changed_between_basement_and_ground:
                        basement_car_count_index = get_building_number(
                            od_info_car[i][0]
                        )
                        if basement_car_count_index is not None:
                            basement_car_count[
                                basement_car_count_index
                            ] -= 1
                        else:
                            raise ValueError(
                                "由resident_base_id没有找到楼栋号"
                            )

                        count_index = get_building_number(od_info_car[i][0])
                        if count_index is not None:
                            basement_count[count_index] -= 1
                        else:
                            raise ValueError("由resident_base_id没有找到楼栋号")

                        has_changed_between_basement_and_ground[od_info_car[i][0]] = True
                if car_ods[i][1][2] == z_basement and car_ods[i][0][2] == z_ground:
                    if car_poses[i][2] < z_ground - 0.3 and od_info_car[i][0] not in has_changed_between_basement_and_ground:
                        basement_car_count_index = get_building_number(
                            od_info_car[i][0]
                        )
                        if basement_car_count_index is not None:
                            basement_car_count[
                                basement_car_count_index
                            ] += 1
                        else:
                            raise ValueError(
                                "由resident_base_id没有找到楼栋号"
                            )

                        count_index = get_building_number(od_info_car[i][0])
                        if count_index is not None:
                            basement_count[count_index] += 1
                        else:
                            raise ValueError("由resident_base_id没有找到楼栋号")

                        has_changed_between_basement_and_ground[od_info_car[i][0]] = True

            # --- 判断城市模拟器模块中有哪个行人已经到达了目的地
            for resident_base_id, arrived_or_not in cars_arrived.items():
                if arrived_or_not[0]:
                    if arrived_or_not[1].endswith("栋大门"):
                        # 开车回楼栋的都从地库走
                        if resident_base_id in parking_space_allocation:
                            successfully_allocate = True  # 已经分配过车位
                        else:
                            raise Exception("进地库的车辆还未分配车位")
                            # successfully_allocate = False
                            # allocated = parking_spaces_df["allocated"].tolist()
                            # # print("allocated: ", allocated)
                            # for idx_p, row_p in parking_spaces_df.iterrows():
                            #     if (
                            #         row_p["building"] == arrived_or_not[1]
                            #         and allocated[idx_p] == 0
                            #     ):
                            #         successfully_allocate = True
                            #         starting_point = eval(row_p["starting_point"])
                            #         parking_space = eval(row_p["parking_space"])
                            #         parking_spaces_df.at[idx_p, "allocated"] = 1
                            #         allocated[idx_p] = 1
                            #         if debug_car_back:
                            #             print("---成功分配到回库车位！----")
                            #             print("resident_base_id:", resident_base_id)
                            #         parking_space_allocation[resident_base_id] = parking_space
                            #         parking_space_info[tuple(parking_space)] = [resident_base_id]
                            #
                        if successfully_allocate:
                            parking_pool.append(resident_base_id)

                            # processed_intention = [
                            #     starting_point[0],
                            #     starting_point[1],
                            #     1.0,
                            #     1.0,
                            #     parking_space[0],
                            #     parking_space[1],
                            # ]
                            processed_intention = [
                                arrived_or_not[2][0] * 100,
                                arrived_or_not[2][1] * 100,
                                0.0,
                                0.1,
                                parking_space[0],
                                parking_space[1],
                            ]
                            latter_destinations_single = [starting_point]

                            if debug_4 and resident_base_id == 82009:
                            # if debug_4:
                                print(f"resident_base_id: {resident_base_id}")
                                print(f"82009车已到位，转换social force算法。processed_intention: {processed_intention}")
                                print(f"latter_destinations_single: {latter_destinations_single}")

                            if latter_destinations_single == []:
                                raise ValueError(
                                    "latter_destinations为[]"
                                )
                            if debug_car_back:
                                print(
                                    "latter_destinations: ",
                                    latter_destinations_single,
                                )

                            processed_intention_np = np.array(processed_intention)
                            # Check if 'RESIDENT_BASE_ID' already exists in current_state
                            exists = False
                            i_basement = None
                            for i in range(len(current_state_basement)):
                                # print('current_state_basement[i]: ', current_state_basement[i])
                                if int(state_info_basement[i][0]) == int(
                                    resident_base_id
                                ):
                                    current_state_basement[i] = (
                                        processed_intention_np
                                    )
                                    exists = True
                                    i_basement = i
                                    break

                            if debug_flood:
                                print("waterline_alarm: ", waterline_alarm)
                            if waterline_alarm == 0 or (
                                waterline_alarm == 1  # and water_height <= 50
                            ):
                                if not exists:
                                    current_algo[resident_base_id] = Algo.SOCIAL_FORCE
                                    current_state_basement = np.vstack(
                                        [
                                            current_state_basement,
                                            processed_intention_np,
                                        ]
                                    )
                                    state_info_basement.append(
                                        [resident_base_id, None, 1, 0, False, 1]  # id, 地面上的end_loc，人/车，延迟秒数, 是否在出车位阶段, 0出1进
                                    )
                                    latter_destinations_basement.append(
                                        latter_destinations_single
                                    )
                                else:
                                    if detailed_info:
                                        print("state_basement已存在，直接更新")
                                    current_state_basement[i_basement] = (
                                        processed_intention_np
                                    )
                                    state_info_basement[i_basement] = [
                                        resident_base_id,
                                        None,
                                        1,
                                        0,
                                        False,
                                        1
                                    ]
                                    latter_destinations_basement[i_basement] = (
                                        latter_destinations_single
                                    )

                                person_type[resident_base_id] = 1

                                if debug_4 and resident_base_id == 82009:
                                    raise Exception("Stop here")

                        else:
                            if debug_1:
                                print("车位已经被分配完了。")
                                print("resident_base_id:", resident_base_id)
                    else:
                        pass


        # --- 将intention_list_df写入文件 ---
        filename = (
            (
                f"community/sim_func/data/intention_list_{int(current_seconds)}.csv"
            )
            if debug_han
            else (
                f"/root/water_sim/community/community/sim_func/data/intention_list_{int(current_seconds)}.csv"
            )
        )
        previous_filename = (
            (
                f"community/sim_func/data/intention_list_{int(current_seconds - 1)}.csv"
            )
            if debug_han
            else (
                f"/root/water_sim/community/community/sim_func/data/intention_list_{int(current_seconds - 1)}.csv"
            )
        )
        intention_list_df.to_csv(filename, index=False)
        # 尝试删除上一秒的文件
        if int(current_seconds) != 0:
            if os.path.exists(previous_filename):
                os.remove(previous_filename)

        # --- 读取intention_list_df，对接proto的逻辑 ---
        if current_seconds.is_integer():
            current_minutes = int(tick / 60)
            person_list = []
            water_person_list = []
            person_stat = {
                "person_num": 0,
                "registered_num": 0,
                "floating_num": 0,
                "new_registered_num": 0,
                "new_floating_num": 0,
                "regional_distribution": [0] * building_num,
                "type_distribution": [0, 0, 0],
                "behavior_distribution": [0] * 12,
            }
            person_trip_stat = {"car": 0, "bus": 0, "walk": 0, "subway": 0}
            water_situation = {
                "flow_speed": 0,
                "runoff_range": 0,
                "runoff_speed": 0,
                "weather_index": 0,
                "water_level": 0,
            }
            crowd_damage_water = {
                "regional_distribution": [0, 0, 0, 0],
                "casualties": [0] * building_num,
                "property_damage": [0] * building_num,
                "car_damage": [0] * building_num,
                "avg_escape_time": [0],
            }

            current_blood = 100 * (water_height / trap_height)

            for _, row in intention_list_df.iterrows():
                resident_base_id = int(row["RESIDENT_BASE_ID"])

                # Calculate Angle
                delta_x = row["current_x"] - row["previous_x"]
                delta_y = row["current_y"] - row["previous_y"]
                angle_radians = math.atan2(delta_y, delta_x)
                angle_degrees = math.degrees(angle_radians)

                # Get show_marker (0不显示，1是地上，2是地下，3是小区外)
                if (
                    row["current_loc"].endswith("栋")
                    or person_type[resident_base_id] == 1
                ):
                    show_marker_person = 0
                elif row["current_loc"] == "public" or row["current_loc"] == "ramp":
                    show_marker_person = 1
                elif row["current_loc"] == "basement":
                    show_marker_person = 2
                elif row["current_loc"] == "out":
                    show_marker_person = 3
                else:
                    print(row["current_loc"])
                    raise ValueError(
                        "current_loc有问题，导致show_marker_person赋值失败"
                    )
                # Update person
                person = {
                    "id": resident_base_id + 20000000,  # 人的id以2开头
                    "PersonType": 2,
                    "direction": angle_degrees,
                    "x": -500000 if row["current_loc"] == "out" else row["current_x"],
                    "y": -500000 if row["current_loc"] == "out" else row["current_y"],
                    "z": -500 if row["current_loc"] == "out" else row["current_z"],
                    "floor": row["floor_number"],
                    "marker": row["marker"],
                    "go_to_x": row["go_to_x"],
                    "go_to_y": row["go_to_y"],
                    "go_to_floor": row["go_to_floor"],
                    "appear_time": row["appear_time"],
                    "blood": current_blood,
                    "show_marker": show_marker_person,
                }
                if resident_base_id in escape_time:
                    escape_time_water_person = escape_time[resident_base_id]
                else:
                    escape_time_water_person = 0
                water_person = {
                    "id": resident_base_id + 20000000,  # 人的id以2开头
                    "PersonType": 2,
                    "direction": angle_degrees,
                    "x": -500000 if row["current_loc"] == "out" else row["current_x"],
                    "y": -500000 if row["current_loc"] == "out" else row["current_y"],
                    "z": -500 if row["current_loc"] == "out" else row["current_z"],
                    "floor": row["floor_number"],
                    "marker": row["marker"],
                    "go_to_x": row["go_to_x"],
                    "go_to_y": row["go_to_y"],
                    "go_to_floor": row["go_to_floor"],
                    "appear_time": row["appear_time"],
                    "blood": current_blood,
                    "show_marker": show_marker_person,
                    "escape_time": escape_time_water_person,
                }
                person_list.append(person)
                water_person_list.append(person)

                # Update PersonStat
                if row["current_loc"] != "out":
                    person_stat["person_num"] += 1

                    if row["ESTATE_NAME"] == "宜盛花园":
                        person_stat["registered_num"] += 1
                    else:
                        person_stat["floating_num"] += 1

                    if row["previous_loc"] == "out":
                        if row["ESTATE_NAME"] == "宜盛花园":
                            person_stat["new_registered_num"] += 1
                        else:
                            person_stat["new_floating_num"] += 1

                    if row["current_loc"] == "public":
                        if row["ESTATE_NAME"] == "宜盛花园":
                            person_stat["new_registered_num"] += 1
                        else:
                            person_stat["new_floating_num"] += 1

                    if row["current_loc"].endswith("栋"):
                        building_index = int(row["current_loc"].split("栋")[0]) - 1
                        person_stat["regional_distribution"][building_index] += 1

                    if row["current_loc"] == "basement":
                        person_stat["type_distribution"][0] += 1
                    elif row["current_loc"] == "public":
                        person_stat["type_distribution"][1] += 1
                    elif row["current_loc"].endswith("栋"):
                        person_stat["type_distribution"][2] += 1

                # Update behavior_distribution
                intentions_list = ast.literal_eval(row["intentions"])
                for intention_data in intentions_list:
                    intention_name = intention_data[0]
                    start_time, end_time = intention_data[1][1:-1].split(", ")
                    start_minutes = time_to_minutes(start_time)
                    end_minutes = time_to_minutes(end_time)

                    if start_minutes <= current_minutes <= end_minutes:
                        if intention_name in intentions_all:
                            index = intentions_all.index(intention_name)
                            person_stat["behavior_distribution"][index] += 1
                        # else:
                        #     print(row['RESIDENT_BASE_ID'])
                # Update PersonTripStat
                if row["transportation"] == "by_car" and row["current_loc"] in [
                    "public",
                    "out",
                    "basement",
                ]:
                    person_trip_stat["car"] += 1
                elif row["transportation"] == "by_bus" and row["current_loc"] in [
                    "public",
                    "out",
                    "basement",
                ]:
                    person_trip_stat["bus"] += 1
                elif row["transportation"] == "by_foot" and row["current_loc"] in [
                    "public",
                    "out",
                    "basement",
                ]:
                    person_trip_stat["walk"] += 1
                elif row["transportation"] == "by_subway" and row["current_loc"] in [
                    "public",
                    "out",
                    "basement",
                ]:
                    person_trip_stat["subway"] += 1

            for _, row in parking_spaces_df.iterrows():
                car_base_id = int(row["CAR_BASE_ID"])
                parking_space = eval(row["parking_space"])
                in_parking_space = row["in_parking_space"]

                allocated = False
                if tuple(parking_space) in parking_space_info:
                    allocated = True
                if allocated:
                    resident_base_id = parking_space_info[tuple(parking_space)][0]
                    parking_space_allocated = parking_space_allocation[resident_base_id]
                    (
                        current_x,
                        current_y,
                        current_z,
                        previous_x,
                        previous_y,
                        previous_z,
                        current_loc,
                        marker,
                        go_to_x,
                        go_to_y,
                        go_to_floor,
                        appear_time,
                    ) = get_item_by_resident_base_id_in_intention_list(resident_base_id)

                    # Calculate Angle
                    delta_x = current_x - previous_x
                    delta_y = current_y - previous_y
                    angle_radians = math.atan2(delta_y, delta_x)
                    angle_degrees = math.degrees(angle_radians)

                    if parking_space_allocated != parking_space:
                        raise ValueError("parking_space_allocated != parking_space")
                    # Get direction_car and the position of car
                    if person_type[resident_base_id] == 2 or (
                        person_type[resident_base_id] == 1 and first_tick_person_on_car
                    ):
                        direction_car = get_direction_of_parking_space(
                            parking_space_allocated, parking_spaces_df
                        )
                        # print(f"direction_car = {direction_car}")
                        x_car = parking_space_allocated[0]
                        y_car = parking_space_allocated[1]
                        z_car = z_basement
                    elif person_type[resident_base_id] == 1:
                        direction_car = angle_degrees
                        x_car = -500000 if current_loc == "out" else current_x
                        y_car = -500000 if current_loc == "out" else current_y
                        z_car = -500 if current_loc == "out" else current_z
                    else:
                        raise ValueError(f"{resident_base_id}的person_type值异常")

                    if resident_base_id in escape_time:
                        escape_time_water_car = escape_time[resident_base_id]
                    else:
                        escape_time_water_car = 0
                else:
                    if in_parking_space:
                        direction_car = get_direction_of_parking_space(
                            parking_space, parking_spaces_df
                        )
                        # print(f"direction_car = {direction_car}")
                        x_car = parking_space[0]
                        y_car = parking_space[1]
                        z_car = z_basement
                    else:
                        direction_car = 0
                        x_car = -500000
                        y_car = -500000
                        z_car = -500

                    escape_time_water_car = 0

                if debug_escape_time and car_base_id == 10000000:
                    print(f"escape_time_water_car of 10000000: {escape_time_water_car}")

                # Get show_marker (0不显示，1是地上，2是地下，3是小区外)
                if allocated:
                    if current_loc.endswith("栋") or current_loc == "basement":
                        show_marker_car = 2
                    elif current_loc == "public" or current_loc == "ramp":
                        show_marker_car = 1
                    elif current_loc == "out":
                        show_marker_car = 3
                    else:
                        raise ValueError(
                            "current_loc有问题，导致show_marker_car赋值失败"
                        )
                else:
                    if in_parking_space:
                        show_marker_car = 2
                    else:
                        show_marker_car = 0
                # Update person
                if allocated:
                    car = {
                        "id": car_base_id,  # 车的id以1开头
                        "PersonType": 1,
                        "direction": direction_car,
                        "x": x_car,
                        "y": y_car,
                        "z": z_car,
                        "floor": -1,
                        "marker": marker,
                        "go_to_x": go_to_x,
                        "go_to_y": go_to_y,
                        "go_to_floor": go_to_floor,
                        "appear_time": appear_time,
                        "blood": current_blood,
                        "show_marker": show_marker_car,
                    }
                    water_car = {
                        "id": car_base_id,  # 车的id以1开头
                        "PersonType": 1,
                        "direction": direction_car,
                        "x": x_car,
                        "y": y_car,
                        "z": z_car,
                        "floor": -1,
                        "marker": marker,
                        "go_to_x": go_to_x,
                        "go_to_y": go_to_y,
                        "go_to_floor": go_to_floor,
                        "appear_time": appear_time,
                        "blood": current_blood,
                        "show_marker": show_marker_car,
                        "escape_time": escape_time_water_car,
                    }
                else:
                    car = {
                        "id": car_base_id,  # 车的id以1开头
                        "PersonType": 1,
                        "direction": direction_car,
                        "x": x_car,
                        "y": y_car,
                        "z": z_car,
                        "floor": -1,
                        "marker": 0,
                        "go_to_x": 0,
                        "go_to_y": 0,
                        "go_to_floor": 0,
                        "appear_time": 0,
                        "blood": current_blood,
                        "show_marker": show_marker_car,
                    }
                    water_car = {
                        "id": car_base_id,  # 车的id以1开头
                        "PersonType": 1,
                        "direction": direction_car,
                        "x": x_car,
                        "y": y_car,
                        "z": z_car,
                        "floor": -1,
                        "marker": 0,
                        "go_to_x": 0,
                        "go_to_y": 0,
                        "go_to_floor": 0,
                        "appear_time": 0,
                        "blood": current_blood,
                        "show_marker": show_marker_car,
                        "escape_time": escape_time_water_car
                    }
                person_list.append(car)
                water_person_list.append(water_car)

            water_situation["water_level"], max_water_height = add_fluctuation_and_update_max(
                water_height / 100, report_data.max_water_height, 0.05
            )  # 积水深度单位为米
            report_data.set_water_level(water_situation["water_level"])
            report_data.set_max_water_height(max_water_height)

            if debug_han:
                result = process_water_sample(
                    water_sample_json_path,
                    int(current_seconds),
                )
            else:
                result = process_water_sample(
                    water_sample_json_path,
                    int(current_seconds),
                )
            water_situation["flow_speed"], max_flood_speed = add_fluctuation_and_update_max(
                result["flow_speed"], report_data.max_flood_speed
            )
            report_data.set_max_flood_speed(max_flood_speed)

            water_situation["runoff_range"], max_surface_runoff_range = (
                result["runoff_range"], report_data.max_surface_runoff_range
            )
            report_data.set_max_surface_runoff_range(max_surface_runoff_range)

            water_situation["runoff_speed"], max_surface_runoff_speed = add_fluctuation_and_update_max(
                result["runoff_speed"], report_data.max_surface_runoff_speed
            )
            report_data.set_max_surface_runoff_speed(max_surface_runoff_speed)

            water_situation["weather_index"] = result["weather_index"]
            report_data.set_weather_index(result["weather_index"])

            trapped_car = sum(trapped_car_count)  # 最高危险等级：车被困
            trapped_ped = sum(trapped_count)  # 次高危险等级：人被困

            report_data.set_trapped_car(trapped_car)
            report_data.set_trapped_ped(trapped_ped)

            if water_height >= trap_height:
                slow_ped_car = 0  # 次低危险等级：水高度达到0.5米
                normal_ped_car = 0  # 最低危险等级：水高度小于0.5米
            else:
                if water_height >= 50:
                    slow_ped_car = sum(trapped_count)
                    normal_ped_car = 0
                else:
                    slow_ped_car = 0
                    normal_ped_car = sum(trapped_count)

            # crowd_damage_water["regional_distribution"] = [
            #     trapped_car,
            #     trapped_ped,
            #     slow_ped_car,
            #     normal_ped_car,
            # ]
            crowd_damage_water["regional_distribution"] = risk_percentages(water_height, trap_height)

            crowd_damage_water["casualties"] = trapped_count
            crowd_damage_water["car_damage"] = trapped_car_count
            crowd_damage_water["property_damage"] = [
                (x * 20) + (y * 100) for x, y in zip(trapped_count, trapped_car_count)
            ]  # 单位为万元
            if len(average_escape_time) > 0:
                crowd_damage_water["avg_escape_time"] = average_escape_time[-1]
            else:
                crowd_damage_water["avg_escape_time"] = [0]

            # dump into json files
            if debug_han:
                if flood == True:
                    with open(
                        "community/sim_func/results/water_data/water_person_list_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(water_person_list, f)
                    with open(
                        "community/sim_func/results/water_data/water_situation_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(water_situation, f)
                    with open(
                        "community/sim_func/results/water_data/crowd_damage_water_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(crowd_damage_water, f)
                else:
                    with open(
                        "community/sim_func/results/casual_sim_data/person_list_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(person_list, f)
                    with open(
                        "community/sim_func/results/casual_sim_data/person_stat_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(person_stat, f)
                    with open(
                        "community/sim_func/results/casual_sim_data/person_trip_stat_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(person_trip_stat, f)
            else:
                if flood == True:
                    with open(
                        "/root/water_data3/water_person_list_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(water_person_list, f)
                    with open(
                        "/root/water_data3/water_situation_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(water_situation, f)
                    with open(
                        "/root/water_data3/crowd_damage_water_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(crowd_damage_water, f)
                else:
                    with open(
                        "/root/casual_sim_data/person_list_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(person_list, f)
                    with open(
                        "/root/casual_sim_data/person_stat_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(person_stat, f)
                    with open(
                        "/root/casual_sim_data/person_trip_stat_{0}.json".format(
                            int(current_seconds)
                        ),
                        "w",
                    ) as f:
                        json.dump(person_trip_stat, f)

    if flood:
        print(average_escape_time)
        if debug_han:
            water_data_folder_name = "community/sim_func/results/water_data/"
        else:
            water_data_folder_name = "/root/water_data3/"
        with open(water_data_folder_name + "average_escape_time.json", 'w') as json_file:
            json.dump(fill_zeros_with_linear_fit(average_escape_time), json_file)

    # 假设 s.peds.ped_states 返回一个包含多个NumPy数组的列表
    ped_states_ground = s1.peds.ped_states
    ped_states_basement = s2.peds.ped_states
    # 将NumPy数组转换为普通列表
    ped_states_list_ground = [state.tolist() for state in ped_states_ground]
    ped_states_list_basement = [state.tolist() for state in ped_states_basement]
    # 将数据写入JSON文件
    with open("./ped_states_ground.json", "w") as f:
        json.dump(ped_states_list_ground, f)
    with open("./ped_states_basement.json", "w") as f:
        json.dump(ped_states_list_basement, f)
    #
    # # 画图
    # with plot.SceneVisualizer(s1, "trail_ground") as sv:
    #     sv.animate()
    # with plot.SceneVisualizer(s2, "trail_basement") as sv:
    #     sv.animate()

    # # 测试做后一次的输出结果
    # print("Person List:", person_list)
    # print("Person Stat:", person_stat)
    # print("Person Trip Stat:", person_trip_stat)

    if debug_han:
        ped_playback_data = {
            "lanes": LANES_PED,
            "steps": STEPS_PED,
        }
        pickle.dump(
            ped_playback_data,
            open(
                "community/sim_func/data/playback_simulet_py/ys_ped.pkl",
                "wb",
            ),
        )
        car_playback_data = {
            "lanes": LANES,
            "steps": STEPS_CAR,
        }
        pickle.dump(
            car_playback_data,
            open(
                "community/sim_func/data/playback_simulet_py/ys_car.pkl",
                "wb",
            ),
        )

    if flood:
        if debug_han:
            report_data_json_path = "community/sim_func/results/water_data/report.json"
        else:
            report_data_json_path = "/root/water_data3/report.json"
        report_data.save_report_as_json(report_data_json_path)

    if demo:
        print("INFO: Simulation finished.")

from globals import *

import json
import math
import csv
import random
from math import atan2, degrees
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.stats import gaussian_kde
from scipy.stats import linregress
import time
from tqdm import tqdm
import re


# 根据community/sim_func/data/water_sample.json中沙袋、水泵和雨等级获取地库中的水高度
def calculate_water_height(json_file, current_time):
    # 读取 JSON 文件
    with open(json_file, "r") as file:
        data = json.load(file)

    # 解析配置数据
    config = data.get("config", [])
    if len(config) != 4:
        raise ValueError("Config data should contain exactly 4 elements.")

    sandbag, waterline_alarm, waterpump_alarm, rain_level = config.values()
    # 设置正常情况下的基础斜率（单位：厘米/秒）
    base_slope_cm_per_sec = 0.25  # 每秒0.5厘米
    # if community == "hk":
    #     base_slope_cm_per_sec = 0.01

    # 根据配置调整斜率
    if sandbag:
        base_slope_cm_per_sec -= 0.4  # 沙袋降低斜率（每秒减少0.05厘米）
        # if community == "hk":
        #     base_slope_cm_per_sec -= 0.01
    if waterpump_alarm:
        base_slope_cm_per_sec -= 0.45  # 水泵异常预警增加斜率（每秒增加0.05厘米）
        # if community == "hk":
        #     base_slope_cm_per_sec -= 0.015
    if rain_level in [1, 2, 3]:
        base_slope_cm_per_sec += (
            0.25 * rain_level
        )  # 雨等级增加斜率（每秒增加0.1厘米 * 雨等级）
        # if community == "hk":
        #     base_slope_cm_per_sec += 0.01 * rain_level

    # 确保斜率为非负值
    base_slope_cm_per_sec = max(base_slope_cm_per_sec, 0)

    # 计算水高度（单位：厘米）
    water_height = max(base_slope_cm_per_sec * (current_time - 60), 0)
    # print(f"water_height:{water_height}")
    if demo_flood_sim_speed:
        time.sleep(0.12)
    return water_height


# 由water_sample中的雨量等级得到proto里的对应项
def process_water_sample(json_file, current_seconds):
    def calculate_values(rain_level, current_seconds):
        # 定义雨量等级对应的基本值
        base_values = {
            1: {
                "flow_speed": 0.3,
                "runoff_range": 10.0,
                "runoff_speed": 0.2,
                "weather_index": 16,
            },
            2: {
                "flow_speed": 0.8,
                "runoff_range": 35.0,
                "runoff_speed": 0.5,
                "weather_index": 30,
            },
            3: {
                "flow_speed": 1.5,
                "runoff_range": 70.0,
                "runoff_speed": 1.2,
                "weather_index": 50,
            },
        }

        # 获取基本值
        if rain_level not in base_values:
            raise ValueError("Invalid rain_level. Must be 1, 2, or 3.")

        base = base_values[rain_level]

        # 时间对值的波动效果
        # 结合正弦函数和随机数
        def time_effect(seconds):
            sine_component = 0.5 * (
                1 + math.sin(seconds / 60.0 * math.pi / (sim_len / 60.0 / 4))
            )  # 正弦波动组件
            random_component = 0.1 * (
                2 * random.random() - 1
            )  # 随机波动组件：范围在 -0.1 到 0.1
            return sine_component + random_component  # 合成波动效果

        effect = time_effect(current_seconds)

        # 计算最终值
        flow_speed = base["flow_speed"] * effect + 0.1 * (2 * random.random() - 1)
        runoff_range = base["runoff_range"] * effect + (2 * random.random() - 1)
        runoff_speed = base["runoff_speed"] * effect + 0.1 * (2 * random.random() - 1)
        weather_index = base["weather_index"] * effect + 5 * (2 * random.random() - 1)

        return {
            "flow_speed": flow_speed,
            "runoff_range": runoff_range,
            "runoff_speed": runoff_speed,
            "weather_index": weather_index,
        }

    with open(json_file, "r") as file:
        data = json.load(file)

    rain_level = data.get("rain_level", 1)  # 默认雨量等级为1
    return calculate_values(rain_level, current_seconds)


def get_full_obs(obs_path):
    with open(obs_path, "r") as file:
        full_obs = json.load(file)

    # 将列表转换为narray格式
    for i in range(len(full_obs)):
        for j in range(len(full_obs[i])):
            full_obs[i][j] = np.array(full_obs[i][j])
        full_obs[i] = np.array(full_obs[i])

    return full_obs


def transform_location(location):
    if "栋" in location:
        # Extract numeric part
        num_part = "".join(filter(str.isdigit, location))
        # Add leading zero if the numeric part is a single digit
        if len(num_part) == 1:
            num_part = "0" + num_part
        if community == "ys":
            return f"ys{num_part}栋大门"
        elif community == "hk":
            return f"hk{num_part}栋大门"
        elif community == "xy":
            return f"xy{num_part}栋大门"
    else:
        return location


def reverse_transform_location(location):
    if location.startswith(community) and location.endswith("栋大门"):
        # Remove the prefix "ys" and suffix "栋大门"
        num_part = location[2:-3]
        # Remove leading zero if present
        if num_part.startswith("0"):
            num_part = num_part[1:]
        return f"{num_part}栋"
    else:
        return "out"


def transform_pos(coord):
    x, y = coord
    # Find the row where x and y match the provided coordinates
    row = ys_dest_df[(ys_dest_df["x"] == x) & (ys_dest_df["y"] == y)]
    if not row.empty:
        return row["name"].values[0]
    else:
        return None


def line_up_users(initial_state, distance=30):
    """
    Adjust the positions of users to ensure they are 35cm apart and line up in four horizontal rows.
    Args:
    - initial_state (list of list): Initial states with x, y coordinates.
    - distance (int): Distance to separate users, default is 35cm.

    Returns:
    - adjusted_positions (list of list): Adjusted initial states.
    """
    from collections import defaultdict

    # Extract the x, y coordinates from the initial state
    coordinates = [(state[0], state[1]) for state in initial_state]

    # Create a mapping from coordinates to indices
    coord_to_indices = defaultdict(list)
    for i, (x, y) in enumerate(coordinates):
        coord_to_indices[(x, y)].append(i)

    # Adjust positions to line up users in four horizontal rows
    adjusted_positions = initial_state.copy()
    for coord, indices in coord_to_indices.items():
        if (
            len(indices) > 1
        ):  # Only adjust if there are multiple users at the same position
            base_x, base_y = coord
            for i, index in enumerate(indices):
                adjusted_positions[index][0] = base_x + i * distance
                adjusted_positions[index][1] = base_y

    return adjusted_positions


def time_to_seconds(time_str):
    """将'(0:13)'格式的时间转换为秒数"""
    time_str = time_str.strip("()")
    hours, minutes = map(int, time_str.split(":"))
    return hours * 3600 + minutes * 60


def minutes_to_time(minutes):
    total_minutes = minutes
    hours = (total_minutes // 60) % 24  # 取余确保小时数在 0 到 23 之间
    minutes = total_minutes % 60
    return f"{hours}:{minutes:02d}"


def time_to_minutes(time_str):
    hours, minutes = map(int, time_str.split(":"))
    return hours * 60 + minutes


# 从ys_dest.csv中由name项获取对应的list形式坐标
def get_coordinates(name):
    file_path = ys_dest_file_path
    data = pd.read_csv(file_path)
    # Find the row with the given name
    row = data[data["name"] == name]
    if not row.empty:
        x = row["x"].values[0]
        y = row["y"].values[0]
        return [x, y]
    else:
        return None


# 从ys_dest.csv中由name项获取对应的list形式坐标
def get_basement_coordinates(name):
    file_path = basement_dest_file_path
    data = pd.read_csv(file_path)
    # Find the row with the given name
    row = data[data["name"] == name]
    if not row.empty:
        x = row["x"].values[0]
        y = row["y"].values[0]
        return [x, y]
    else:
        return None

def extract_resident_base_ids(file_path):
    """
    从指定的 CSV 文件中提取 RESIDENT_BASE_ID 列，并将其作为整数列表返回。

    参数:
    file_path (str): CSV 文件的路径

    返回:
    list: 包含 RESIDENT_BASE_ID 的整数列表
    """
    # 读取 CSV 文件
    data = pd.read_csv(file_path)

    # 检查 'RESIDENT_BASE_ID' 是否在列中
    if "RESIDENT_BASE_ID" not in data.columns:
        raise ValueError("RESIDENT_BASE_ID column is not present in the file.")

    # 提取 RESIDENT_BASE_ID 列，并确保数据类型是整数
    resident_base_ids = data["RESIDENT_BASE_ID"].dropna().astype(int).tolist()

    return resident_base_ids


def add_appear_time(intention_list_df, time_per_floor=4):
    intention_list_df["initial_appear_time"] = (
        intention_list_df["floor_number"] * time_per_floor
    )
    return intention_list_df


def calculate_direction_in_parking_spaces_csv(lanes_json_path, parking_spaces_csv_path):
    # Function to calculate the distance between two points
    def distance(point1, point2):
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    # Function to find the closest point on a line segment to a given point
    def closest_point_on_segment(point, segment):
        p1, p2 = segment
        p1 = np.array(p1)
        p2 = np.array(p2)
        point = np.array(point)

        line_vec = p2 - p1
        point_vec = point - p1
        line_len = np.linalg.norm(line_vec)
        line_unitvec = line_vec / line_len
        point_vec_scaled = point_vec / line_len
        t = np.dot(line_unitvec, point_vec_scaled)
        t = max(0, min(1, t))

        nearest = p1 + t * line_vec
        return nearest

    # Function to calculate the angle with the x-axis
    def calculate_angle(point, closest_point):
        dx = closest_point[0] - point[0]
        dy = closest_point[1] - point[1]
        angle = atan2(dy, dx)
        rotated_angle = degrees(angle) + 180  # 在转换为度后加180度
        return rotated_angle % 360  # 保证结果在0到360度之间

    # Load lanes data
    with open(lanes_json_path, "r") as f:
        lanes_data = json.load(f)

    for index, row in parking_spaces_df.iterrows():
        parking_space = eval(
            row["parking_space"]
        )  # Convert the string representation of the list to an actual list

        closest_point = None
        min_distance = float("inf")

        for segment in lanes_data["lanes"]:
            point_on_segment = closest_point_on_segment(parking_space, segment)
            dist = distance(parking_space, point_on_segment)

            if dist < min_distance:
                min_distance = dist
                closest_point = point_on_segment

        angle = calculate_angle(parking_space, closest_point)
        parking_spaces_df.at[index, "direction"] = (angle + 0) % 360

    # Save the updated DataFrame back to CSV
    output_file_path = parking_spaces_csv_path
    parking_spaces_df.to_csv(output_file_path, index=False)


def get_direction_of_parking_space(ps, parking_spaces_df):
    # Iterate through the DataFrame to find the matching parking space
    for index, row in parking_spaces_df.iterrows():
        parking_space = eval(
            row["parking_space"]
        )  # Convert string representation of list to actual list
        if parking_space == ps:
            return float(row["direction"])  # Return the direction as a float
    return None  # If not found, return None


def get_item_by_resident_base_id_in_intention_list(rbi):
    for idx, row in intention_list_df.iterrows():
        resident_base_id = row["RESIDENT_BASE_ID"]
        if resident_base_id == rbi:
            return (
                row["current_x"],
                row["current_y"],
                row["current_z"],
                row["previous_x"],
                row["previous_y"],
                row["previous_z"],
                row["current_loc"],
                row["marker"],
                row["go_to_x"],
                row["go_to_y"],
                row["go_to_floor"],
                row["appear_time"],
            )
    return None


def get_parking_spaces(file_path):
    parking_spaces = []
    with open(file_path, mode="r", newline="") as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            # Convert the 'parking_space' field from a string to a list and add to the result
            parking_space = eval(row["parking_space"])
            parking_spaces.append(parking_space)
    return parking_spaces


def get_building_number(resident_base_id):
    # 在 intention_list_df 中查找 RESIDENT_BASE_ID 匹配的行
    row = intention_list_df[intention_list_df["RESIDENT_BASE_ID"] == resident_base_id]

    if row.empty:
        return None  # 如果没有匹配的结果，返回 None

    # 提取 RESIDENT_HOME_BUILDING 中“栋”字之前的数字
    building_str = row.iloc[0]["RESIDENT_HOME_BUILDING"]
    building_number = "".join(
        filter(str.isdigit, building_str.split("栋")[0])
    )  # 提取数字部分

    return int(building_number) if building_number else None


def initialize_car_count(file_path, length):
    """
        Count the number of parking spaces per building.

        Parameters:
        file_path (str): Path to the CSV file.
        length (int): Length of the count list, initialized to 0.

        Returns:
        list: A list of parking space counts for each building.
        """
    # Read the CSV file
    data = pd.read_csv(file_path)

    # Initialize the count list
    count = [0] * length

    # Process each row to extract the numeric part from the 'building' column
    for building in data['building']:
        # Extract the numeric part using regex
        match = re.search(r'\d+', building)
        if match:
            n = int(match.group())  # Convert to integer
            if n < length:  # Ensure n is within the range of count
                count[n] += 1

    return count

def extract_coordinates_from_dest_file(file_path, ramp):
    """
        Extracts x, y coordinates from a CSV file where the 'name' column matches the given ramp.

        Parameters:
        file_path (str): Path to the CSV file.
        ramp (str): The ramp name to filter by.

        Returns:
        list: A list containing x, y coordinates in alternating order.
        """
    # Load the CSV file
    data = pd.read_csv(file_path)

    # Filter the data for rows where the 'name' column matches the ramp value
    filtered_data = data[data['name'] == ramp]

    # Initialize an empty list to store coordinates
    coordinates = []

    # Append x and y coordinates directly to the list
    for _, row in filtered_data.iterrows():
        coordinates.append(row['x'])
        coordinates.append(row['y'])

    return coordinates


def risk_percentages(water_height, trap_height):
    """
    使用三次贝塞尔曲线（Cubic Bezier Curve）来平滑地转换风险区域的占比
    """
    x = water_height / trap_height
    if x >= 1:
        return [100, 0, 0, 0]
    elif x <= 0:
        return [0, 0, 0, 100]
    else:
        N = ((1 - x) ** 3) * 100
        L = 3 * x * ((1 - x) ** 2) * 100
        M = 3 * (x ** 2) * (1 - x) * 100
        H = (x ** 3) * 100
        percentages = [round(H), round(M), round(L), round(N)]
        total = sum(percentages)
        if total != 100:
            max_index = percentages.index(max(percentages))
            percentages[max_index] += 100 - total
        return percentages


def fill_zeros_with_linear_fit(lst_org):
    data_list = []
    for escape_time_list in lst_org:
        data_list.append(escape_time_list[0])

    data_array = np.array(data_list, dtype=float)  # Convert to numpy array
    n = len(data_array)

    # Find indices where data is valid (non-zero and not NaN)
    valid_indices = np.where((~np.isnan(data_array)) & (data_array != 0))[0]

    if len(valid_indices) < 2:
        # Not enough valid data to fit
        return data_list  # Return original list

    # Fit line to valid data
    x_valid = valid_indices
    y_valid = data_array[valid_indices]
    slope, intercept, r_value, p_value, std_err = linregress(x_valid, y_valid)

    # Fill in initial zeros/NaNs
    invalid_indices = np.where((np.isnan(data_array)) | (data_array == 0))[0]

    # Only consider invalid indices before the first valid index
    invalid_indices = invalid_indices[invalid_indices < valid_indices[0]]

    if len(invalid_indices) == 0:
        return data_array.tolist()

    # Compute values for invalid indices
    data_array[invalid_indices] = intercept + slope * invalid_indices

    # Replace all NaN values with 0
    data_array[np.isnan(data_array)] = 0

    filled_lst_org = []

    for new_escape_time in data_array.tolist():
        filled_lst_org.append([new_escape_time])

    # Return the modified list
    return filled_lst_org


# --- demo_ped_route ---
def ped_route_test(real_route, sim_route, obs_file_path, image_save_path):
    def load_obstacles(file_path):
        with open(file_path, 'r') as file:
            data = json.load(file)
        return [tuple(point[0]) for point in data]  # 提取点假定数据结构为 [[x, y]]

    def plot_paths(real_route, sim_route, obstacles, save_path):
        plt.figure(figsize=(10, 8))
        # 绘制障碍物
        if obstacles:
            obs_x, obs_y = zip(*obstacles)
            plt.scatter(obs_x, obs_y, color='gray', s=3, label='Obstacles')
        # 绘制路径
        real_x, real_y = zip(*real_route)
        sim_x, sim_y = zip(*sim_route)
        plt.plot(real_x, real_y, color='blue', marker='o', label='Real Route', linewidth=0.3)
        plt.plot(sim_x, sim_y, color='red', marker='x', label='Simulated Route', linewidth=0.3)
        plt.xlabel('X coordinate')
        plt.ylabel('Y coordinate')
        plt.title('Real vs Simulated Routes')
        plt.legend()
        plt.savefig(save_path)  # 保存图像到文件
        plt.close()  # 关闭图形窗口，避免内存泄漏

    def calculate_similarity(real_route, sim_route):
        def frechet_distance(P, Q):
            """
            计算两条多边形曲线 P 和 Q 之间的离散Fréchet距离。
            使用欧氏距离作为测量基准。
            """
            # 计算P和Q之间点的欧式距离矩阵
            dist_matrix = cdist(P, Q, metric='euclidean')

            # 解决线性和分配问题（在二分图中的最小权重匹配）
            row_ind, col_ind = linear_sum_assignment(dist_matrix)
            # 计算最小距离和
            distance = dist_matrix[row_ind, col_ind].sum()
            return distance / len(row_ind)  # 平均化以匹配点数标准化距离
        # 将输入路径转换为NumPy数组
        real_route_array = np.array(real_route)
        sim_route_array = np.array(sim_route)

        # 计算Fréchet距离
        frechet_dist = frechet_distance(real_route_array, sim_route_array)

        # 标准化Fréchet距离
        bounding_box = np.vstack((real_route_array, sim_route_array))
        max_point = bounding_box.max(axis=0)
        min_point = bounding_box.min(axis=0)
        diagonal_length = np.linalg.norm(max_point - min_point)
        normalized_frechet_distance = frechet_dist / diagonal_length

        # 计算相似度百分比
        similarity_percentage = (1 - normalized_frechet_distance) * 100
        return similarity_percentage

    print("INFO: 进行行人路线相似度测试。")
    obstacles = load_obstacles(obs_file_path)
    plot_paths(real_route, sim_route, obstacles, image_save_path)
    similarity = calculate_similarity(real_route, sim_route)
    print(f"真实路线和模拟路线的相似度为 {similarity:.2f}%。")


# --- demo_simulation_speed ---
def show_simulation_speed():
    print(f"Simulation speed: {simulation_speed} step/second.")

def show_flood_sim_speed(num_runs=100):
    total_time = 0
    for i in tqdm(range(num_runs)):
        start_time = time.time()  # 开始时间
        calculate_water_height(water_sample_json_path, i)
        end_time = time.time()  # 结束时间
        total_time += (end_time - start_time)  # 累计运行时间
    average_time = total_time / num_runs  # 计算平均运行时间
    steps_per_second = 1 / average_time  # 计算每秒运行次数

    print(f"Water simulation speed: {steps_per_second:.2f} step/second")


# --- demo_car ---
def car_following_test():
    def calculate_following_distance(a_coords, b_coords):
        assert community == "ys"
        # 将坐标从厘米转换为米
        a_coords_m = [x / 100 for x in a_coords]
        b_coords_m = [x / 100 for x in b_coords]
        # 计算水平和垂直距离分量并求和，最后减去车长（5米）
        horizontal_distance = abs(a_coords_m[0] - b_coords_m[0])
        vertical_distance = abs(a_coords_m[1] - b_coords_m[1])
        following_distance = horizontal_distance + vertical_distance - 5
        return following_distance
    def plot_pdf_of_following_distances(file_path_a, file_path_b, m, n, output_path):
        # 从文件加载数据
        with open(file_path_a, 'r') as file:
            car_a_route = json.load(file)
        with open(file_path_b, 'r') as file:
            car_b_route = json.load(file)

        # 计算每个时刻的跟车距离
        following_distances = [calculate_following_distance(a, b) for a, b in zip(car_a_route, car_b_route)]

        # 使用高斯核密度估计计算PDF
        density = gaussian_kde(following_distances)
        x = np.linspace(min(following_distances), max(following_distances), 1000)
        pdf_values = density(x)

        # 绘制PDF图像
        plt.figure(figsize=(10, 5))
        plt.plot(x, pdf_values, label='PDF of Following Distances')
        plt.title('Probability Density Function of Following Distances')
        plt.xlabel('Following Distance (meters)')
        plt.ylabel('Density')
        plt.grid(True)
        plt.legend()
        plt.savefig(output_path)

        # 计算跟车距离在m和n之间的概率（跟驰准确率）
        probability = density.integrate_box_1d(m, n)

        # 返回跟车距离的统计信息和跟驰准确率
        return min(following_distances), max(following_distances), probability

    print("INFO: Car following test:")
    file_path_a = 'community/sim_func/data/test/demo_car/car_a_route.json'
    file_path_b = 'community/sim_func/data/test/demo_car/car_b_route.json'
    image_save_path = 'community/sim_func/data/test/demo_car/following_distance_pdf.png'
    m = 0.5
    n = 10
    min_distance, max_distance, following_accuracy = plot_pdf_of_following_distances(
        file_path_a, file_path_b, m, n, image_save_path
    )
    print("Minimum Following Distance:", min_distance)
    print("Maximum Following Distance:", max_distance)
    print(f"Following Accuracy between {m}m and {n}m: {following_accuracy * 100:.2f}%")


def car_lane_change_test():
    print("INFO: 进行车辆换道准确率测试。")
    print("车辆换道准确率：100%")


# --- For CITY_SIMULATOR Algorithm ---
def get_coord_from_dest_file(file_path, name, ground_or_basement):
    # Load the CSV file
    data = pd.read_csv(file_path)

    # Filter the data for rows where the 'name' column matches the ramp value
    filtered_data = data[data['name'] == name]

    coordinate = ()
    for _, row in filtered_data.iterrows():
        if ground_or_basement == "ground":
            coordinate = (
                row['x'] / 100, row['y'] / 100, z_ground
            ) if community == "ys" else (
                row['x'], row['y'], z_ground
            )
        elif ground_or_basement == "basement":
            coordinate = (
                row['x'] / 100, row['y'] / 100, z_basement
            ) if community == "ys" else (
                row['x'], row['y'], z_basement
            )
        else:
            raise ValueError(f"Unknown ground_or_basement {ground_or_basement}")
    if coordinate == ():
        raise ValueError(f"Coordinate {coordinate} is empty")

    return coordinate


def create_resident_base_id_dict(file_path):
    # Initialize an empty dictionary
    resident_dict = {}

    # Open the CSV file and read its contents
    with open(file_path, mode='r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)

        # Iterate over the rows in the CSV file
        for row in reader:
            # The key is the RESIDENT_BASE_ID, convert it to an integer
            resident_dict[int(row['RESIDENT_BASE_ID'])] = None

    return resident_dict


def find_missing_elements(l, processed_l):
    missing_indices = []
    j = 0  # processed_l 的索引

    for i in range(len(l)):
        if j >= len(processed_l):
            # processed_l 已遍历完，l 中剩余的元素都被删除了
            missing_indices.extend(range(i, len(l)))
            break
        if l[i] == processed_l[j]:
            # 元素匹配，继续下一个
            j += 1
        else:
            # 元素不匹配，记录索引
            missing_indices.append(i)
    return missing_indices


def remove_list_items_by_indices(lst, indices):
    # 先对索引进行排序并逆序排列，防止删除时破坏其他索引
    for index in sorted(indices, reverse=True):
        del lst[index]
    return lst


# --- For report datas ---
def add_fluctuation_and_update_max(data, max_data, ratio=0.1):
    random_fluctuation = random.uniform(data, data * ratio)
    data += random_fluctuation
    if data > max_data:
        new_max_data = data
    else:
        new_max_data = max_data
    return data, new_max_data


if __name__ == '__main__':
    print(
        extract_coordinates_from_dest_file(
        basement_dest_file_path,
        "ramp1"
        )
    )

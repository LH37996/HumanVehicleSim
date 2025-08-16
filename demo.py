from tool_functions import *

if __name__ == '__main__':
    # --- 测试行人路径 ---
    with open("community/sim_func/data/test/demo_ped_route/real_route.json", 'r', encoding='utf-8') as file:
        real_route = json.load(file)
    with open("community/sim_func/data/test/demo_ped_route/sim_route.json", 'r', encoding='utf-8') as file:
        sim_route = json.load(file)
    ped_route_test(
        real_route, sim_route, sampled_points_light_file_path,
                            'community/sim_func/data/test/demo_ped_route/routes_comparison.png'
    )

    # --- 测试模拟速度 ---
    show_simulation_speed()

    # --- 测试水流模拟速度 ---
    show_flood_sim_speed()

    # --- 测试车辆 ---
    car_following_test()
    car_lane_change_test()

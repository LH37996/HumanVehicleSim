## 项目概述

本项目用于离线生成在常态与洪水场景下的人车轨迹与统计信息。系统基于两套核心运动/交通模型：

- 社会力模型（Social Force）：用于开放空间中行人的微观行为模拟。
- 城市交通模拟器（City Simulator）：用于基于道路网络的人/车按车道出行的微观交通仿真。

两套模型按需切换与协同：在人从地库单元口上车、车从车位行驶到路网上使用Social Force算法，其他场景使用City Simulator算法。仿真每 1/20 秒推进一次，整秒时刻进行批量对象维护与数据落盘。


## 快速开始

### 1) 数据准备

地图、道路网络、意图列表等数据已放在 `community/sim_func/data/` 下（含 ys/hk/xy 多小区，ys就在该文件夹下，hk/xy在对应的子文件夹下），无需改动即可运行默认配置。常用文件：

- `.../data/<community>/*map*.pb`：人/车地图
- `.../data/<community>/*_dest*.csv`：命名点坐标（含坡道与出入口）
- `.../data/basement/*`：地库车位/车道数据
- `.../data/water_sample.json`：洪水场景参数与配置
- `.../data/*intention_list*.csv`：居民意图列表（可由 `community/sim_func/casual_simulation_simulator.py` 生成）


## 运行流程

1) 在 `globals.py` 第 102-104 行设置运行参数：

```python
community = "hk"  # 可选："ys"/"hk"/"xy"
flood = False      # True=洪水场景；False=常态场景
sim_len = 0 * (60 * 60) + 10 * 60 + 0  # 模拟时长（秒）
```

2) 执行主程序：

```bash
python social_force_simulate.py
```

3) 结果输出：

- 若为洪水场景（`flood=True`）：结果保存到 `community/sim_func/results/water_data/`
  - `water_person_list_<t>.json`：t 秒时刻的人/车状态与位置
  - `water_situation_<t>.json`：洪水态势（地表径流、流速、雨强指数等）
  - `crowd_damage_water_<t>.json`：人群伤害/受困评估
  - `average_escape_time.json`：平均逃逸时间序列
  - `report.json`：洪水报告汇总（排涝措施、雨量等级、峰值水位/流速等）

- 若为常态场景（`flood=False`）：结果保存到 `community/sim_func/results/casual_sim_data/`
  - `person_list_<t>.json`、`person_stat_<t>.json`、`person_trip_stat_<t>.json`


## 目录结构要点

- `social_force_simulate.py`：主流程与主循环，包含算法切换、对象维护、数据落盘
- `globals.py`：全局配置、地图加载、仿真引擎初始化（人/车）及常量
- `tool_functions.py`：常用工具函数（时间转换、A*封装、车位与坡道逻辑、洪水参数曲线与统计处理等）
- `community/sim_func/Pysocialforce/`：社会力算法实现
- `community/sim_func/TrafficSimulator/`：路网交通仿真算法实现（`SimuletPy`）
- `community/sim_func/data/`：多小区地图/道路/意图/地库/样本数据
- `community/sim_func/results/`：输出目录（`water_data`、`casual_sim_data`）


## 代码逻辑（主循环与对象维护）

主循环位于 `social_force_simulate.py` 的 `if __name__ == "__main__":` 块中，核心思想是“按时间推进 + 统一维护对象 + 按算法推进一步 + 状态转换与落盘”。关键数据结构按算法来源划分如下：

- 社会力（Social Force）专用：
  - `current_state_ground`：`np.ndarray[n,6]`，地面社会力状态矩阵，行格式为 `[x, y, v_x, v_y, d_x, d_y]`。
  - `current_state_basement`：`np.ndarray[n,6]`，地库社会力状态矩阵，行格式为 `[x, y, v_x, v_y, d_x, d_y]`。
  - `state_info_ground`：`List[List]`，与 `current_state_ground` 按索引一一对应的元信息，元素为：
    - `[resident_base_id: int, end_loc: str, marker: int, delay_seconds: int]`
    - 说明：`marker` 人/车标记（1=车，2=人）；`delay_seconds` 延迟计数（整秒递减）。
  - `state_info_basement`：`List[List]`，与 `current_state_basement` 按索引一一对应的元信息，元素为：
    - `[resident_base_id: int, end_loc_on_ground: Optional[str], marker: int, delay_seconds: int, leaving_parking_stage: bool, trip_direction: int]`
    - 说明：`end_loc_on_ground` 出地库后地面的目标名（可能为 `None`）；`marker` 人/车标记（1=车，2=人）；`delay_seconds` 延迟计数；`leaving_parking_stage` 是否处于“出车位阶段”；`trip_direction` 出入向标记（0=外出，1=回家）。
  - `latter_destinations_ground`：`List[List[List[float,float]]]`，地面社会力后续路标序列，例如 `[[x1,y1], [x2,y2], ...]`。
  - `latter_destinations_basement`：`List[List[List[float,float]]]`，地库社会力后续路标序列。

- 城市模拟器（City Simulator）专用：
  - `ped_ods`：`List[Tuple[start_xyz, end_xyz]]`，行人 OD 队列，元素为 `((x,y,z), (x,y,z))`。
  - `car_ods`：`List[Tuple[start_xyz, end_xyz]]`，车辆 OD 队列，元素为 `((x,y,z), (x,y,z))`。
  - `ped_poses`：`List[Tuple[x,y,z]]`，行人当前位置，按 `ped_ods` 顺序对应。
  - `car_poses`：`List[Tuple[x,y,z]]`，车辆当前位置，按 `car_ods` 顺序对应。
  - `od_info_ped`：`List[List]`，与 `ped_ods`/`ped_poses` 同步的一一对应元信息，元素为：
    - `[resident_base_id: int, end_loc: str, marker: int, delay_seconds: int]`
    - 说明：`resident_base_id` 行人 ID；`end_loc` 目的地名称；`marker` 人/车标记（固定 2=人）；`delay_seconds` 延迟计数（用于统一的整秒调度逻辑）。
  - `od_info_car`：`List[List]`，与 `car_ods`/`car_poses` 同步的一一对应元信息，元素为：
    - `[resident_base_id: int, end_loc: str, marker: int, delay_seconds: int]`
    - 说明：`resident_base_id` 车辆对应住户 ID；`end_loc` 目的地名称（如车行门/楼栋）；`marker` 人/车标记（固定 1=车 或 2=人，依具体上下文而定，代码中以 2 初始化后在切换时更新）；`delay_seconds` 延迟计数。

- 共享/跨模块：
  - `current_algo`：`Dict[int, Algo]`，键为 `RESIDENT_BASE_ID`，值为当前算法来源：
    - `Algo.SOCIAL_FORCE`（社会力）
    - `Algo.CITY_SIMULATOR_PED`（城市模拟器-行人）
    - `Algo.CITY_SIMULATOR_CAR`（城市模拟器-车辆）

主循环关键步骤（每 1/20 秒一个 tick，整秒处触发批处理）：

1. 初始化（tick==0）：
   - 构造 `Simulator`（社会力）各一套：地面 `s1`、地库 `s2`，加载对应障碍物。
   - 读取全局地图/车道与地库、车位、坡道、出入口等元数据。

2. 洪水要素：
   - 若 `flood=True`，按 `water_sample.json` 计算当前水位 `water_height`，更新“地库移动减速倍率”`basement_step_ticks`。
   - 统计并更新报告字段：`water_level`（平均水位）、`max_water_height`、`max_flood_speed`、`max_surface_runoff_range`、`max_surface_runoff_speed`、`weather_index`、`average_escape_time` 等。
   - 当水位超过“受困阈值”（`trap_height`，厘米）时，标记地库人车受困计数。

3. 整秒批处理（`current_seconds.is_integer()`）：
   - 递减 `state_info_*` 中的延迟计数，检查到期项。
   - 遍历 `intention_list_df`，逐意图判断是否到达启动时刻；到时则根据配置 `algo` 与意图的终点类型，选择加入相应队列：
     - 社会力（`Algo.SOCIAL_FORCE`）：
       - 对“地面行人”调用 `a_star_path` 生成 `[x,y,vx,vy,dx,dy]` 初始状态与分段路标，写入 `current_state_ground` 与 `latter_destinations_ground`；`current_algo[id]=SOCIAL_FORCE`。
       - 对“地库行人/车辆进出地库”的情况，使用相同思路写入 `current_state_basement` 或进入坡道/车位流程（详见 4)）。
     - 城市模拟器（`Algo.CITY_SIMULATOR`）：
       - 若终点为“人行门”，作为行人 OD 入队 `ped_ods`，`current_algo[id]=CITY_SIMULATOR_PED`。
       - 若终点为“车行门”，进行车位分配与上车逻辑，作为车辆 OD 入队 `car_ods`，`current_algo[id]=CITY_SIMULATOR_CAR`。

4. 跨层与上下坡道切换（`RampPool`）：

   - 地库到地面通过坡道存在“上坡延迟”。抵达地库端点时将对象暂存于 `RampPool`，在达指定“地面生效秒”后，将其注入地面：

     - 若为车辆：在地面以预定义路径（由 `dest.csv` 中的 `rampN` 与相应 `车行门` 拼接）继续行驶，并重置其 `marker/choose_to_drive` 等意图标记。

     - 若为行人：转为地面社会力或继续车道网络行走，视 `current_algo` 而定。

5. 推进一步（每个 tick）：
   - 城市模拟器：
     - `engine_ped.next_one_step(...)`、`engine_car.next_one_step(...)` 推进基于车道的人/车一小步（会返回处理后的位置与朝向）。
     - 结合 `lane_manager` 可构造每步的车道状态，用于统计或可视化。
   - 社会力模型：
     - `s1.step(latter_destinations_ground)` 推进地面行人一步。
     - `s2.step(latter_destinations_basement)` 推进地库行人一步；若为洪水场景，按 `basement_step_ticks` 降速（例如仅在满足“tick 计数到达倍率阈值”时才执行一步）。

6. 到达与移除、算法切换：
   - 检测对象是否抵达终点/中点，更新其后续路标或将其从当前列表中移除。
   - 当对象完成“上/下车”“进/出地库/坡道”等事件时，在 `current_algo` 中切换算法来源，同时在不同容器之间移动其状态（如从 `ped_ods` 移至 `current_state_*`，或反之）。

7. 数据落盘（整秒）：
   - 常态：`person_list_<t>.json`、`person_stat_<t>.json`、`person_trip_stat_<t>.json`
   - 洪水：`water_person_list_<t>.json`、`water_situation_<t>.json`、`crowd_damage_water_<t>.json`
   - 结束时：输出 `average_escape_time.json` 与 `report.json`

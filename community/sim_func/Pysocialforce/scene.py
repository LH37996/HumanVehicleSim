"""This module tracks the state odf scene and scen elements like pedestrians, groups and obstacles"""
from typing import List
import numpy as np
from community.sim_func.Pysocialforce.utils import stateutils
from globals import state_info_basement, state_info_ground


class PedState:
    """Tracks the state of pedstrains and social groups"""

    def __init__(self, state, groups, config, scene):
        self.default_tau = config("tau", 0.005)  # 反应时间，默认为0.5秒。
        self.step_width = config("step_width", 5)  # 厘米为单位，步长默认一米，即100厘米, 认为1s人行走1m，这里设置成5，即认为每一步时长间隔为1/20s
        self.agent_radius = config("agent_radius", 35)  # 厘米为单位，默认行人半径为35厘米
        self.car_radius = config("car_radius", 95)
        self.max_speed_multiplier_ped = config("max_speed_multiplier", 1.3)  # 最大速度倍数，默认1.3
        self.max_speed_multiplier_car = config("max_speed_multiplier", 3.5)  # 最大速度倍数，默认1.3
        self.scene = scene

        self.max_speeds = None
        self.initial_speeds = None

        self.ped_states = []
        self.group_states = []

        self.update(state, groups)

    def update(self, state, groups):
        self.state = state
        self.groups = groups

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, state):
        tau = self.default_tau * np.ones(state.shape[0]) # n×1
        if state.shape[1] < 7:
            self._state = np.concatenate((state, np.expand_dims(tau, -1)), axis=-1)
        else:
            self._state = state
        if self.initial_speeds is None:
            self.initial_speeds = self.speeds()
        # self.max_speeds = self.max_speed_multiplier * self.initial_speeds  # 初始速度乘上速度乘子即为下一步ped能达到的最大的速度。
        # self.max_speeds = self.max_speeds.clip(0, 2)
        self.initial_speeds = np.array([1.414] * len(self.speeds()))
        self.max_speeds = self.max_speed_multiplier_ped * self.initial_speeds
        for i in range(len(self.speeds())):
            if self.scene == "basement":  # in basement
                if state_info_basement[i][2] == 1:  # car
                    self.max_speeds[i] = self.max_speed_multiplier_car * self.initial_speeds[i]
                elif state_info_basement[i][2] == 2:  # ped
                    self.max_speeds[i] = self.max_speed_multiplier_ped * self.initial_speeds[i]
                else:
                    raise ValueError("state_info_basement[i][2]有问题，人车状态无法确定")
            elif self.scene == "ground":
                if state_info_ground[i][2] == 1:  # car
                    self.max_speeds[i] = self.max_speed_multiplier_car * self.initial_speeds[i]
                elif state_info_ground[i][2] == 2:  # ped
                    self.max_speeds[i] = self.max_speed_multiplier_ped * self.initial_speeds[i]
                else:
                    raise ValueError("state_info_ground[i][2]有问题，人车状态无法确定")
        self.ped_states.append(self._state.copy())

    def get_states(self):
        return np.stack(self.ped_states), self.group_states

    def size(self) -> int:
        return self.state.shape[0]

    def pos(self) -> np.ndarray:
        return self.state[:, 0:2]

    def vel(self) -> np.ndarray:
        return self.state[:, 2:4]

    def goal(self) -> np.ndarray:
        return self.state[:, 4:6]

    def tau(self):
        return self.state[:, 6:7]

    def speeds(self):
        """Return the speeds corresponding to a given state."""
        return stateutils.speeds(self.state)

    def step(self, force, groups=None):
        """Move peds according to forces"""
        def update_positions(next_state, radius, desired_velocity, step_width):
            pair_list = []
            priority_list = []
            car_waiting_ped = []

            def will_collide(current_position, other_positions, radius, move_vector, step_width):
                # 计算预期的新位置
                new_position = current_position + move_vector * step_width

                # 计算移动向量的单位向量
                move_direction = move_vector / np.linalg.norm(move_vector)

                # 设置碰撞判定的角度范围 (60度左右)
                collision_angle = np.radians(60)

                # 检查是否与其他人碰撞
                for pos in other_positions:
                    # 计算两者间的距离
                    distance = np.linalg.norm(new_position - pos[:2])

                    # 如果距离大于两倍半径，则跳过该点
                    if distance > 2 * radius:
                        continue

                    # 计算其他物体与当前物体的向量
                    other_vector = pos[:2] - current_position

                    # 计算其他物体方向与移动方向的夹角
                    other_direction = other_vector / np.linalg.norm(other_vector)
                    angle = np.arccos(np.clip(np.dot(move_direction, other_direction), -1.0, 1.0))

                    # 如果距离小于等于两倍半径，并且夹角在设定范围内，则认为会碰撞
                    if distance <= 2 * radius and angle <= collision_angle:
                        return True

                return False

            def will_collide_with_people(current_position, other_positions, radius, move_vector, step_width, i):
                # 计算预期的新位置
                new_position = current_position + move_vector * step_width

                # 检查是否与其他人碰撞
                for i_other, pos in enumerate(other_positions):
                    if i_other < i:
                        idx = i_other
                    else:
                        idx = i_other + 1
                    if self.scene == "ground":
                        if state_info_ground[idx][2] == 2:  # ped
                            # 计算两者间的距离
                            distance = np.linalg.norm(new_position - pos[:2])
                            # 如果距离小于或等于两倍半径，则认为会碰撞
                            if distance <= radius + 35:
                                car_waiting_ped.append(i)
                                return True
                        elif state_info_ground[idx][2] == 1:  # car with car
                            distance = np.linalg.norm(new_position - pos[:2])
                            if distance <= radius * 2:
                                if [idx, i] in pair_list:
                                    priority_list.append(min(i, idx))
                                else:
                                    pair_list.append([i, idx])
                                return True
                    else:
                        raise ValueError("场景不是ground，函数调用错误")
                return False

            def find_safe_step_width(current_position, other_positions, radius, move_vector, step_width):
                # 初始尝试步长为step_width
                min_step = 0
                max_step = 0  # step_width
                while max_step - min_step > 0.1:  # 可调整精度
                    test_step = (max_step + min_step) / 2
                    if will_collide(current_position, other_positions, radius, move_vector, test_step):
                        max_step = test_step
                    else:
                        min_step = test_step
                return min_step
            for i in range(len(next_state)):
                if self.scene == "basement":  # in basement
                    if state_info_basement[i][3] <= 0:
                        if state_info_basement[i][2] == 2:  # ped
                            next_state[i, 0:2] += desired_velocity[i] * step_width
                            next_state[i, 2:4] = desired_velocity[i]
                        elif state_info_basement[i][2] == 1:  # car
                            current_position = next_state[i, :2]
                            move_vector = desired_velocity[i]

                            # 计算除了当前人以外的其他人的位置
                            other_positions = np.vstack([next_state[:i, :2], next_state[i + 1:, :2]])

                            # 检查是否会碰撞，并找到安全的步长
                            if will_collide(current_position, other_positions, radius, move_vector, step_width):
                                state_info_basement[i][3] = 2
                                safe_step = find_safe_step_width(current_position, other_positions, radius, move_vector,
                                                                 step_width)
                                next_state[i, :2] += move_vector * safe_step
                                next_state[i, 2:4] = move_vector * safe_step / step_width
                            else:
                                next_state[i, :2] += move_vector * step_width
                                next_state[i, 2:4] = move_vector
                        else:
                            raise ValueError(f"state_info_basement[{i}][2]出现意外值")
                    else:
                        next_state[i, 2:4] = 0.0
                elif self.scene == "ground":  # on ground
                    if state_info_ground[i][3] <= 0:
                        if state_info_ground[i][2] == 2:  # ped
                            next_state[i, 0:2] += desired_velocity[i] * step_width
                            next_state[i, 2:4] = desired_velocity[i]
                        elif state_info_ground[i][2] == 1:  # car
                            current_position = next_state[i, :2]
                            move_vector = desired_velocity[i]

                            # 计算除了当前人以外的其他人的位置
                            other_positions = np.vstack([next_state[:i, :2], next_state[i + 1:, :2]])

                            # 检查是否会碰撞，并找到安全的步长
                            if will_collide_with_people(current_position, other_positions, radius, move_vector, step_width, i):
                                state_info_ground[i][3] = 2
                                safe_step = find_safe_step_width(current_position, other_positions, radius, move_vector,
                                                                 step_width)
                                next_state[i, :2] += move_vector * safe_step
                                next_state[i, 2:4] = move_vector * safe_step / step_width
                            else:
                                next_state[i, :2] += move_vector * step_width
                                next_state[i, 2:4] = move_vector
                        else:
                            raise ValueError(f"state_info_basement[{i}][2]出现意外值")
                    else:
                        next_state[i, 2:4] = 0.0
                else:
                    raise ValueError("self.scene既不是basement也不是ground")

            # 强制通行避免死锁
            for priority in priority_list:
                if priority not in car_waiting_ped:
                    next_state[priority, 0:2] += desired_velocity[priority] * step_width
                    next_state[priority, 2:4] = desired_velocity[priority]

            return next_state

        # desired velocity
        # print("----force: ", force)
        desired_velocity = self.vel() + self.step_width * force
        desired_velocity = self.capped_velocity(desired_velocity, self.max_speeds)  # 速度缩放计算。
        # stop when arrived
        desired_velocity[stateutils.desired_directions(self.state)[1] < 0.5] = [0, 0]  # 如果已经到达目的地附近，设置速度为0

        # update state
        next_state = self.state
        # next_state[:, 0:2] += desired_velocity * self.step_width
        # next_state[:, 2:4] = desired_velocity
        next_state = update_positions(next_state, 250, desired_velocity, self.step_width)
        next_groups = self.groups
        if groups is not None:
            next_groups = groups
        self.update(next_state, next_groups)

    # def initial_speeds(self):
    #     return stateutils.speeds(self.ped_states[0])
        
    def random_walk(self, groups=None):
        """Move peds randomly"""
        random_velocity = self.vel() 

        next_state = self.state
        next_state[:, 0:2] += random_velocity * self.step_width
        next_state[:, 2:4] = random_velocity
        next_groups = self.groups
        if groups is not None:
            next_groups = groups
        self.update(next_state, next_groups)
        pass

    def desired_directions(self):
        return stateutils.desired_directions(self.state)[0]

    @staticmethod
    def capped_velocity(desired_velocity, max_velocity):
        """Scale down a desired velocity to its capped speed."""
        desired_speeds = np.linalg.norm(desired_velocity, axis=-1)
        # print("----desired speeds: ", desired_speeds)
        factor = np.minimum(1.0, max_velocity / desired_speeds)
        factor[desired_speeds == 0] = 0.0
        return desired_velocity * np.expand_dims(factor, -1)

    @property
    def groups(self) -> List[List]:
        return self._groups

    @groups.setter
    def groups(self, groups: List[List]):
        if groups is None:
            self._groups = []
        else:
            self._groups = groups
        self.group_states.append(self._groups.copy())

    def has_group(self):
        return self.groups is not None

    # def get_group_by_idx(self, index: int) -> np.ndarray:
    #     return self.state[self.groups[index], :]

    def which_group(self, index: int) -> int:
        """find group index from ped index"""
        for i, group in enumerate(self.groups):
            if index in group:
                return i
        return -1


class EnvState:
    """State of the environment obstacles"""

    def __init__(self, obstacles, resolution=10):
        self.resolution = resolution
        self.obstacles = obstacles

    @property
    def obstacles(self) -> List[np.ndarray]:
        """obstacles is a list of np.ndarray"""
        return self._obstacles

    @obstacles.setter
    def obstacles(self, obstacles):
        """Input an list of (startx, endx, starty, endy) as start and end of a line"""
        if obstacles is None:
            self._obstacles = []
        else:
            self._obstacles = obstacles
            # # in the scenario of yishenghuayuan, we can't directly input the vertex coordinates into the list "obstacles".
            # for startx, endx, starty, endy in obstacles:
            #     samples = int(np.linalg.norm((startx - endx, starty - endy)) * self.resolution)
            #     line = np.array(
            #         list(
            #             zip(np.linspace(startx, endx, samples), np.linspace(starty, endy, samples))
            #         )
            #     )
            #     self._obstacles.append(line)

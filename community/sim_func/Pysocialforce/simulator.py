# coding=utf-8

"""Synthetic pedestrian behavior with social groups simulation according to the Extended Social Force model.

See Helbing and Molnár 1998 and Moussaïd et al. 2010
"""
from community.sim_func.Pysocialforce.utils.config import DefaultConfig
from community.sim_func.Pysocialforce.scene import PedState, EnvState
from community.sim_func.Pysocialforce import forces
import numpy as np
from tqdm import tqdm


class Simulator:
    """Simulate social force model.

    ...

    Attributes
    ----------
    state : np.ndarray [n, 6] or [n, 7]
       Each entry represents a pedestrian state, (x, y, v_x, v_y, d_x, d_y, [tau])
    obstacles : np.ndarray
        Environmental obstacles
    groups : List of Lists
        Group members are denoted by their indices in the state
    config : Dict
        Loaded from a toml config file
    max_speeds : np.ndarray
        Maximum speed of pedestrians
    forces : List
        Forces to factor in during navigation

    Methods
    ---------
    capped_velocity(desired_velcity)
        Scale down a desired velocity to its capped speed
    step()
        Make one step
    """

    def __init__(self, state, scene, groups=None, obstacles=None, config_file=None):
        self.config = DefaultConfig()
        if config_file:
            self.config.load_config(config_file)
        # TODO: load obstacles from config
        self.scene_config = self.config.sub_config("scene")
        # initiate obstacles
        # self.env = [EnvState(obstacles, self.config("resolution", 10.0)) for obstacles in obstacles_list]
        self.env = EnvState(obstacles, self.config("resolution", 10.0))

        # initiate agents
        self.peds = PedState(state, groups, self.config, scene)

        # construct forces
        self.forces = self.make_forces(self.config)

    def make_forces(self, force_configs):
        """Construct forces"""
        force_list = [
            forces.DesiredForce(),
            # forces.SocialForce(),
            forces.ObstacleForce(),
            # forces.PedRepulsiveForce(),
            # forces.SpaceRepulsiveForce(),
        ]
        group_forces = [
            forces.GroupCoherenceForceAlt(),
            forces.GroupRepulsiveForce(),
            forces.GroupGazeForceAlt(),
        ]
        if self.scene_config("enable_group"):
            force_list += group_forces

        # initiate forces
        for force in force_list:
            force.init(self, force_configs)

        return force_list

    def compute_forces(self):
        """compute forces"""
        return sum(map(lambda x: x.get_force(), self.forces))

    # def compute_forces(self):
    #     """compute forces"""
    #     total_force = 0
    #     for force in self.forces:
    #         total_force += force.get_force()
    #     return total_force

    def get_states(self):
        """Expose whole state"""
        return self.peds.get_states()

    def get_length(self):
        """Get simulation length"""
        return len(self.get_states()[0])

    def get_obstacles(self):
        # return self.env[obstacles_index].obstacles
        return self.env.obstacles

    def step_once(self, latter_destinations, i):
        """
        step once
        默认 行人速度1m/s,
        行人状态每s更新20个步长, 也就是说每秒计算20次力, 然后最终位置变化为每20s取一次状态即可。

        每一步都判断是否到达目的地, 如果到达了, 则更改目的ped的目的地。输入参数设置一个目的地坐标列表。
        """

        # if i == 500:
        #     print(self.peds.state)

        # # 每2s更新火灾态势
        # if i % (40) == 0:
        #     time_every_2s = i // 40
        #     print(time_every_2s)
        #     self.env._obstacles.append(fire_obs[time_every_2s])

        self.peds.step(self.compute_forces())

        # # 没到一定的秒数之前设置行人为随机游走
        # fire_alarm_step = 300
        # if i > fire_alarm_step:
        #     self.peds.step(self.compute_forces())
        # else:
        #     self.peds.random_walk()

    def step(self, latter_destinations, n=1):
        """Step n time"""
        flag = 0
        for i in range(n):
            flag = self.step_once(latter_destinations, i)
            if flag:
                print('All agent arrive in destinations')
                break
        return i

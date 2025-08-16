"""Calculate forces for individuals and groups"""
import re
from abc import ABC, abstractmethod

import numpy as np

from community.sim_func.Pysocialforce.potentials import PedPedPotential, PedSpacePotential
from community.sim_func.Pysocialforce.fieldofview import FieldOfView
from community.sim_func.Pysocialforce.utils.config import Config
from community.sim_func.Pysocialforce.utils import stateutils
from community.sim_func.Pysocialforce.utils.logging import logger
from globals import state_info_basement, state_info_ground, community


def camel_to_snake(camel_case_string):
    """Convert CamelCase to snake_case"""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", camel_case_string).lower()


class Force(ABC):
    """Force base class"""

    def __init__(self):
        super().__init__()
        self.scene = None
        self.peds = None
        self.factor_car = 2.0
        self.factor_car_ground = 5.0
        self.factor_ped = 1.0
        self.factor = 1.0
        self.config = Config()

    def init(self, scene, config):
        """Load config and scene"""
        # load the sub field corresponding to the force name from global confgi file
        self.config = config.sub_config(camel_to_snake(type(self).__name__))
        if self.config:
            self.factor = self.config("factor", 1.0)

        self.scene = scene
        self.peds = self.scene.peds

    @abstractmethod
    def _get_force(self) -> np.ndarray:
        """Abstract class to get social forces
            return: an array of force vectors for each pedestrians
        """
        raise NotImplementedError

    def get_force(self, debug=False):
        force = self._get_force()
        if debug:
            logger.debug(f"{camel_to_snake(type(self).__name__)}:\n {repr(force)}")
        return force


class GoalAttractiveForce(Force):
    """accelerate to desired velocity"""

    def _get_force(self):
        F0 = (
            1.0
            / self.peds.tau()
            * (
                np.expand_dims(self.peds.initial_speeds, -1) * self.peds.desired_directions()
                - self.peds.vel()
            )
        )
        return F0 * self.factor_goal


class PedRepulsiveForce(Force):
    """Ped to ped repulsive force"""

    def _get_force(self):
        potential_func = PedPedPotential(
            self.peds.step_width, v0=self.config("v0"), sigma=self.config("sigma"),
        )
        f_ab = -1.0 * potential_func.grad_r_ab(self.peds.state)

        fov = FieldOfView(phi=self.config("fov_phi"), out_of_view_factor=self.config("fov_factor"),)
        w = np.expand_dims(fov(self.peds.desired_directions(), -f_ab), -1)
        F_ab = w * f_ab
        return np.sum(F_ab, axis=1) * self.factor_ped


class SpaceRepulsiveForce(Force):
    """obstacles to ped repulsive force"""

    def _get_force(self):
        if self.scene.get_obstacles() is None:
            F_aB = np.zeros((self.peds.size(), 0, 2))
        else:
            potential_func = PedSpacePotential(
                self.scene.get_obstacles(), u0=self.config("u0"), r=self.config("r")
            )
            F_aB = -1.0 * potential_func.grad_r_aB(self.peds.state)
        return np.sum(F_aB, axis=1) * self.factor


class GroupCoherenceForce(Force):
    """Group coherence force, paper version"""

    def _get_force(self):
        forces = np.zeros((self.peds.size(), 2))
        if self.peds.has_group():
            for group in self.peds.groups:
                threshold = (len(group) - 1) / 2
                member_pos = self.peds.pos()[group, :]
                com = stateutils.center_of_mass(member_pos)
                force_vec = com - member_pos
                vectors, norms = stateutils.normalize(force_vec)
                vectors[norms < threshold] = [0, 0]
                forces[group, :] += vectors
        return forces * self.factor


class GroupCoherenceForceAlt(Force):
    """ Alternative group coherence force as specified in pedsim_ros"""

    def _get_force(self):
        forces = np.zeros((self.peds.size(), 2))
        if self.peds.has_group():
            for group in self.peds.groups:
                threshold = (len(group) - 1) / 2
                member_pos = self.peds.pos()[group, :]
                com = stateutils.center_of_mass(member_pos)
                force_vec = com - member_pos
                norms = stateutils.speeds(force_vec)
                softened_factor = (np.tanh(norms - threshold) + 1) / 2
                forces[group, :] += (force_vec.T * softened_factor).T
        return forces * self.factor


class GroupRepulsiveForce(Force):
    """Group repulsive force"""

    def _get_force(self):
        threshold = self.config("threshold", 0.5)
        forces = np.zeros((self.peds.size(), 2))
        if self.peds.has_group():
            for group in self.peds.groups:
                size = len(group)
                member_pos = self.peds.pos()[group, :]
                diff = stateutils.each_diff(member_pos)  # others - self
                _, norms = stateutils.normalize(diff)
                diff[norms > threshold, :] = 0
                # forces[group, :] += np.sum(diff, axis=0)
                forces[group, :] += np.sum(diff.reshape((size, -1, 2)), axis=1)

        return forces * self.factor


class GroupGazeForce(Force):
    """Group gaze force"""

    def _get_force(self):
        forces = np.zeros((self.peds.size(), 2))
        vision_angle = self.config("fov_phi", 10.0)
        directions, _ = stateutils.desired_directions(self.peds.state)
        if self.peds.has_group():
            for group in self.peds.groups:
                group_size = len(group)
                # 1-agent groups don't need to compute this
                if group_size <= 1:
                    continue
                member_pos = self.peds.pos()[group, :]
                member_directions = directions[group, :]
                # use center of mass without the current agent
                relative_com = np.array(
                    [
                        stateutils.center_of_mass(member_pos[np.arange(group_size) != i, :2])
                        - member_pos[i, :]
                        for i in range(group_size)
                    ]
                )

                com_directions, _ = stateutils.normalize(relative_com)
                # angle between walking direction and center of mass
                element_prod = np.array(
                    [np.dot(d, c) for d, c in zip(member_directions, com_directions)]
                )
                com_angles = np.degrees(np.arccos(element_prod))
                rotation = np.radians(
                    [a - vision_angle if a > vision_angle else 0.0 for a in com_angles]
                )
                force = -rotation.reshape(-1, 1) * member_directions
                forces[group, :] += force

        return forces * self.factor


class GroupGazeForceAlt(Force):
    """Group gaze force"""

    def _get_force(self):
        forces = np.zeros((self.peds.size(), 2))
        directions, dist = stateutils.desired_directions(self.peds.state)
        if self.peds.has_group():
            for group in self.peds.groups:
                group_size = len(group)
                # 1-agent groups don't need to compute this
                if group_size <= 1:
                    continue
                member_pos = self.peds.pos()[group, :]
                member_directions = directions[group, :]
                member_dist = dist[group]
                # use center of mass without the current agent
                relative_com = np.array(
                    [
                        stateutils.center_of_mass(member_pos[np.arange(group_size) != i, :2])
                        - member_pos[i, :]
                        for i in range(group_size)
                    ]
                )

                com_directions, com_dist = stateutils.normalize(relative_com)
                # angle between walking direction and center of mass
                element_prod = np.array(
                    [np.dot(d, c) for d, c in zip(member_directions, com_directions)]
                )
                force = (
                    com_dist.reshape(-1, 1)
                    * element_prod.reshape(-1, 1)
                    / member_dist.reshape(-1, 1)
                    * member_directions
                )
                forces[group, :] += force

        return forces * self.factor


class DesiredForce(Force):
    """Calculates the force between this agent and the next assigned waypoint.
    If the waypoint has been reached, the next waypoint in the list will be
    selected.
    :return: the calculated force
    """

    def _get_force(self):
        relexation_time = self.config("relaxation_time", 2)  #期望力中的松弛时间，表示行人对目标的期望力变化的快慢,默认为0.5
        goal_threshold = self.config("goal_threshold", 20)  #DesiredForce中的目标阈值，默认为0.2m，现在改为20cm，表示行人距离目标多远时认为到达目标。
        pos = self.peds.pos()
        vel = self.peds.vel()
        goal = self.peds.goal()
        direction, dist = stateutils.normalize(goal - pos) #返回每个人归一化后的理想朝向向量，以及没归一化前的X，Y方向向量的范数，即距离。
        force = np.zeros((self.peds.size(), 2)) # 每个人受到的XY方向的力。
        force[dist > goal_threshold] = (
            direction * self.peds.max_speeds.reshape((-1, 1)) - vel.reshape((-1, 2))
        )[dist > goal_threshold, :] # 给还没到达目的地的人计算目的地对人的吸引力
        force[dist <= goal_threshold] = -1.0 * vel[dist <= goal_threshold] #即将到达目的地人受到来自目的地的斥力
        force /= relexation_time #
        # print("-----Desired force: ", force)
        factor = 1.0
        for i in range(len(force)):
            if self.peds.scene == "basement":  # in basement
                if state_info_basement[i][2] == 1:  # car
                    factor = self.factor_car
                elif state_info_basement[i][2] == 2:  # ped
                    factor = self.factor_ped
                else:
                    raise ValueError("state_info_basement[i][2]有问题，人车状态无法确定")
            elif self.scene == "ground":
                if state_info_ground[i][2] == 1:  # car
                    factor = self.factor_car
                elif state_info_ground[i][2] == 2:  # ped
                    factor = self.factor_ped
                else:
                    raise ValueError("state_info_ground[i][2]有问题，人车状态无法确定")
        return force * factor


class SocialForce(Force):
    """Calculates the social force between this agent and all the other agents
    belonging to the same scene.
    It iterates over all agents inside the scene, has therefore the complexity
    O(N^2). A better
    agent storing structure in Tscene would fix this. But for small (less than
    10000 agents) scenarios, this is just fine.
    :return:  nx2 ndarray the calculated force
    """

    def _get_force(self):
        lambda_importance = self.config("lambda_importance", 2.0) #社会力中的重要性参数，表示社会力中各个力模型的权重。
        gamma = self.config("gamma", 0.35) #社会力中的衰减参数，表示社会力随距离变化的程度。
        n = self.config("n", 2)  #社会力中的指数参数，表示社会力随距离变化的非线性程度。
        n_prime = self.config("n_prime", 3)  #社会力中的指数参数，表示社会力随速度变化的非线性程度。

        pos_diff = stateutils.each_diff(self.peds.pos())  # n*(n-1)x2 other - self #其他行人与当前行人的位置差
        diff_direction, diff_length = stateutils.normalize(pos_diff)
        vel_diff = -1.0 * stateutils.each_diff(self.peds.vel())  # n*(n-1)x2 self - other #其他行人与当前行人的速度差
        # print("----pos diff:", pos_diff)
        # print("----vel diff:", vel_diff)

        # compute interaction direction t_ij
        interaction_vec = lambda_importance * vel_diff + diff_direction  # 计算交互方向和交互强度
        interaction_direction, interaction_length = stateutils.normalize(interaction_vec)

        # compute angle theta (between interaction and position difference vector)
        theta = stateutils.vector_angles(interaction_direction) - stateutils.vector_angles(
            diff_direction
        ) #计算角度 theta，表示交互方向和位置差向量之间的夹角。
        # compute model parameter B = gamma * ||D||
        B = gamma * interaction_length
        # print('diff_length: %a' % diff_length)
        # print('B: %a' % B)
        # print('theta: %a' % theta)

        # print("B - np.square(n * B * theta): ", B - np.square(n * B * theta))
        # print("-----theta: ", theta)
        force_velocity_amount = np.exp(-1.0 * diff_length / B - np.square(n_prime * B * theta))
        force_angle_amount = -np.sign(theta) * np.exp(
            -1.0 * diff_length / B - np.square(n * B * theta)
        )
        force_velocity = force_velocity_amount.reshape(-1, 1) * interaction_direction
        force_angle = force_angle_amount.reshape(-1, 1) * stateutils.left_normal(
            interaction_direction
        )

        force = force_velocity + force_angle  # n*(n-1) x 2
        force = np.sum(force.reshape((self.peds.size(), -1, 2)), axis=1)
        # print("-----Social force: ", force)
        return force * self.factor


# class ObstacleForce(Force):
#     """Calculates the force between this agent and the nearest obstacle in this
#     scene.
#     :return:  the calculated force
#     """
#
#     def _get_force(self):
#         sigma = self.config("sigma", 0.2)  # 障碍力中的距离参数，表示障碍力随距离变化的程度。
#         threshold = self.config("threshold", 40) + self.peds.agent_radius  # 障碍力中的阈值，表示障碍力开始生效的距离。默认为20+agent_radius,这里采用更大的阈值
#         force = np.zeros((self.peds.size(), 2))
#         if len(self.scene.get_obstacles()) == 0:
#             return force
#         obstacles = np.vstack(self.scene.get_obstacles())
#         pos = self.peds.pos()
#
#         for i, p in enumerate(pos):
#             diff = p - obstacles
#             directions, dist = stateutils.normalize(diff)
#             # dist = dist - self.peds.agent_radius
#             if np.all(dist >= threshold):
#                 continue
#             dist_mask = dist < threshold
#             directions[dist_mask] *= np.exp(-dist[dist_mask].reshape(-1, 1) / sigma)
#             force[i] = np.sum(directions[dist_mask], axis=0)
#
#         # print("-----Obstacle force: ", force)
#         return force * self.factor


class ObstacleForce(Force):
    """Calculates the force between this agent and the nearest obstacle in this
    scene.
    :return:  the calculated force
    """

    def _get_force(self):
        sigma = self.config("sigma", 0.2)  #障碍力中的距离参数，表示障碍力随距离变化的程度。
        threshold = self.config("threshold", 100) + self.peds.agent_radius  #障碍力中的阈值，表示障碍力开始生效的距离。默认为20+agent_radius,这里采用更大的阈值
        force = np.zeros((self.peds.size(), 2))
        if len(self.scene.get_obstacles()) == 0:
            return force
        obstacles = np.vstack(self.scene.get_obstacles())
        pos = self.peds.pos()

        for i, p in enumerate(pos):
            diff = p - obstacles
            directions, dist = stateutils.normalize(diff)
            # for j in range(len(dist)):
            #     dist[j] = max(dist[j] - self.peds.agent_radius, 1)
            if self.peds.scene == "ground" and state_info_ground[i][2] == 1:
                dist = dist - self.peds.car_radius
            else:
                dist = dist - self.peds.agent_radius
            if np.all(dist >= threshold):
                continue
            dist_mask = dist < threshold
            directions[dist_mask] *= np.exp(-dist[dist_mask].reshape(-1, 1) / sigma)
            force[i] = np.sum(directions[dist_mask], axis=0)

        if self.peds.scene == "basement":  # in basement
            for i in range(self.peds.size()):
                if state_info_basement[i][2] == 1 or (
                    state_info_basement[i][2] == 2 and (community == "hk" or community == "xy")
                ):  # car
                    force[i] = np.zeros(2)  # 地库内车不考虑障碍物力

        # print("-----Obstacle force: ", force)
        factor = 1.0
        for i in range(len(force)):
            if self.peds.scene == "basement":  # in basement
                if state_info_basement[i][2] == 1:  # car
                    factor = self.factor_car
                elif state_info_basement[i][2] == 2:  # ped
                    factor = self.factor_ped
                else:
                    raise ValueError("state_info_basement[i][2]有问题，人车状态无法确定")
            elif self.scene == "ground":
                if state_info_ground[i][2] == 1:  # car
                    factor = self.factor_car_ground
                elif state_info_ground[i][2] == 2:  # ped
                    factor = self.factor_ped
                else:
                    raise ValueError("state_info_ground[i][2]有问题，人车状态无法确定")
        return force * factor

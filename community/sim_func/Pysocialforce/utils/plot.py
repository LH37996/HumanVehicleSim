"""Utility functions for plots and animations."""

from contextlib import contextmanager
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.animation as mpl_animation
    from matplotlib.patches import Circle, Polygon
    from matplotlib.collections import PatchCollection
    from matplotlib import patches, image
except ImportError:
    plt = None
    mpl_animation = None

from .logging import logger
from .stateutils import minmax


@contextmanager
def canvas(image_file=None, **kwargs):
    """Generic matplotlib context."""
    fig, ax = plt.subplots(**kwargs)
    ax.grid(linestyle="dotted")
    ax.set_aspect(1.0, "datalim")
    ax.set_axisbelow(True)

    yield ax

    fig.set_tight_layout(True)
    if image_file:
        fig.savefig(image_file, dpi=300)
    # fig.show()
    plt.close(fig)


@contextmanager
def animation(length: int, movie_file=None, writer=None, **kwargs):
    """Context for animations."""
    fig, ax = plt.subplots(**kwargs)
    fig.set_tight_layout(True)
    ax.grid(linestyle="dotted")
    ax.set_aspect(1.0, "datalim")
    ax.set_axisbelow(True)

    context = {"ax": ax, "update_function": None, "init_function": None}
    yield context

    ani = mpl_animation.FuncAnimation(
        fig,
        init_func=context["init_function"],
        func=context["update_function"],
        frames=length,
        blit=True,
    )
    if movie_file:
        ani.save(movie_file, writer=writer)
    # fig.show()
    plt.close(fig)


class SceneVisualizer:
    """Context for social nav vidualization"""

    def __init__(
        self, scene, output=None, writer="imagemagick", cmap="viridis", agent_colors=None, **kwargs
    ):
        self.scene = scene
        self.states, self.group_states = self.scene.get_states()
        self.cmap = cmap
        self.agent_colors = agent_colors
        self.frames = self.scene.get_length()
        self.output = output
        self.writer = writer
        # self.fire_dynamic = fire_dynamic if fire_dynamic else []

        self.fig, self.ax = plt.subplots(**kwargs)
        self.ax.axis('off')  # 去除坐标轴
        self.ax.grid(False)  # 去除背景网格

        self.ani = None

        self.group_actors = None
        self.group_collection = PatchCollection([])
        self.group_collection.set(
            animated=True,
            alpha=0.2,
            cmap=self.cmap,
            facecolors="none",
            edgecolors="purple",
            linewidth=2,
            clip_on=True,
        )

        self.human_actors = None
        self.human_collection = PatchCollection([])
        self.human_collection.set(animated=True, alpha=0.6, cmap=self.cmap, clip_on=True)

        # self.fire_actors = None
        # self.fire_collection = PatchCollection([])
        # self.fire_collection.set(animated=True, alpha=0.5, clip_on=True)

    def plot(self):
        """Main method for create plot"""
        self.plot_obstacles()
        groups = self.group_states[0]  # static group for now
        if not groups:
            for ped in range(self.scene.peds.size()):
                x = self.states[:, ped, 0]
                y = self.states[:, ped, 1]
                self.ax.plot(x, y, "-o", label=f"ped {ped}", markersize=1)
        else:

            colors = plt.cm.rainbow(np.linspace(0, 1, len(groups)))

            for i, group in enumerate(groups):
                for ped in group:
                    x = self.states[:, ped, 0]
                    y = self.states[:, ped, 1]
                    self.ax.plot(x, y, "-o", label=f"ped {ped}", markersize=2.5, color=colors[i])
        self.ax.legend()
        return self.fig

    def animate(self, sample_gap=10):
        """Main method to create animation"""

        # 采样，减少迭代步数，每步迭代间隔0.5s或许较好。

        self.frames = self.frames // sample_gap
        states = []
        for i in range(self.frames):
            states.append(self.states[sample_gap * i])
        self.states = np.stack(states)

        # 火灾态势间隔2s更新一次

        self.ani = mpl_animation.FuncAnimation(
            self.fig,  # 画布对象
            init_func=self.animation_init, 
            func=self.animation_update,  # 用于更新图片从而产生动态效果的调用函数，在编写时通常会用到set_data等类似的方法，其返回值是一个元素为被更新的图形对象的列表。func可以接受帧数参数num，用来更新每帧图像。
            frames=self.frames,  # 指定动图的帧数，但这个参数类型必须是可迭代的列表等。每次调用func函数对图像进行更新时，接口将自动向func函数提供此时的帧数num
            blit=True,
        )
        return self.ani

    def __enter__(self):
        logger.info("Start plotting.")
        # self.fig.set_tight_layout(True)
        self.ax.grid(linestyle="dotted")
        self.ax.set_aspect("equal")
        self.ax.margins(2.0)
        self.ax.set_axisbelow(True)
        self.ax.set_xlabel("x [m]")
        self.ax.set_ylabel("y [m]")

        plt.rcParams["animation.html"] = "jshtml"

        # x, y limit from states, only for animation
        margin = 2.0
        # xy_limits = np.array(
        #     [minmax(state) for state in self.states]
        # )  # (x_min, y_min, x_max, y_max)
        xy_limits = np.array(
            [minmax(obs) for obs in self.scene.get_obstacles()]
        )  # (x_min, y_min, x_max, y_max)
        xy_min = np.min(xy_limits[:, :2], axis=0) - margin
        xy_max = np.max(xy_limits[:, 2:4], axis=0) + margin
        self.ax.set(xlim=(xy_min[0], xy_max[0]), ylim=(xy_min[1], xy_max[1]))

        # # recompute the ax.dataLim
        # self.ax.relim()
        # # update ax.viewLim using the new dataLim
        # self.ax.autoscale_view()
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        if exception_type:
            logger.error(
                f"Exception type: {exception_type}; Exception value: {exception_value}; Traceback: {traceback}"
            )
        logger.info("Plotting ends.")
        if self.output:
            if self.ani:
                output = self.output + ".gif"
                logger.info(f"Saving animation as {output}")
                self.ani.save(output, writer=self.writer)
            else:
                output = self.output + ".png"
                logger.info(f"Saving plot as {output}")
                self.fig.savefig(output, dpi=300)
        plt.close(self.fig)

    def plot_human(self, step=-1):
        """Generate patches for human
        :param step: index of state, default is the latest
        :return: list of patches
        """
        # states, _ = self.scene.get_states()
        states = self.states
        current_state = states[step]
        # radius = 0.2 + np.linalg.norm(current_state[:, 2:4], axis=-1) / 2.0 * 0.3
        radius = [35] * current_state.shape[0]
        if self.human_actors:
            for i, human in enumerate(self.human_actors):
                # print(current_state[i, :2])
                human.center = current_state[i, :2]
                human.set_radius(300)
                # human.set_radius(radius[i])
        else:
            self.human_actors = [
                Circle(pos, radius=r) for pos, r in zip(current_state[:, :2], radius)
            ]
        self.human_collection.set_paths(self.human_actors)
        if not self.agent_colors:
            self.human_collection.set_array(np.arange(current_state.shape[0]))
        else:
            # set colors for each agent
            assert len(self.human_actors) == len(
                self.agent_colors
            ), "agent_colors must be the same length as the agents"
            self.human_collection.set_facecolor(self.agent_colors)

    # def plot_fire(self, step=-1):
    #     """Generate patches for human
    #     :param step: index of state, default is the latest
    #     :return: list of patches
    #     """
    #     if self.fire_dynamic:
    #         if step % 40 == 0:
    #             fire_time = step // 40
    #             images = []
    #             fire_state = self.fire_dynamic[fire_time]
    #
    #             radius = [10] * fire_state.shape[0]
    #             if self.fire_actors:  # abandon
    #                 for i, fire in enumerate(self.fire_actors):
    #                     fire.center = fire_state[i, :2]
    #                     fire.set_radius(35)
    #                     # human.set_radius(radius[i])
    #             else:
    #                 # img = image.imread('fire.png')
    #
    #                 self.fire_actors = [
    #                 Circle(pos, radius=r) for pos, r in zip(fire_state[:, :], radius)
    #             ]
    #             self.fire_collection.set_paths(self.fire_actors)
    #
    #             self.fire_collection.set_facecolor('red')
    #             # if not self.agent_colors:
    #             #     self.fire_collection.set_array(np.arange(fire_state.shape[0]))
    #             # else:
    #             #     # set colors for each agent
    #             #     assert len(self.fire_actors) == len(
    #             #         self.agent_colors
    #             #     ), "agent_colors must be the same length as the agents"
    #             #     self.fire_collection.set_facecolor(self.agent_colors)

    def plot_groups(self, step=-1):
        """Generate patches for groups
        :param step: index of state, default is the latest
        :return: list of patches
        """
        # states, group_states = self.scene.get_states()
        states = self.states
        group_states = self.group_states
        current_state = states[step]
        current_groups = group_states[step]
        if self.group_actors:  # update patches, else create
            points = [current_state[g, :2] for g in current_groups]
            for i, p in enumerate(points):
                self.group_actors[i].set_xy(p)
        else:
            self.group_actors = [Polygon(current_state[g, :2]) for g in current_groups]

        self.group_collection.set_paths(self.group_actors)

    def plot_obstacles(self, ani = 0):
        # len_fire_obs = len(self.fire_dynamic)
        # if ani:
        #     obs = self.scene.get_obstacles()[: - len_fire_obs]
        # else:
        obs = self.scene.get_obstacles()
        for s in obs:
            # self.ax.plot(s[:, 0], s[:, 1], "-o", color="black", markersize=2.5)
            self.ax.scatter(s[:, 0], s[:, 1], s = 0.00001, color="black")
        # if ani:
    def animation_init(self): # 初始静态图形的绘制
        self.plot_obstacles(ani= 1)
        self.ax.add_collection(self.group_collection)
        self.ax.add_collection(self.human_collection)
        # self.ax.add_collection(self.fire_collection)

        #return (self.group_collection, self.human_collection, self.fire_collection)
        return (self.group_collection, self.human_collection)


    def animation_update(self, i):
        self.plot_groups(i)
        self.plot_human(i)
        # self.plot_fire(i)
        #return (self.group_collection, self.human_collection, self.fire_collection)
        return (self.group_collection, self.human_collection)

# 生成用于simulet-ui(https://git.fiblab.net/sim/simulet-ui)的回放文件
import logging
import os
import pickle
import random

import numpy as np
import pycityproto.city.map.v2.map_pb2 as mapv2
from mosstool.type import Map

from .entity.entitytype import LightState
from .simulet import SimuletPy

TEST_VEH_NUM = 100
TEST_STEP_NUM = 800


def _light_state(l: LightState) -> int:
    if l == LightState.RED:
        return 2
    else:
        return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    with open("./data/map.pb", "rb") as f:
        pb = Map()
        pb.ParseFromString(f.read())
    random.seed(0)
    pb_lanes_dict = {i.id: i for i in pb.lanes}
    lanes_in_range = {
        l.id: {"xys": [[one.x, one.y] for one in l.center_line.nodes]}
        for _, l in pb_lanes_dict.items()
    }
    LANES = [np.array(l["xys"]) for _, l in lanes_in_range.items()]
    HAS_Z_LANES = [
        np.array([[one.x, one.y, one.z] for one in l.center_line.nodes])
        for _, l in pb_lanes_dict.items()
    ]
    HAS_Z_ROAD_D_LANES = [
        np.array([[one.x, one.y, one.z] for one in l.center_line.nodes])
        for _, l in pb_lanes_dict.items()
        if l.type == mapv2.LANE_TYPE_DRIVING and l.parent_id < 3_0000_0000
    ]
    STEPS = []
    # 构建测试OD对
    all_test_ods = []
    for _ in range(TEST_VEH_NUM):
        _s_l, _e_l = random.sample(HAS_Z_LANES, k=2)
        all_test_ods.append([_s_l[0], _e_l[-1]])
    first_ods, second_ods = (
        all_test_ods[: TEST_VEH_NUM // 2],
        all_test_ods[TEST_VEH_NUM // 2 :],
    )
    ODS = first_ods
    # 开始模拟
    engine = SimuletPy(pb, dt=0.2)
    for step in range(TEST_STEP_NUM):
        if step == TEST_STEP_NUM // 2:
            ODS += second_ods
        ODS, poses, direcs = engine.next_one_step(  # type:ignore
            orig_veh_ods=ODS,
            ped_positions=[],
            extra_output=True,
        )
        assert len(ODS) == len(poses) == len(direcs)
        step_data = []
        for pos, direc in zip(poses, direcs):
            step_data.append(np.array([pos[0], pos[1], direc[0]]))
        if not step_data:
            continue
        l_manager = engine.ctx.lane_manager
        one_step_lane_state = np.array(
            [
                np.int8(_light_state(l_manager.Get(lid).getLightState()))
                for lid, _ in lanes_in_range.items()
            ]
        )
        STEPS.append(
            {
                "lane_states": one_step_lane_state,
                "veh_positions": np.array(step_data),
            }
        )
    playback_data = {
        "lanes": LANES,
        "steps": STEPS,
    }
    pickle.dump(
        playback_data,
        open(
            os.path.join(
                "./data/",
                f"playback_simulet_py.pkl",
            ),
            "wb",
        ),
    )

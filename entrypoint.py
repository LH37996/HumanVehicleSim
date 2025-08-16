#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import asyncio
import pandas as pd
import math
import json
import ast
import os
import logging
from community.sim_func.casual_simulation_simulator import get_intention_list

import yaml

from community.client import OutputClient
from community.sim import Sim

LOG_INTERVAL = 1
STEP_INTERVAL = 1


def parse_args():
    parser = argparse.ArgumentParser(description="the config of cognition interface")
    parser.add_argument(
        "--sidecar", type=str, default="localhost:51901", help="the sidecar address"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/example.yaml",
        help="the config file path",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="sim",
        help="130 residents",
    )
    args = parser.parse_args()
    return args


def minutes_to_time(minutes):
    total_minutes = minutes
    hours = (total_minutes // 60) % 24  # 取余确保小时数在 0 到 23 之间
    minutes = total_minutes % 60
    return f"{hours}:{minutes:02d}"


def time_to_minutes(time_str):
    hours, minutes = map(int, time_str.split(':'))
    return hours * 60 + minutes

async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(funcName)s] [%(asctime)s] [%(levelname)s] %(message)s",
    )
    args = parse_args()
    # config_path = os.path.join(os.path.dirname(__file__), args.config)
    # with open(config_path) as f:
    #     config = yaml.safe_load(f)
    # logging.info(f"system config: {config}")

    output_client = OutputClient(args.sidecar)
    # init_res = server.init()

    intention_list_full = get_intention_list()

    step_control = 0
    total = 50
    intentions = ["go to work", "go home", "eat", "do shopping", "do sports", "excursion", "leisure or entertainment",
                  "go to sleep", "medical treatment", "handle the trivialities of life",
                  "banking and financial services",
                  "cultural institutions and events"]

    sim = Sim(
        args.sidecar,
        start_step=step_control,
        sim_step=step_control + total,
    )
    logging.info(f"init success")

    exit(0)


if __name__ == "__main__":
    asyncio.run(main())

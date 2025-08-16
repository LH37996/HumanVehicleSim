import random
import pandas as pd
from multiprocessing import Pool, Manager, Lock
import logging
import joblib
import os
import matplotlib.pyplot as plt
from pathlib import Path

from .utils import *
from .config import *


class SpreadModel:
    def __init__(self, simulate_area, time_interval, spread_time, posp,
                 emotion_decay_period, stop_tweeting_period, simple_or_llm, starting_epoch=0, saved_data_dir=None,
                 initial_user_path=''):
        self.simulate_data = get_simulate_area_data(simulate_area)
        simulate_users = self.simulate_data['resident_base_id'].tolist()
        self.message_pool = build_message_pool(initial_user_path, simulate_users)
        self.profile_pool = get_profile_pool(self.simulate_data)
        self.epochs = int(spread_time / time_interval)
        self.emotion_decay_period = emotion_decay_period
        self.stop_tweeting_period = stop_tweeting_period
        self.simple_or_llm = simple_or_llm
        self.posp = posp
        self.output_dir = f"results/output_s{self.emotion_decay_period}_m{self.stop_tweeting_period}_p{str(self.posp).replace('.', '')}_e{spread_time}_sl{self.simple_or_llm}"
        self.starting_epoch = starting_epoch
        os.makedirs(self.output_dir, exist_ok=True)
        self.users = generate_user_info(self, self.simulate_data)
        if starting_epoch > 0 and saved_data_dir is not None:
            self.load_saved_data(starting_epoch, saved_data_dir)
        else:
            self.total_side = []
            self.num_users_with_messages = []

    def load_saved_data(self, starting_epoch, saved_data_dir):
        self.starting_epoch = starting_epoch
        message_pool_file = Path(saved_data_dir) / f"message_pool_{starting_epoch}.json"

        with open(message_pool_file, 'r', encoding='utf-8') as json_file:
            message_pool = json.load(json_file)
            self.message_pool.update({int(user_id): messages for user_id, messages in message_pool.items()})

        side_file = Path(saved_data_dir) / f"side_{starting_epoch}.json"
        with open(side_file, 'r', encoding='utf-8') as json_file:
            side_data = json.load(json_file)
            for user in self.users:
                if str(user.user_id) in side_data:
                    user.profile['side'] = side_data[str(user.user_id)]

        # 加载 total_side 和 num_users_with_messages
        total_side_file = Path(saved_data_dir) / f"total_side.txt"
        with open(total_side_file, 'r') as file:
            self.total_side = [int(line.strip()) for line in file.readlines()]

        num_users_with_messages_file = Path(saved_data_dir) / f"num_users_with_messages.txt"
        with open(num_users_with_messages_file, 'r') as file:
            self.num_users_with_messages = [int(line.strip()) for line in file.readlines()]

    def get_node_ids_of_message_pool_users(self):
        node_ids = []
        for user_id, messages in self.message_pool.items():
            if messages:  # Check if the messages list is not empty
                node_ids.append(user_id)
        return node_ids

    def simulate_spread(self):
        num = 0
        for key in self.message_pool.keys():
            num += len(self.message_pool[key])
        print(num)

        message_pool_user_counts = []
        posp = self.posp
        for epoch in range(self.starting_epoch, self.epochs):
            message_pool_node_ids = self.get_node_ids_of_message_pool_users()
            message_pool_user_count = len(message_pool_node_ids)
            logging.info(f"Number of users who have posted messages: {message_pool_user_count}")
            message_pool_user_counts.append(message_pool_user_count)

            with open('message_pool_user_counts.txt', 'w') as file:
                file.writelines(f"{count}\n" for count in message_pool_user_counts)
            build_intention(self, epoch)
            mobility_generation(self,epoch)
            information_spread(self, message_pool_node_ids, epoch, posp)

            self.num_users_with_messages.append(len([user for user in self.users if
                                                     user in self.message_pool and self.message_pool[user]]))
            self.save_data(epoch)
            print('{1} users received the message in epoch {0}'.format(epoch, self.num_users_with_messages[-1]))

        self.message_pool = dict(self.message_pool)
        message_pool_str_keys = {str(key): value for key, value in self.message_pool.items()}

        # Save to JSON file.
        with open('nmp.json', 'w', encoding='utf-8') as json_file:
            json.dump(message_pool_str_keys, json_file, ensure_ascii=False)

        num = 0
        for key in self.message_pool.keys():
            num += len(self.message_pool[key])
        print(num)

    def save_data(self, epoch):
        # 保存 message_pool
        message_pool_file = os.path.join(self.output_dir, f"message_pool_{epoch}.json")
        with open(message_pool_file, 'w', encoding='utf-8') as json_file:
            json.dump(dict(self.message_pool), json_file, ensure_ascii=False)

        num_users_with_messages_file = os.path.join(self.output_dir, "num_users_with_messages.txt")
        with open(num_users_with_messages_file, 'w') as file:
            file.writelines(f"{num}\n" for num in self.num_users_with_messages)


if __name__ == '__main__':
    time_interval = 1
    spread_time = 20
    posp = 0.1
    emotion_decay_period = 2
    stop_tweeting_period = 6
    simple_or_llm = 0 # 0是用simple
    if community == "ys":
        simulate_area = "宜盛花园"
    elif community == "hk":
        simulate_area = "湖口小区"
    elif community == "xy":
        simulate_area = "杏园小区"
    else:
        raise ValueError("Community must be either 'ys' or 'hk' or 'xy")

    starting_epoch = 0  # 假设我们从第10个epoch开始
    saved_data_dir = "results"  # 保存数据的文件夹
    spread_model = SpreadModel(simulate_area=simulate_area,
                               time_interval=time_interval,
                               spread_time=spread_time,
                               posp=posp,
                               emotion_decay_period=emotion_decay_period,
                               stop_tweeting_period=stop_tweeting_period,
                               simple_or_llm=simple_or_llm,
                               starting_epoch=starting_epoch,
                               saved_data_dir=saved_data_dir
                               )
    spread_model.simulate_spread()

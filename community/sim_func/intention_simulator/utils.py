import csv
from itertools import combinations
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET
import pandas as pd
from tqdm import *
import pickle as pkl
import json
import numpy as np
import pandas as pd
import networkx as nx
import random
import time
import logging
import os

from .config import *


def LLM_willing_tweet(profile: dict, message_list: list):
    pass
    return 0


def simple_willing_tweet(profile: dict, message_list: list):
    return '是'


def LLM_update_profile(profile: dict, message_list: list):
    pass
    return 0


def simple_update_profile(profile: dict, message_list: list):
    return 0


class User:
    def __init__(self, user_id, profile, emotion_decay_period, stop_tweeting_period,
                 simple_or_llm):
        self.user_id = user_id
        self.profile = profile
        self.profile['first_message_epoch'] = None
        self.emotion_decay_period = emotion_decay_period
        self.stop_tweeting_period = stop_tweeting_period
        self.simple_or_llm = simple_or_llm
        self.eventNum = getEventNum()
        self.intention_list = []
        self.intention_until = '00:00'
        self.next_place = ''
        self.now_place = self.profile['building_name'] # initialize at home
        self.can_drive = False
        self.drive = False

    def update_profile(self, message_pool, epoch):
        message_list = [message_pool[user] for user in self.message_index if user in message_pool]
        if not self.profile['first_message_epoch'] and message_list != []:
            self.profile['first_message_epoch'] = epoch
        message_pool[self.user_id] = ['message']
        return self.profile

    def willing_tweet(self, message_pool, epoch):
        message_list = [message_pool[user] for user in self.message_index if user in message_pool]
        if self.profile['first_message_epoch'] and epoch - \
                self.profile['first_message_epoch'] > (self.stop_tweeting_period + 2):
            return "否"
        if self.simple_or_llm == 0:
            w = simple_willing_tweet(self.profile, message_list)
        else:
            w = LLM_willing_tweet(self.profile, message_list)
        # print(w)
        return w

    def toggle_drive(self):
        # 有 1/3 的概率将 self.drive 设置为 True
        age = 2024 - self.profile['birth_date']
        if age >= 18:
            self.can_drive = True
        if self.can_drive and random.random() < 1 / 3:
            self.drive = True


def generate_user_info(self, simulate_data: pd.DataFrame):
    users = {}
    for _, user_info in simulate_data.iterrows():
        user_id = int(user_info['resident_base_id'])
        profile = user_info.to_dict()
        profile.pop('resident_base_id')
        user = User(user_id, profile, self.emotion_decay_period, self.stop_tweeting_period,
                    self.simple_or_llm)
        users[user_id] = user
    return users


def get_simulate_area_data(simulate_area: str):
    # con = psycopg2.connect(database="postgres", user="postgres", password="7VXsHuOhEYFPTPjh", host="rl1.fiblab.tech",
    #                        port="5432")
    # # 从database中导入
    # sql_query = "SELECT * FROM user_information WHERE estate_name = '{0}';".format(simulate_area)
    # simulate_data = pd.read_sql_query(sql_query, con)
    # con.close()

    # 从CSV中导入
    current_script_path = os.path.abspath(__file__)
    parent_path = os.path.dirname(current_script_path)
    data_folder_path = (
        os.path.join(parent_path, f'{community}/')
        if community ==  "ys"
        else os.path.join(parent_path, f'data/{community}/')
    )
    csv_file_path = os.path.join(data_folder_path, f'{community}_selected_130_residents.csv')
    data = pd.read_csv(csv_file_path)
    simulate_data = data[data['estate_name'] == simulate_area]
    return simulate_data


# def build_message_pool(initial_user_path: str, simulate_users):
#     if not initial_user_path == '':
#         with open(initial_user_path, 'r') as json_file:
#             data = json.load(json_file)
#             message_pool = {int(key): value for key, value in data.items()}
#     else:
#         initial_user = random.sample(simulate_users, 10)
#         message_pool = {}
#         for user in simulate_users:
#             if user in initial_user:
#                 message_pool[int(user)] = ['message']
#             else:
#                 message_pool[int(user)] = []
#     return message_pool


def build_message_pool(initial_user_path: str, simulate_users):
    if not initial_user_path == '':
        with open(initial_user_path, 'r') as json_file:
            data = json.load(json_file)
            message_pool = {int(key): value for key, value in data.items()}
    else:
        # 检查simulate_users的长度是否大于或等于10
        if len(simulate_users) >= 10:
            initial_user = random.sample(simulate_users, 10)
        else:
            # 如果不够10个，就使用所有的simulate_users作为initial_user
            initial_user = simulate_users[:]

        message_pool = {}
        for user in simulate_users:
            if user in initial_user:
                message_pool[int(user)] = ['message']
            else:
                message_pool[int(user)] = []
    return message_pool


def get_profile_pool(simulate_data: pd.DataFrame):
    profile_pool = {}
    for _, line in simulate_data.iterrows():
        key = int(line['resident_base_id'])
        # 打好标签的低级属性
        value = line.to_dict()
        value.pop('resident_base_id')
        profile_pool[key] = value

    return profile_pool


def getTimeDistribution():
    current_script_path = os.path.abspath(__file__)
    parent_path = os.path.dirname(current_script_path)
    data_folder_path = (
        os.path.join(parent_path, f'{community}/')
        if community == "ys"
        else os.path.join(parent_path, f'data/{community}/')
    )
    pkl_file_path = os.path.join(data_folder_path, 'timeDistribution_Event.pkl')
    file = open(pkl_file_path, 'rb')
    timeDistribution_Event = pkl.load(file)
    timeDistribution_Event['banking and financial services'] = timeDistribution_Event['handle the trivialities of life']
    timeDistribution_Event['cultural institutions and events'] = timeDistribution_Event[
        'handle the trivialities of life']
    return timeDistribution_Event


def getEventNum():
    '''
    sample from real distributions
    '''
    value = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    prob = [0.2266657982153325, 0.42213248225102584, 0.14472741483749105, 0.10851299420308734, 0.04604963199374715,
            0.024946264573698952, 0.011789226861199766, 0.006839054256497101, 0.004559369504331401,
            0.0017586139516706832, 0.0011072754510519118, 0.0003256692503093858, 0.00013026770012375432,
            0.00026053540024750864, 0.00019540155018563148]
    index = list(range(len(value)))
    sample = np.random.choice(index, size=1, p=prob)
    return value[sample[0]]


def llm_generate_intention():
    return 0


def simple_generate_intention():
    intentions = ["go to work",
                  "go home",
                  "eat",
                  "do shopping",
                  "do sports",
                  "excursion",
                  "leisure or entertainment",
                  "go to sleep",
                  "medical treatment",
                  "handle the trivialities of life",
                  "banking and financial services",
                  "cultural institutions and events"]
    intention = random.choice(intentions)
    return intention


def simple_destination(user, intention):
    # 定义意图和可能的目的地列表，暗战出现频率表示概率
    destinations = [
        ["gate"],  # go to work
        ["home"],  # go home
        ["home", "gate", "gate"],  # eat
        ["gate"],  # do shopping
        ["home", "gate", "gate", "gate"],  # do sports
        ["gate"],  # excursion
        ["home", "gate", "gate", "gate", "home"],  # leisure or entertainment
        ["home"],  # go to sleep
        ["gate"],  # medical treatment
        ["home"],  # handle the trivialities of life
        ["gate"],  # banking and financial services
        ["gate"]  # cultural institutions and events
    ]
    intentions = [
        "go to work", "go home", "eat", "do shopping", "do sports", "excursion",
        "leisure or entertainment", "go to sleep", "medical treatment",
        "handle the trivialities of life", "banking and financial services",
        "cultural institutions and events"
    ]
    # 检查意图是否有效
    if intention not in intentions:
        return "intention not applicable"

    # 获取当前意图对应的目的地列表
    destination_list = destinations[intentions.index(intention)]
    chosen = random.choice(destination_list)
    # 从列表中随机选择一个目的地
    return get_destination_key(user, chosen)

def getTimeFromZone(timeZone0):
    time0, time1 = timeZone0.split('-')
    time0 = float(time0) / 2
    time1 = float(time1) / 2
    sampleResult = random.uniform(time0, time1)
    minutes = int(sampleResult * 60)
    return minutes


def generate_intention_duration(intention, timeDistribution_Event):
    timeDis = timeDistribution_Event[intention]
    timeZones = list(timeDis.keys())
    length = len(list(timeDis.keys()))
    weightList = list(timeDis.values())
    indexx = list(range(length))
    sample = np.random.choice(indexx, size=1, p=weightList)
    timeZone = timeZones[sample[0]]
    minutes = getTimeFromZone(timeZone)
    return minutes


def add_time(start_time, minutes):
    """
    calculate the end time
    """
    start_datetime = datetime.strptime('2000-01-01 ' + start_time, '%Y-%m-%d %H:%M')
    end_datetime = start_datetime + timedelta(minutes=minutes)
    if end_datetime.day != start_datetime.day:
        cross_day = True
    else:
        cross_day = False
    end_time = end_datetime.strftime('%H:%M')
    return end_time, cross_day


def sampleGapTime():
    minutes = getTimeFromZone('0-2')
    return minutes


def build_single_intention(user_file, nowTime, user, simple_or_llm):
    profiles = user_file.to_dict()
    history = user.intention_list
    N = user.eventNum
    timeDistribution_Event = getTimeDistribution()
    if N > len(history):
        if simple_or_llm == 0:
            intention = simple_generate_intention()
        else:
            intention = llm_generate_intention()

        duration = generate_intention_duration(intention, timeDistribution_Event)
        end_time, cross_day = add_time(nowTime, duration)
        next_location = simple_destination(user, intention)

        if cross_day or end_time == "23:59":
            seTime = "(" + nowTime + ", 23:59)"
            history.append([intention, seTime, user.now_place, next_location])
        else:
            seTime = "(" + nowTime + ", " + end_time + ")"
            history.append([intention, seTime, user.now_place, next_location])
            if cross_day:
                user.intention_until = "23:59"
            else:
                user.intention_until = end_time
    else:
        user.intention_until = "23:59"
    return 0


def minutes_to_time(minutes):
    total_minutes = minutes
    hours = (total_minutes // 60) % 24  # 取余确保小时数在 0 到 23 之间
    minutes = total_minutes % 60
    return f"{hours}:{minutes:02d}"


def time_to_minutes(time_str):
    hours, minutes = map(int, time_str.split(':'))
    return hours * 60 + minutes


def map_target(user):
    place_list = range(0, 200)
    user.target_place = str(random.choice(place_list))


def build_intention(self, epoch):
    simulate_data = self.simulate_data
    t = minutes_to_time(epoch * 10)
    for _, user_file in simulate_data.iterrows():
        user = self.users[int(user_file['resident_base_id'])]
        if time_to_minutes(t) >= time_to_minutes(user.intention_until):
            build_single_intention(user_file, t, user, self.simple_or_llm)
            map_target(user)
        else:
            pass

def mobility_generation(self, epoch):
    t = minutes_to_time(epoch * 10)
    place_list = range(200, 400)
    simulate_data = self.simulate_data
    for _, user_file in simulate_data.iterrows():
        user = self.users[int(user_file['resident_base_id'])]
        user.now_place = user.next_place
        set_destination(user, t)
        # user.next_place = str(random.choice(place_list))

def set_destination(user, t):
    next_location = user.intention_list[-1][3]
    intention_start = user.intention_list[-1][1].split('(')[1].split(',')[0]
    time_diff = time_to_minutes(intention_start) - time_to_minutes(t)

    user.now_place = next_location
    # if time_diff <= 10:
    #     user.next_place = next_location


def get_destination_key(user, destination):
    current_script_path = os.path.abspath(__file__)
    parent_path = os.path.dirname(current_script_path)
    data_folder_path = (
        os.path.join(parent_path, f'{community}/')
        if community == "ys"
        else os.path.join(parent_path, f'data/{community}/')
    )
    csv_file_path = os.path.join(data_folder_path, f'{community}_dest.csv')
    ground_data = pd.read_csv(csv_file_path)
    if destination == "home":
        # 当意图是 home 时，返回用户的 building_name
        return user.profile['building_name']

    elif destination == "gate":
        # 调用 toggle_drive 函数确定是否开车
        user.toggle_drive()

        # 根据是否开车选择相应的门
        if user.drive:
            # 如果开车，从 car_gate 中随机选择一个 key
            gates = ground_data[ground_data['is_car_gate']]

        else:
            # 如果不开车，从 gate 中随机选择一个 key
            gates = ground_data[ground_data['is_gate']]
        # 随机选择一个 key 返回
        if not gates.empty:
            rows = gates.to_numpy()
            chosen_gate = random.choice(rows)
            return chosen_gate[0]  # 返回随机选择的 key
        else:
            return "No gate available"

    else:
        return "intention not applicable"

def contact_determination(u1_loc, u2_loc):
    if u1_loc == u2_loc:
        return True
    else:
        return False


def build_contact_graph(self):
    users = self.users
    user_list = list(users.keys())
    # print(user_list)
    contact_graph = nx.Graph()
    combinations_list = list(combinations(user_list, 2))
    # print(combinations_list)
    for user_id in user_list:
        contact_graph.add_node(user_id)
    for (user1, user2) in combinations_list:
        u1_loc = users[user1].next_place
        u2_loc = users[user2].next_place
        if u1_loc == u2_loc:
            contact_graph.add_edge(user1, user2)
    for user in self.users:
        self.users[user].message_index = get_message_index(contact_graph, user)
    # print(contact_graph)
    return contact_graph


def get_message_index(graph, node: int):
    neighbors = list(graph.neighbors(node))
    public = []  # 公共消息
    message_index_node = neighbors + public + [node]
    message_index_user = [node for node in message_index_node]
    return message_index_user


# def handle_user(args):
#     user, message_pool, lock, epoch, posp = args
#     updated_profile = user.update_profile(message_pool, epoch)
#     # Generate a random number to decide whether to update or not
#     if random.random() < posp:
#         w = user.willing_tweet(message_pool, epoch)
#         if w == '是':
#             if user.user_id in message_pool:
#                 message_pool[user.user_id] += ['message']
#             else:
#                 message_pool[user.user_id] = ['message']
#     return updated_profile


# def information_spread(self, message_pool_node_ids, epoch, posp):
#     contact_graph = build_contact_graph(self)
#     user_with_message_friend = []
#     for user in self.users:  # 对于每个用户
#         s = set(contact_graph.neighbors(user))  # 找到其接触人
#         s = s.intersection(message_pool_node_ids)
#         if s:  # 如果接触人有知道消息的
#             user_with_message_friend.append(self.users[user])  # 这个人可能被通知到
#     updated_profiles = []
#     for user in user_with_message_friend:
#         updated_profile = handle_user((user, self.message_pool, None, epoch, posp))
#         updated_profiles.append(updated_profile)
#     return 0


def handle_user(args):
    user, message_pool, lock, epoch, posp = args
    if random.random() < posp:
        w = user.willing_tweet(message_pool, epoch)
        if w == '是':
            return True
        else:
            return False


def information_spread(self, message_pool_node_ids, epoch, posp):
    contact_graph = build_contact_graph(self)
    for user in message_pool_node_ids:  # 对于每个知道信息的用户,判断是否要扩散信息给所有接触的人
        willing_tweet = handle_user((self.users[user], self.message_pool, None, epoch, posp))
        if willing_tweet:  # 如果该用户散播信息，更新其邻居的profile和message_pool_node_ids
            for u in set(contact_graph.neighbors(user)):
                self.users[u].update_profile(self.message_pool, epoch)
    return 0

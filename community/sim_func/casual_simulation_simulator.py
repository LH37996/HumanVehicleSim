import pandas as pd
import os
from tqdm import tqdm

from community.sim_func.intention_simulator.spread import SpreadModel
from community.sim_func.intention_simulator.config import community


def simulate_spread(estate_name):
    time_interval = 1
    spread_time = 41  # every 1 spread_time corresponds to 10 mins when generating intentions.
    posp = 0.1
    emotion_decay_period = 2
    stop_tweeting_period = 6
    simple_or_llm = 0  # 0是用simple

    starting_epoch = 0  # 假设我们从第10个epoch开始
    saved_data_dir = "results"  # 保存数据的文件夹
    spread_model = SpreadModel(simulate_area=estate_name,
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
    return spread_model


def transform_location(location):
    if "栋" in location:
        # Extract numeric part
        num_part = ''.join(filter(str.isdigit, location))
        # Add leading zero if the numeric part is a single digit
        if len(num_part) == 1:
            num_part = '0' + num_part
        if community == "ys":
            return f"ys{num_part}栋大门"
        elif community == "hk":
            return f"hk{num_part}栋大门"
        elif community == "xy":
            return f"xy{num_part}栋大门"
        else:
            raise ValueError(f"Unknown community: {community}")
    else:
        return location


def get_intention_list(estate_name):
    spread_model = simulate_spread(estate_name)
    users = spread_model.users

    current_script_path = os.path.abspath(__file__)
    parent_path = os.path.dirname(current_script_path)
    data_folder_path = os.path.join(parent_path, f'intention_simulator/data/{community}/')
    csv_file_path = os.path.join(data_folder_path, f'{community}_dest.csv')
    ys_dest = pd.read_csv(csv_file_path)

    intention_list_full = []
    for resident_base_id, resident in tqdm(users.items()):
        dest_name = transform_location(resident.profile['building_name'])
        print('dest_name: ', dest_name)
        current_x = ys_dest[ys_dest['name'] == dest_name]['x'].values[0]
        current_y = ys_dest[ys_dest['name'] == dest_name]['y'].values[0]
        intention_list_full.append(list((resident_base_id, resident.profile['estate_name'],
                                         resident.profile['building_name'], resident.profile['floor_number'],
                                         resident.profile['building_name'], current_x, current_y,
                                         resident.profile['building_name'], current_x, current_y,
                                         resident.intention_list, resident.can_drive, resident.drive)))
    intention_list_full_df = pd.DataFrame(intention_list_full)
    intention_list_full_df.columns = ['RESIDENT_BASE_ID', 'ESTATE_NAME',
                                      'RESIDENT_HOME_BUILDING', 'floor_number',
                                      'current_loc', 'current_x', 'current_y',
                                      'previous_loc', 'previous_x', 'previous_y',
                                      'intentions', 'can_drive', 'choose_to_drive']
    intention_list_full_df['transportation'] = 'by_foot'
    intention_list_full_df['marker'] = 0
    intention_list_full_df['go_to_x'] = 0
    intention_list_full_df['go_to_y'] = 0
    intention_list_full_df['go_to_floor'] = 1
    intention_list_full_df['appear_time'] = 0
    intention_list_full_df['blood'] = 100

    return intention_list_full_df


if __name__ == '__main__':
    if community == "ys":
        simulate_area = "宜盛花园"
    elif community == "hk":
        simulate_area = "湖口小区"
    elif community == "xy":
        simulate_area = "杏园小区"
    else:
        raise ValueError("Community must be either 'ys' or 'hk' or 'xy")
    intention_list_df = get_intention_list(simulate_area)
    if community == "ys":
        intention_list_df.to_csv('data/intention_list_new.csv', index=False)
    else:
        intention_list_df.to_csv(f'data/{community}/{community}_intention_list.csv', index=False)

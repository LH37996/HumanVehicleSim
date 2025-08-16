from tool_functions import *

import json
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from tqdm import tqdm


def plot_ped_and_obs(ped_file_path, sampled_file_path, output_path):
    import json
    import matplotlib.pyplot as plt

    # Load the JSON files
    with open(ped_file_path) as f:
        ped_states_ground = json.load(f)

    with open(sampled_file_path) as f:
        sampled_points = json.load(f)

    # Extract coordinates from ped_states_ground
    ped_coordinates = []
    for item in ped_states_ground:
        if item:
            for subitem in item:
                x, y = subitem[:2]
                ped_coordinates.append((x, y))

    # Extract coordinates from sampled_points with the correct structure
    sampled_coordinates = []
    for point in sampled_points:
        if point:  # Check if point is not an empty list
            x, y = point[0][:2]
            sampled_coordinates.append((x, y))

    # Plot the coordinates with adjusted point sizes
    fig, ax = plt.subplots(figsize=(20, 15), dpi=300)  # Increase figure size and resolution
    if sampled_coordinates:
        sampled_x, sampled_y = zip(*sampled_coordinates)
        ax.scatter(sampled_x, sampled_y, color='blue', s=1, label='Sampled Points')
    if ped_coordinates:
        ped_x, ped_y = zip(*ped_coordinates)
        ax.scatter(ped_x, ped_y, color='red', s=1, label='Pedestrian States Ground')

    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title('Coordinates from ped_states_ground.json and sampled_points.json')
    ax.legend()

    plt.savefig(output_path)
    plt.close()


def plot_ped_and_obs_from_casual_sim(sampled_points_file_path, casual_sim_folder_path, output_path):
    # Load obstacle data
    def load_obstacles(filepath):
        with open(filepath, 'r') as file:
            obstacles = json.load(file)
        return obstacles

    # Load people path data
    def load_people_paths(folderpath, seconds):
        paths = {}
        for second in tqdm(range(seconds)):
            with open(f'{folderpath}/person_list_{second}.json', 'r') as file:
                data = json.load(file)
                for person in data:
                    if person['show_marker']:
                        if person['id'] not in paths:
                            paths[person['id']] = []
                        paths[person['id']].append((person['x'], person['y']))
        return paths

    # Plot the paths and obstacles
    def plot_path_lines(obstacles, paths, save_path):
        # Create a high-resolution plot
        plt.figure(figsize=(10, 10), dpi=300)  # Increase dpi for higher resolution
        colors = plt.cm.rainbow(np.linspace(0, 1, len(paths)))

        # Prepare data for obstacles
        obstacle_points = np.array([obs[0] for obs in obstacles])
        xs, ys = obstacle_points[:, 0], obstacle_points[:, 1]

        # Plot obstacles with smaller scatter points
        plt.scatter(xs, ys, color='black', s=1)  # Reduced size of points to 's=5'

        # Plot paths
        for idx, (person_id, coords) in enumerate(paths.items()):
            path_points = np.array(coords)
            plt.plot(path_points[:, 0], path_points[:, 1], marker='o', color=colors[idx], markersize=1,
                     label=f'Person {person_id}')  # Smaller markersize for paths

        plt.legend()
        plt.grid(True)
        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title('Paths of Individuals Over Obstacles')
        plt.savefig(save_path)
        plt.close()

    # Plot the paths and obstacles
    def plot_paths(obstacles, paths, save_path):
        # Create a high-resolution plot
        plt.figure(figsize=(10, 10), dpi=3000)  # Increase dpi for higher resolution
        colors = plt.cm.rainbow(np.linspace(0, 1, len(paths)))

        # Prepare data for obstacles
        obstacle_points = np.array([obs[0] for obs in obstacles])
        xs, ys = obstacle_points[:, 0], obstacle_points[:, 1]

        # Plot obstacles with smaller scatter points
        plt.scatter(xs, ys, color='black', s=0.2)  # Reduced size of points to 's=5'

        # Plot paths using scatter for individual points
        for idx, (person_id, coords) in enumerate(paths.items()):
            path_points = np.array(coords)
            plt.scatter(path_points[:, 0], path_points[:, 1], color=colors[idx], s=1,
                        label=f'Person {person_id}')  # Use scatter to plot individual points

        plt.legend()
        plt.grid(True)
        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title('Paths of Individuals Over Obstacles')
        plt.savefig(save_path)
        plt.close()

    # File paths
    obstacle_file = sampled_points_file_path
    folder_path = casual_sim_folder_path
    seconds = 110  # From 0 to 115 seconds

    # Load data
    obstacles = load_obstacles(obstacle_file)
    paths = load_people_paths(folder_path, seconds)

    # Plotting
    plot_paths(obstacles, paths, output_path)


def plot_ped_and_obs_basement(lanes_path, ped_path, output_path):
    # Load the data
    with open(lanes_path, 'r') as file:
        lanes_data = json.load(file)
    with open(ped_path, 'r') as file:
        ped_data = json.load(file)

    lanes = lanes_data['lanes']
    peds = [np.array(frame) for frame in ped_data if frame]  # Convert to NumPy arrays

    # Setup the plot
    fig, ax = plt.subplots()
    ax.set_xlim([0, 35000])
    ax.set_ylim([0, 20000])
    ax.set_aspect('equal')

    # Plot static lanes only once
    for lane in lanes:
        lane = np.array(lane)
        ax.plot(lane[:, 0], lane[:, 1], 'k-')

    # Plotting points
    points, = ax.plot([], [], 'ro')

    # Initialization function for FuncAnimation
    def init():
        points.set_data([], [])
        return points,

    # Animation update function
    def update(frame):
        if frame < len(peds):
            points.set_data(peds[frame][:, 0], peds[frame][:, 1])
        return points,

    # Create animation
    ani = animation.FuncAnimation(fig, update, init_func=init, frames=len(peds), blit=True, repeat=False)

    # Save as GIF
    ani.save(output_path, writer='imagemagick', fps=2)


def visualize_escape_time():
    import matplotlib.pyplot as plt

    # Data from the user's list with some non-zero values near the middle
    data = [[0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
            [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
            [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
            [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
            [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [78.25031924705121],
            [77.96619463156978], [77.00663162925707], [77.11408274315836], [76.13859333426129], [79.73795784976475],
            [79.10879078602987], [79.2185624661215], [78.24752132213135], [78.35579741252175], [77.37419534804206],
            [76.96173663674358], [76.27731907385667], [76.38228786157299], [75.51675674698738], [75.62039365011684],
            [74.67459046543124], [74.77679109106823], [73.79607691008262], [73.8967994900327], [72.94805581426088],
            [73.04734990112239], [72.10539800249921], [76.38917706280634], [75.6002781624911], [75.70262510946198],
            [74.73060667464082], [74.83150308329243], [73.84572534214625], [73.94515854503064], [72.9436830636036],
            [73.04163787523778], [72.03230265625473], [72.12877449016936], [71.11894542128495], [71.21393956031604],
            [70.19958247760539], [70.29309879529313], [69.29592462508967], [69.38799184115487], [68.36338623682138],
            [68.45397376275358], [67.43683520858457], [67.5259587793448], [66.56314357589464], [66.65088058412297],
            [65.65269781230427], [65.73900723098828], [64.70308673082711], [64.78792469419794], [63.760957306075],
            [63.844341295577266], [62.82944226059692], [62.91139370702379], [61.88495940373629], [61.96546889125199],
            [60.93756191957527], [61.01663315043978], [59.9952778718731], [60.072924909671045], [59.051771706617075],
            [59.12800032758087], [58.09451980068054], [58.169319611582715], [57.10054370367302], [57.173874881374644],
            [56.09701706846354], [56.168874904161825], [55.101176092470226], [55.17157793585925], [54.09631762288171],
            [54.16525940404937], [53.09795884144741], [53.16545624675433], [52.10362627087744], [52.16969173106876],
            [51.0928156202305], [51.15743553880584], [50.083811847324036], [50.14699579835093], [49.07408341340213],
            [49.135837712999525], [48.04662611943461], [48.106935691969475], [47.01146632504996], [47.070328762017894],
            [45.95949589322655], [46.01689742848037], [44.900887954457886], [44.95682759891941], [43.85507487129321],
            [43.90957579283998], [42.80588086101747], [42.85894600258071], [41.74300134407684], [41.79462088407363],
            [40.68541003735863], [40.73559763197708], [39.64838234141545], [39.69717034265591], [38.61224847604418],
            [38.6596448530606], [37.55299895103576], [37.59898221505744], [36.47191431546439], [36.516464699400224],
            [35.37730594062762], [35.4204139494911], [34.27111414169228], [34.31277270831508], [33.17089237093589],
            [33.21111576508011], [32.066635474690806], [32.10542575953923], [30.943583767674802], [30.980925180105636],
            [29.814980543697708], [29.850873377418043], [28.67803153432381], [28.712472725117628], [27.562145782905112],
            [27.595167523060347], [26.46276031478611], [26.494389111975096], [25.328156115504747], [25.358356619617037],
            [24.156959837995288], [24.185695317580524], [22.969779009134875], [22.997037449414705],
            [21.776910745500544], [21.80269240778804], [20.578550675627], [20.602856050440735], [19.373778770177903],
            [19.396607260480543], [18.153393843275538], [18.174734039799766], [20.477726878980903],
            [20.501742977744367], [19.249207539155023], [19.271730012874784], [18.032591694199002],
            [18.053641412129977], [16.826908462245854], [16.846505017132007], [15.60777978235142], [15.625914305723633],
            [18.420563660218008], [18.441916709283174], [17.20545293218302], [17.225351297177838], [16.006972017010728],
            [16.025441600107282], [14.801010979220422], [14.818049748574854], [13.546423200504742], [13.56198187952523],
            [19.074057418600837], [19.0959146272547], [17.80837791691568], [17.82873810508289], [16.536401454979337],
            [16.55526427032722], [15.258125918795795], [15.275491008991693], [13.971763617626785], [13.987628602809558],
            [12.67730027230547], [12.691662772613975], [11.37732775748008], [11.390188338969319], [10.071849469480643],
            [10.08320869820562], [8.760243108940035], [8.770100846872074], [7.442507847686196], [7.4508639567966215],
            [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
            [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0]]
    # Plotting the significant non-zero values
    plt.figure(figsize=(10, 5))
    plt.plot(data, marker='o', linestyle='-')
    plt.title('Escape Time Visualization')
    plt.xlabel('Step / s')
    plt.ylabel('Escape Time / s')
    plt.grid()
    plt.savefig("community/sim_func/data/escape_time_visualized.png")


def initialize_car_count_test():
    basement_car_count = initialize_car_count("community/sim_func/data/hk/basement/hk_parking_spaces.csv", 14)
    print(basement_car_count)


if __name__ == '__main__':
    # plot_ped_and_obs('ped_states_ground.json',
    #                  'community/sim_func/data/sampled_points.json',
    #                  'community/sim_func/data/test/ped_and_obs.png')
    # plot_ped_and_obs_from_casual_sim(
    #     'community/sim_func/data/sampled_points.json',
    #     '/Users/lihan/Desktop/casual_sim_data_new',
    #     'community/sim_func/data/test/ped_and_obs_from_casual_sim_new.png'
    # )
    # plot_ped_and_obs_from_casual_sim(
    #     'community/sim_func/data/sampled_points.json',
    #     'community/sim_func/results/casual_sim_data',
    #     'community/sim_func/data/test/ped_and_obs_from_casual_sim.png'
    # )
    # plot_ped_and_obs_basement('community/sim_func/data/basement/lanes_new.json',
    #                           'ped_states_basement.json',
    #                           'community/sim_func/data/test/ped_and_obs_basement.gif')

    # plot_ped_and_obs('ped_states_ground.json',
    #                  'community/sim_func/data/hk/hk_sampled_points.json',
    #                  'community/sim_func/data/test/hk/ped_and_obs.png')
    # plot_ped_and_obs_from_casual_sim(
    #     'community/sim_func/data/hk/hk_sampled_points.json',
    #     'community/sim_func/results/casual_sim_data',
    #     'community/sim_func/data/test/hk/ped_and_obs_from_casual_sim.png'
    # )
    # plot_ped_and_obs_basement('community/sim_func/data/hk/basement/hk_lanes.json',
    #                           'ped_states_basement.json',
    #                           'community/sim_func/data/test/hk/ped_and_obs_basement.gif')

    # visualize_escape_time()

    initialize_car_count_test()

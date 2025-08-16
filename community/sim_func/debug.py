import json
import pandas as pd
import matplotlib.pyplot as plt


def visualize_road_network_with_annotations(ground_path, lanes_path, basement_dest_path, dest_path, output_path):
    """
    Visualizes a road network based on two sets of lane data and annotates ramps and vehicle gates.

    Parameters:
        ground_path (str): Path to the JSON file for the first set of lanes (e.g., 'hk_lanes_ground.json').
        lanes_path (str): Path to the JSON file for the second set of lanes (e.g., 'hk_lanes.json').
        basement_dest_path (str): Path to the CSV file containing ramps data (e.g., 'hk_basement_dest.csv').
        dest_path (str): Path to the CSV file containing ramps and vehicle gates data (e.g., 'hk_dest.csv').
    """
    # Load JSON lane data
    with open(ground_path, 'r') as file:
        ground_data = json.load(file)['lanes']
    with open(lanes_path, 'r') as file:
        lanes_data = json.load(file)['lanes']

    # Load CSV ramp data
    basement_dest_df = pd.read_csv(basement_dest_path)
    dest_df = pd.read_csv(dest_path)

    # Filter ramps from both CSV files
    ramps_basement = basement_dest_df[basement_dest_df['name'].isin(['ramp2', 'ramp4'])]
    ramps_dest = dest_df[dest_df['name'].isin(['ramp2', 'ramp4'])]

    # Filter vehicle gates from the dest CSV
    vehicle_gates = dest_df[dest_df['name'].str.contains('车行门', na=False)]

    # Create plot
    plt.figure(figsize=(10, 8))

    # Plot first set of lanes
    for lane in ground_data:
        x_coords = [point[0] for point in lane]
        y_coords = [point[1] for point in lane]
        plt.plot(x_coords, y_coords, marker='o', markersize=3, linestyle='-', color='b', alpha=0.5)

    # Plot second set of lanes
    for lane in lanes_data:
        x_coords = [point[0] for point in lane]
        y_coords = [point[1] for point in lane]
        plt.plot(x_coords, y_coords, marker='o', markersize=3, linestyle='-', color='r', alpha=0.5)

    # Plot ramps from basement_dest CSV
    for _, row in ramps_basement.iterrows():
        plt.scatter(row['x'], row['y'], color='g', s=50, marker='x')
        plt.text(row['x'] + 2, row['y'] + 2, row['name'], fontsize=9, color='black')

    # Plot ramps from dest CSV
    for _, row in ramps_dest.iterrows():
        plt.scatter(row['x'], row['y'], color='orange', s=50, marker='o')
        plt.text(row['x'] + 2, row['y'] + 2, row['name'], fontsize=9, color='darkorange')

    # Plot vehicle gates
    for _, row in vehicle_gates.iterrows():
        plt.scatter(row['x'], row['y'], color='purple', s=60, marker='s')
        plt.text(row['x'] + 2, row['y'] + 2, row['name'], fontsize=9, color='purple')

    # Add titles, labels, and legend
    plt.title("Road Network with Ramps and Vehicle Gates")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.legend(['hk_lanes_ground', 'hk_lanes', 'Ramps (hk_basement_dest)', 'Ramps (hk_dest)', 'Vehicle Gates'],
               loc='upper right')

    # Show plot
    # plt.show()

    # Save the plot to the specified path
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    visualize_road_network_with_annotations(
        ground_path='data/hk/hk_lanes_ground.json',
        lanes_path='data/hk/basement/hk_lanes.json',
        basement_dest_path='data/hk/basement/hk_basement_dest.csv',
        dest_path='data/hk/hk_dest.csv',
        output_path='data/debug/hk/hk_lanes_visualized.png'
    )

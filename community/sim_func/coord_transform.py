import pandas as pd
import numpy as np
import json
from scipy.spatial.distance import cdist
from tqdm import tqdm
from enum import Enum
import ast


class FileType(Enum):
    LANES_JSON = 1
    DEST_CSV = 2
    PARKING_SPACES_CSV = 3


def transform_coordinates(input_path, output_path, affine_matrix, file_type):
    if file_type == FileType.LANES_JSON:
        # Load the input JSON file
        with open(input_path, 'r') as file:
            data = json.load(file)

        # Define the affine transformation matrix as a numpy matrix
        M = np.matrix(affine_matrix)
        # Calculate the inverse of the affine matrix
        M_inv = np.linalg.inv(M)

        transformed_lanes = []

        # Iterate over each lane segment
        for lane in tqdm(data['lanes']):
            transformed_segment = []
            # Process each point in the lane segment
            for point in lane:
                # Convert 2D UE coordinates to 4D by appending z=0 and w=1
                vue = np.array([point[0], point[1], 0, 1])
                # Apply the inverse matrix transformation
                vsim = np.dot(vue, M_inv)
                # Normalize if the last component is not 1
                if vsim[0, 3] != 1:
                    vsim = vsim / vsim[0, 3]
                # Append the transformed and normalized 2D coordinates to the segment
                transformed_segment.append([vsim[0, 0], vsim[0, 1]])
            transformed_lanes.append(transformed_segment)

        # Prepare the output dictionary
        output_data = {'lanes': transformed_lanes}
        # Write the transformed coordinates to the output JSON file
        with open(output_path, 'w') as file:
            json.dump(output_data, file, indent=4)

    elif file_type == FileType.DEST_CSV:
        # Load the CSV file
        data = pd.read_csv(input_path)

        # Define the affine transformation matrix as a numpy matrix
        M = np.matrix(affine_matrix)
        # Calculate the inverse of the affine matrix
        M_inv = np.linalg.inv(M)

        # Initialize an empty DataFrame for the transformed coordinates
        transformed_data = pd.DataFrame(columns=['name', 'x', 'y'])

        # Process each row in the data
        for index, row in tqdm(data.iterrows()):
            # Convert 2D UE coordinates to 4D by appending z=0 and w=1
            vue = np.array([row['x'], row['y'], 0, 1])
            # Apply the inverse matrix transformation
            vsim = vue.dot(M_inv)
            # Normalize if the last component is not 1
            if vsim[0, 3] != 1:
                vsim = vsim / vsim[0, 3]
            # Append the transformed and normalized 2D coordinates to the DataFrame
            transformed_data.loc[index] = [row['name'], vsim[0, 0], vsim[0, 1]]

        # Save the transformed data to a new CSV file
        transformed_data.to_csv(output_path, index=False)

    elif file_type == FileType.PARKING_SPACES_CSV:
        # Load the CSV file
        data = pd.read_csv(input_path)

        # Define the affine transformation matrix as a numpy matrix
        M = np.matrix(affine_matrix)
        # Calculate the inverse of the affine matrix
        M_inv = np.linalg.inv(M)

        # Initialize an empty DataFrame for the transformed coordinates
        transformed_data = pd.DataFrame(columns=data.columns)

        # Process each row in the data
        for index, row in data.iterrows():
            # Convert string coordinates to numpy arrays and append zeros and ones to make them 4D
            starting_point = np.array(ast.literal_eval(row['starting_point']) + [0, 1])
            parking_space = np.array(ast.literal_eval(row['parking_space']) + [0, 1])

            # Apply the inverse matrix transformation
            transformed_sp = starting_point.dot(M_inv).A1  # Using .A1 to flatten the matrix output to an array
            transformed_ps = parking_space.dot(M_inv).A1

            # Normalize if the last component is not 1
            if transformed_sp[3] != 1:
                transformed_sp = transformed_sp / transformed_sp[3]
            if transformed_ps[3] != 1:
                transformed_ps = transformed_ps / transformed_ps[3]

            # Update row with transformed coordinates
            row['starting_point'] = f"[{transformed_sp[0]}, {transformed_sp[1]}]"
            row['parking_space'] = f"[{transformed_ps[0]}, {transformed_ps[1]}]"

            # Append row to the transformed data
            transformed_data.loc[index] = row

        # Save the transformed data to a new CSV file
        transformed_data.to_csv(output_path, index=False)


def cluster_coordinates(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)

    # Extract all unique coordinates into a list
    coordinates = []
    for lane in data['lanes']:
        for point in lane:
            if point not in coordinates:
                coordinates.append(point)

    # Convert list to numpy array for distance computation
    coord_array = np.array(coordinates)

    # Compute pairwise distances between all coordinates
    distances = cdist(coord_array, coord_array)

    # Threshold to consider points as the same cluster
    threshold = 0.5

    # Find connected points
    connected = distances < threshold
    np.fill_diagonal(connected, False)

    # Label clusters
    cluster_labels = np.zeros(len(coordinates), dtype=int)
    label = 1
    for i in range(len(coordinates)):
        if cluster_labels[i] == 0:
            cluster_labels[i] = label
            # All connected components share the same label
            connected_points = np.where(connected[i])[0]
            while len(connected_points) > 0:
                new_points = []
                for point in connected_points:
                    if cluster_labels[point] == 0:
                        cluster_labels[point] = label
                        new_points.extend(np.where(connected[point])[0])
                connected_points = np.unique(new_points)
            label += 1

    # Calculate the new cluster centers
    cluster_centers = []
    for i in range(1, label):
        cluster_points = coord_array[cluster_labels == i]
        # Calculate the centroid of the cluster
        centroid = np.mean(cluster_points, axis=0)
        cluster_centers.append(centroid.tolist())

    # Update the original data with new cluster centers
    for lane in data['lanes']:
        for i, point in enumerate(lane):
            idx = coordinates.index(point)
            cluster_id = cluster_labels[idx]
            lane[i] = cluster_centers[cluster_id - 1]

    # Save the updated data back to JSON with indentation for readability
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=4)

    return data


def find_close_coordinates(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)

    # Extract all unique coordinates into a list
    coordinates = []
    for lane in data['lanes']:
        for point in lane:
            if point not in coordinates:
                coordinates.append(point)

    # Convert list to numpy array for distance computation
    coord_array = np.array(coordinates)

    # Compute pairwise distances between all coordinates
    distances = cdist(coord_array, coord_array)

    # Threshold to consider points as close
    threshold = 0.5

    # Find and print pairs of close points
    close_pairs = []
    for i in range(len(coordinates)):
        for j in range(i + 1, len(coordinates)):
            if distances[i][j] < threshold:
                close_pairs.append((coordinates[i], coordinates[j]))
                print(f"Close points: {coordinates[i]} and {coordinates[j]} with distance {distances[i][j]}")

    return close_pairs


if __name__ == '__main__':
    affine_matrix_hk = [[98.5795, 15.5605, 0, 0], [-15.467, 97.9868, 0, 0], [0, 0, 1, 0], [-650470, 3953.27, 0, 1]]
    affine_matrix_xy = [[100, 0, 0, 0], [0, 100, 0, 0], [0, -0, 100, 0], [144140, -406350, 0, 1]]
    transform_coordinates(
        'data/hk/basement/hk_lanes_ue.json',
        'data/hk/basement/hk_lanes.json',
        affine_matrix_hk,
        FileType.LANES_JSON
    )
    # cluster_coordinates('data/hk/hk_lanes_ground.json')
    # print(find_close_coordinates('data/hk/hk_lanes_ground.json'))
    # transform_coordinates(
    #     'data/hk/hk_dest_ue.csv',
    #     'data/hk/hk_dest.csv',
    #     affine_matrix_hk,
    #     FileType.DEST_CSV
    # )
    # transform_coordinates(
    #     'data/hk/basement/hk_basement_dest_ue.csv',
    #     'data/hk/basement/hk_basement_dest.csv',
    #     affine_matrix_hk,
    #     FileType.DEST_CSV
    # )
    # transform_coordinates(
    #     'data/hk/basement/hk_parking_spaces_extended_ue.csv',
    #     'data/hk/basement/hk_parking_spaces_extended.csv',
    #     affine_matrix_hk,
    #     FileType.PARKING_SPACES_CSV
    # )

    # transform_coordinates(
    #     'data/xy/basement/xy_lanes_ue.json',
    #     'data/xy/basement/xy_lanes.json',
    #     affine_matrix_xy,
    #     FileType.LANES_JSON
    # )
    # transform_coordinates(
    #     'data/xy/basement/xy_basement_dest_ue.csv',
    #     'data/xy/basement/xy_basement_dest.csv',
    #     affine_matrix_xy,
    #     FileType.DEST_CSV
    # )
    # transform_coordinates(
    #     'data/xy/basement/xy_parking_spaces_extended_ue.csv',
    #     'data/xy/basement/xy_parking_spaces_extended.csv',
    #     affine_matrix_xy,
    #     FileType.PARKING_SPACES_CSV
    # )

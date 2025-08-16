import json
import math
import numpy as np
from collections import defaultdict
from sklearn.cluster import DBSCAN
from itertools import combinations
import matplotlib.pyplot as plt
from tqdm import tqdm


community = "hk"
if community == "ys":
    z_ground = 25.0
    z_basement = 19.0
elif community == "hk":
    z_ground = 35.94
    z_basement = 29.94
elif community == "xy":
    z_ground = 35.04
    z_basement = 31.3
else:
    raise ValueError("Community must be either ys or hk or xy")


# ----- 由json文件生成geojson文件 ------

def create_linestring_feature(start, end, coordinates, line_id):
    """Helper function to create a LineString feature."""
    return {
        'type': 'Feature',
        'geometry': {
            'type': 'LineString',
            'coordinates': coordinates
        },
        'properties': {
            'id': line_id,
            'lanes': 1,
            'highway': 'residential',
            'max_speed': 3.0,
            'name': '',
            'width': 0.2,
            'walk_lane_width': 1.6,
            'walk_lane_offset': 0.0
        }
    }

def update_connections(connections, start, end, line_id):
    """Helper function to update connection points."""
    connections[start]['out'].append(line_id)
    connections[end]['in'].append(line_id)

def create_multipoint_feature(point, connections, point_id):
    """Helper function to create a MultiPoint feature."""
    return {
        'type': 'Feature',
        'geometry': {
            'type': 'MultiPoint',
            'coordinates': [point]
        },
        'properties': {
            'id': point_id,
            'in_ways': connections['in'],
            'out_ways': connections['out']
        }
    }


def convert_to_geojson_basement(input_path, output_path):
    """Function to create the road net of basement"""
    with open(input_path, 'r') as file:
        data = json.load(file)

    # Prepare data structures
    points_connections = defaultdict(lambda: {'in': [], 'out': []})
    features = []
    line_id_counter = 10000000  # Starting ID for lines (8-digit)
    point_id_counter = 10000000000  # Starting ID for points (11-digit)

    # Process each segment to build the LineStrings and update connections
    for segment in data['lanes']:
        # Ensure each coordinate is a 3-tuple, adding a default Z-coordinate if needed
        segment_with_z = [(coord[0], coord[1], coord[2]) if len(coord) == 3 else (coord[0], coord[1], z_basement) for coord in
                          segment]

        # IDs for both directions of the current segment
        current_line_id = line_id_counter
        reversed_line_id = line_id_counter + 1
        line_id_counter += 2  # Prepare IDs for the next segment

        # Create LineString for the segment in original direction
        start, end = segment_with_z[0], segment_with_z[-1]
        features.append(create_linestring_feature(start, end, segment_with_z, current_line_id))

        # Create LineString for the segment in reversed direction
        reversed_segment_with_z = segment_with_z[::-1]
        reversed_start, reversed_end = reversed_segment_with_z[0], reversed_segment_with_z[-1]
        features.append(
            create_linestring_feature(reversed_start, reversed_end, reversed_segment_with_z, reversed_line_id))

        # Update connection points for original and reversed directions
        update_connections(points_connections, start, end, current_line_id)
        update_connections(points_connections, reversed_start, reversed_end, reversed_line_id)

    # Build MultiPoint features for each unique point
    for point, connections in points_connections.items():
        features.append(create_multipoint_feature(point, connections, point_id_counter))
        point_id_counter += 1

    # Construct and write the geojson structure
    geojson = {
        'type': 'FeatureCollection',
        'features': features
    }
    with open(output_path, 'w') as file:
        json.dump(geojson, file, indent=4)


def convert_to_geojson_ground(input_path, output_path):
    """Function to create the road net of ground"""
    with open(input_path, 'r') as file:
        data = json.load(file)

    # Prepare data structures
    points_connections = defaultdict(lambda: {'in': [], 'out': []})
    features = []
    line_id_counter = 20000000  # Starting ID for lines (8-digit)
    point_id_counter = 20000000000  # Starting ID for points (11-digit)

    # Process each segment to build the LineStrings and update connections
    for segment in data['lanes']:
        # Ensure each coordinate is a 3-tuple, adding a default Z-coordinate if needed
        segment_with_z = [(coord[0], coord[1], coord[2]) if len(coord) == 3 else (coord[0], coord[1], z_ground) for coord in
                          segment]

        # IDs for both directions of the current segment
        current_line_id = line_id_counter
        reversed_line_id = line_id_counter + 1
        line_id_counter += 2  # Prepare IDs for the next segment

        # Create LineString for the segment in original direction
        start, end = segment_with_z[0], segment_with_z[-1]
        features.append(create_linestring_feature(start, end, segment_with_z, current_line_id))

        # Create LineString for the segment in reversed direction
        reversed_segment_with_z = segment_with_z[::-1]
        reversed_start, reversed_end = reversed_segment_with_z[0], reversed_segment_with_z[-1]
        features.append(
            create_linestring_feature(reversed_start, reversed_end, reversed_segment_with_z, reversed_line_id))

        # Update connection points for original and reversed directions
        update_connections(points_connections, start, end, current_line_id)
        update_connections(points_connections, reversed_start, reversed_end, reversed_line_id)

    # Build MultiPoint features for each unique point
    for point, connections in points_connections.items():
        features.append(create_multipoint_feature(point, connections, point_id_counter))
        point_id_counter += 1

    # Construct and write the geojson structure
    geojson = {
        'type': 'FeatureCollection',
        'features': features
    }
    with open(output_path, 'w') as file:
        json.dump(geojson, file, indent=4)


# ----- 由qgis_geojson文件生成json文件 -----

def convert_qgis_geojson_to_json(geojson_file_path, output_file_path):
    # Load the original GeoJSON data
    with open(geojson_file_path, 'r') as file:
        geojson_data = json.load(file)

    # Extract paths from the GeoJSON file, removing the outermost list from each coordinates item
    extracted_paths = []
    for feature in geojson_data['features']:
        if 'geometry' in feature and 'coordinates' in feature['geometry']:
            coords = feature['geometry']['coordinates']
            # Flatten coordinates if necessary, assuming there is one extra list wrapping the coordinates
            if isinstance(coords[0], list) and isinstance(coords[0][0], list):
                extracted_paths.append([item for sublist in coords for item in sublist])
            else:
                extracted_paths.append(coords)

    # Prepare the new JSON structure to mimic lanes_ground.json format
    new_json_structure = {'lanes': extracted_paths}

    # Write the new JSON structure to the specified output file
    with open(output_file_path, 'w') as file:
        json.dump(new_json_structure, file, indent=2)


# ----- 处理qis_geojson里面的近坐标 -----

def cluster_coords_in_qgis_geojson(file_path, processed_file_path, separate_plot=False):
    # Load the GeoJSON file to analyze
    with open(file_path, 'r') as file:
        geojson_data = json.load(file)

    # Extract all coordinates from 'coordinates' key in features
    coordinates = []
    for feature in geojson_data['features']:
        # Ensure there are coordinates to extract
        if 'geometry' in feature and 'coordinates' in feature['geometry']:
            coords = feature['geometry']['coordinates']
            # Handle MultiPolygon or Polygon structures
            if feature['geometry']['type'] == 'MultiPolygon':
                for poly in coords:
                    for linear_ring in poly:
                        coordinates.extend(linear_ring)
            elif feature['geometry']['type'] == 'Polygon':
                for linear_ring in coords:
                    coordinates.extend(linear_ring)
            elif feature['geometry']['type'] in ['LineString', 'MultiLineString']:
                coordinates.extend(coords)

    # Flatten the list of coordinates to a single level
    flat_coordinates = []
    for coord_list in coordinates:
        if isinstance(coord_list[0][0], list):
            for sublist in coord_list:
                flat_coordinates.extend(sublist)
        else:
            flat_coordinates.extend(coord_list)

    # Define a function to calculate the Euclidean distance between two points
    def calculate_distance(point1, point2):
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    # Check for any two points with a distance less than 0.5
    close_points = False
    for point1, point2 in combinations(flat_coordinates, 2):
        if calculate_distance(point1, point2) < 0.5:
            close_points = True
            break

    # Configure the clustering algorithm
    # Epsilon (eps) is the radius of the neighborhood for clustering (0.5 units)
    # Minimum samples is set to 1 to cluster even single points
    dbscan = DBSCAN(eps=0.5, min_samples=1)

    # Convert list of coordinates to a NumPy array for clustering
    coordinate_array = np.array(flat_coordinates)

    # Fit the model
    clusters = dbscan.fit_predict(coordinate_array)

    # Calculate cluster centers by averaging the coordinates in each cluster
    cluster_centers = []
    for cluster_id in set(clusters):
        points_in_cluster = coordinate_array[clusters == cluster_id]
        cluster_center = points_in_cluster.mean(axis=0)
        cluster_centers.append(cluster_center)

    # Map the original coordinates to their new cluster centers
    mapped_coordinates = [cluster_centers[cluster] for cluster in clusters]

    # Now we need to restructure the coordinates back into the original nested format
    def replace_coordinates(original_structure, mapped_coords):
        iterator = iter(mapped_coords)
        new_structure = []

        for item in original_structure:
            if isinstance(item[0][0], list):  # Multi-level list
                new_sublist = []
                for subitem in item:
                    new_sublist.append([next(iterator).tolist() for _ in subitem])
                new_structure.append(new_sublist)
            else:  # Single level list
                new_structure.append([next(iterator).tolist() for _ in item])

        return new_structure

    # Replace the coordinates in the original GeoJSON structure
    new_coordinates = replace_coordinates(coordinates, mapped_coordinates)

    # Update the 'coordinates' in the original GeoJSON structure with the new cluster centers
    for feature, new_coord in zip(geojson_data['features'], new_coordinates):
        if 'geometry' in feature and 'coordinates' in feature['geometry']:
            feature['geometry']['coordinates'] = new_coord

    # Save the updated GeoJSON data to a new file
    with open(processed_file_path, 'w') as file:
        json.dump(geojson_data, file, indent=2)

    # Plot
    # Load the original GeoJSON data again for comparison
    with open(file_path, 'r') as file:
        original_geojson_data = json.load(file)

    # Load the processed GeoJSON data
    with open(processed_file_path, 'r') as file:
        processed_geojson_data = json.load(file)

    if not separate_plot:
        # Function to plot paths from GeoJSON data
        def plot_paths(geojson_data, color, label, ax):
            for feature in geojson_data['features']:
                if 'geometry' in feature and 'coordinates' in feature['geometry']:
                    coords = feature['geometry']['coordinates']
                    # Flatten coordinates if necessary
                    flat_coords = [point for sublist in coords for point in sublist] if isinstance(coords[0][0],
                                                                                                   list) else coords
                    x_coords, y_coords = zip(*flat_coords)  # Unpack x and y coordinates
                    ax.plot(x_coords, y_coords, marker='o', color=color, label=label)

        # Set up the plot
        fig, ax = plt.subplots(figsize=(10, 10))
        plot_paths(original_geojson_data, 'blue', 'Original Paths', ax)
        plot_paths(processed_geojson_data, 'red', 'Clustered Paths', ax)

        # Setting legend handled here to avoid duplicate labels
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys())

        plt.title("Visualization of Original and Clustered Paths")
        plt.xlabel("X coordinate")
        plt.ylabel("Y coordinate")
        plt.grid(True)

        plt.show()
    else:
        # Function to plot paths from GeoJSON data on separate figures
        def plot_paths_separate(geojson_data, title, color='blue'):
            fig, ax = plt.subplots(figsize=(10, 10))
            for feature in geojson_data['features']:
                if 'geometry' in feature and 'coordinates' in feature['geometry']:
                    coords = feature['geometry']['coordinates']
                    # Flatten coordinates if necessary
                    flat_coords = [point for sublist in coords for point in sublist] if isinstance(coords[0][0],
                                                                                                   list) else coords
                    x_coords, y_coords = zip(*flat_coords)  # Unpack x and y coordinates
                    ax.plot(x_coords, y_coords, marker='o', color=color)

            plt.title(title)
            plt.xlabel("X coordinate")
            plt.ylabel("Y coordinate")
            plt.grid(True)
            plt.show()

        # Visualize the original paths
        plot_paths_separate(original_geojson_data, "Original Paths", color='blue')

        # Visualize the clustered paths
        plot_paths_separate(processed_geojson_data, "Clustered Paths", color='red')

    return processed_file_path


# ----- 重置车道宽度 ------

def reset_lane_width(file_path, output_file_path, new_lane_width, new_walk_lane_width, reset_max_speed=False, new_max_speed=3.0):
    # Load the uploaded geojson file
    with open(file_path, 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)

    # Traverse through the geojson data to find "LineString" types and reset their "width" to 3.0
    for feature in tqdm(geojson_data['features']):
        if feature['geometry']['type'] == 'LineString':
            if 'width' in feature['properties']:
                if feature['properties']['width'] != new_lane_width:
                    feature['properties']['width'] = new_lane_width
                if feature['properties']['walk_lane_width'] != new_walk_lane_width:
                    feature['properties']['walk_lane_width'] = new_walk_lane_width
                if reset_max_speed:
                    feature['properties']['max_speed'] = new_max_speed

    # Save the modified geojson back to a file with indentation
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(geojson_data, f, indent=4)


if __name__ == '__main__':
    # cluster_coords_in_qgis_geojson(
    #     "data/xy/xy_ground_qgis.geojson",
    #     "data/xy/xy_ground_qgis.geojson"
    # )

    # convert_qgis_geojson_to_json(
    #     "data/xy/xy_ground_qgis.geojson",
    #     "data/xy/xy_lanes_ground.json"
    # )

    # convert_qgis_geojson_to_json(
    #     "data/hk/hk_ground_qgis.geojson",
    #     "data/hk/hk_lanes_ground.json"
    # )

    convert_to_geojson_basement('data/hk/basement/hk_lanes.json', 'data/hk/basement/hk_lanes.geojson')
    # convert_to_geojson_ground('data/hk/hk_lanes_ground.json', 'data/hk/hk_lanes_ground.geojson')

    # convert_to_geojson_basement('data/xy/basement/xy_lanes.json', 'data/xy/basement/xy_lanes.geojson')
    # convert_to_geojson_ground('data/xy/xy_lanes_ground.json', 'data/xy/xy_lanes_ground.geojson')

    # reset_lane_width(
    #     "data/hk/hk_road_net_new.geojson",
    #     "data/hk/hk_road_net_ped.geojson",
    #     0.2,
    #     1.6,
    #     reset_max_speed=True,
    #     new_max_speed=1.5
    # )

    # reset_lane_width(
    #     "data/hk/hk_road_net_ped.geojson",
    #     "data/hk/hk_road_net.geojson",
    #     0.2,
    #     1.6,
    #     reset_max_speed=True,
    #     new_max_speed=3.0
    # )

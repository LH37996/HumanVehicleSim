import json
import pandas as pd
import numpy as np
from scipy.spatial import distance

# Function to calculate the closest point on the segment to a point m
def closest_point_on_segment(p1, p2, m):
    p1 = np.array(p1)
    p2 = np.array(p2)
    m = np.array(m)

    line_vec = p2 - p1
    p1_to_m = m - p1
    line_len = np.dot(line_vec, line_vec)
    if line_len == 0:  # p1 and p2 are the same point
        return p1

    t = np.dot(p1_to_m, line_vec) / line_len
    t = np.clip(t, 0, 1)
    closest = p1 + t * line_vec
    return closest

# Function to split a lane by a point
def split_lane(p1, p2, n):
    return [[p1.tolist(), n.tolist()], [n.tolist(), p2.tolist()]]

def add_parking_to_lanes(lanes_file_path, parking_spaces_file_path):
    # Load the lanes data
    with open(lanes_file_path, 'r') as file:
        lanes_data = json.load(file)

    # Load the parking spaces data
    parking_spaces_df = pd.read_csv(parking_spaces_file_path)

    # Extract lanes and parking spaces
    lanes = lanes_data['lanes']
    parking_spaces = parking_spaces_df['parking_space'].apply(lambda x: eval(x)).tolist()

    # To store the results
    added_segments = []
    split_lanes = []

    # Iterate over each parking space and find the closest point on the nearest lane
    for parking_space in parking_spaces:
        closest_distance = float('inf')
        closest_point = None
        closest_lane = None
        closest_segment = None

        # Check each lane segment
        for lane in lanes:
            p1, p2 = lane
            n = closest_point_on_segment(p1, p2, parking_space)
            dist = distance.euclidean(parking_space, n)

            # Update the closest lane and point if necessary
            if dist < closest_distance:
                closest_distance = dist
                closest_point = n
                closest_lane = lane
                closest_segment = (p1, p2)

        # Add the parking space to the nearest lane
        new_segment = [parking_space, closest_point.tolist()]
        added_segments.append(new_segment)

        # Split the closest lane
        split_lane1, split_lane2 = split_lane(np.array(closest_segment[0]), np.array(closest_segment[1]), np.array(closest_point))
        split_lanes.append((closest_lane, [split_lane1, split_lane2]))

        # Update the lanes list by replacing the original segment with the two new segments
        lanes.remove(closest_lane)
        lanes.append(split_lane1)
        lanes.append(split_lane2)

    # Save the updated lanes back to lanes_new.json
    lanes_data['lanes'] = lanes
    with open(lanes_file_path, 'w') as file:
        json.dump(lanes_data, file)

    # Convert results to DataFrame and display
    added_segments_df = pd.DataFrame(added_segments, columns=['Parking Space', 'Closest Point'])
    split_lanes_df = pd.DataFrame([(original, splits) for original, splits in split_lanes], columns=['Original Lane', 'Split Lanes'])

    # # Save results to CSV
    # added_segments_df.to_csv('added_segments.csv', index=False)
    # split_lanes_df.to_csv('split_lanes.csv', index=False)

    # Optionally, print the results to the console
    print("Added Parking Segments:")
    print(added_segments_df)
    print("\nSplit Lanes:")
    print(split_lanes_df)

# Usage
lanes_file_path = 'data/basement/lanes_new.json'
parking_spaces_file_path = 'data/basement/parking_spaces.csv'
add_parking_to_lanes(lanes_file_path, parking_spaces_file_path)

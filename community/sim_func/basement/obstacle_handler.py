### LEGACY CODE ###

import json
import numpy as np
import matplotlib.pyplot as plt


def generate_discrete_points_scaled(rectangle, spacing):
    points = []
    for i in range(4):
        start = np.array(rectangle[i]) * 100
        end = np.array(rectangle[i + 1]) * 100
        distance = np.linalg.norm(end - start)
        num_points = int(distance // spacing) + 1
        for t in np.linspace(0, 1, num_points):
            point = start + t * (end - start)
            points.append(point.tolist())
    return points


def process_obstacles_scaled(input_file, output_file, spacing):
    with open(input_file, 'r') as f:
        data = json.load(f)

    all_points = []
    for rectangle in data['obstacle']:
        points = generate_discrete_points_scaled(rectangle, spacing)
        all_points.extend(points)

    output_data = [all_points]

    with open(output_file, 'w') as f:
        json.dump(output_data, f)

    return all_points


def visualize_points(points):
    points = np.array(points)
    plt.figure(figsize=(10, 10))
    plt.scatter(points[:, 0], points[:, 1], s=1)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Obstacle Points Visualization')
    plt.show()


if __name__ == '__main__':
    input_file = '../data/basement/basement.json'
    output_file = '../data/basement/basement_points.json'
    spacing = 20  # Adjust the spacing as needed

    all_points_scaled = process_obstacles_scaled(input_file, output_file, spacing)
    visualize_points(all_points_scaled)
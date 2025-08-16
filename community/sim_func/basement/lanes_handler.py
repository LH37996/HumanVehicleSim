import json
import csv


def generate_basement_dest(lanes_file, output_csv):
    with open(lanes_file, 'r') as f:
        data = json.load(f)

    points = set()
    for segment in data['lanes']:
        points.add(tuple(segment[0]))
        points.add(tuple(segment[1]))

    special_points = {
        (26000.0, 15283.9): 'ramp1',
        (23932.4, 2000.0): 'ramp2',
        (17600.0, 4379.2): 'ramp3',
        (4163.6, 5300.0): 'ramp4'
    }

    point_names = {}
    point_counter = 1

    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ['name', 'x', 'y']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for point in sorted(points):
            if point in special_points:
                point_name = special_points[point]
            else:
                point_name = f'point{point_counter}'
                point_counter += 1

            point_names[point] = point_name
            writer.writerow({'name': point_name, 'x': point[0], 'y': point[1]})

    return point_names


def generate_edge_cases(lanes_file, basement_csv):
    point_names = generate_basement_dest(lanes_file, basement_csv)

    with open(lanes_file, 'r') as f:
        data = json.load(f)

    edge_cases = []
    for segment in data['lanes']:
        start_point = tuple(segment[0])
        end_point = tuple(segment[1])
        start_name = point_names[start_point]
        end_name = point_names[end_point]
        edge_cases.append((start_name, end_name))

    return edge_cases


if __name__ == '__main__':
    # Define file paths
    lanes_file = '../data/basement/lanes.json'
    basement_csv = '../data/basement/basement_dest.csv'

    # Generate edge cases
    edge_cases = generate_edge_cases(lanes_file, basement_csv)
    # Print the result
    print(len(edge_cases))

import json
import math
from heapq import heappop, heappush
from collections import defaultdict


# Load the graph from the JSON file
def load_graph(filename):
    with open(filename, "r") as file:
        data = json.load(file)
        return data["lanes"]


# Function to calculate the Euclidean distance between two points
def euclidean_distance(point1, point2):
    return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


# Function to find the closest point on a line segment to a given point
def closest_point_on_segment(seg, point):
    (x1, y1), (x2, y2) = seg
    px, py = point
    dx, dy = x2 - x1, y2 - y1
    if dx == dy == 0:
        return (x1, y1)  # the segment's start and end points are the same
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    return (closest_x, closest_y)


# Modify the graph by adding the closest point
def find_closest_point_and_modify_graph(graph, start_point):
    min_distance = float('inf')
    closest_point = None
    segment_to_split = None

    for segment in graph:
        cand_point = closest_point_on_segment(segment, start_point)
        distance = euclidean_distance(start_point, cand_point)
        if distance < min_distance:
            min_distance = distance
            closest_point = cand_point
            segment_to_split = segment

    if segment_to_split:
        graph.remove(segment_to_split)
        graph.append([list(segment_to_split[0]), list(closest_point)])
        graph.append([list(closest_point), list(segment_to_split[1])])

    return closest_point, graph


# Build adjacency list from edge list
def build_adjacency_list(graph):
    adjacency_list = defaultdict(list)
    for edge in graph:
        adjacency_list[tuple(edge[0])].append((tuple(edge[1]), euclidean_distance(edge[0], edge[1])))
        adjacency_list[tuple(edge[1])].append((tuple(edge[0]), euclidean_distance(edge[0], edge[1])))
    return adjacency_list


# A* search algorithm
def a_star_search(graph, start, goal):
    adj_list = build_adjacency_list(graph)
    open_set = []
    heappush(open_set, (0 + euclidean_distance(start, goal), start))
    came_from = {}
    g_score = defaultdict(lambda: float('inf'))
    g_score[start] = 0
    f_score = defaultdict(lambda: float('inf'))
    f_score[start] = euclidean_distance(start, goal)

    while open_set:
        current = heappop(open_set)[1]
        if current == goal:
            # Reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return [list(tup) for tup in path]

        for neighbor, weight in adj_list[current]:
            tentative_g_score = g_score[current] + weight
            if tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = g_score[neighbor] + euclidean_distance(neighbor, goal)
                heappush(open_set, (f_score[neighbor], neighbor))

    return []  # Return an empty list if no path is found


# Main function to execute the program logic
def find_shortest_path(filename, start_point, endpoint):
    start_point = tuple(start_point)
    endpoint = tuple(endpoint)

    graph = load_graph(filename)
    closest_point, modified_graph = find_closest_point_and_modify_graph(graph, start_point)
    if closest_point is None:
        raise Exception("No closest point found")
    path = a_star_search(modified_graph, closest_point, endpoint)
    if path == []:
        path = [closest_point, endpoint]
    # print("Closest point on graph to the start point:", closest_point)
    # print("Path from closest point to endpoint:", path)
    return path


if __name__ == "__main__":
    find_shortest_path()

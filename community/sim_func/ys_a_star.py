import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import LineString
import pickle

# Define global variables
boundary_lines = []


# Load the graph and points data
def load_data(graph_file_path, dest_file_path):
    # G = nx.read_gpickle(graph_file_path)
    with open(graph_file_path, 'rb') as f:
        G = pickle.load(f)

    # Load points data to get positions for plotting
    points_df = pd.read_csv(dest_file_path)

    # # Extract boundary lines from the boundaries data
    # boundaries_df = pd.read_csv('./data/boundaries_with_nan.csv')
    # current_coords = []
    # for _, row in boundaries_df.iterrows():
    #     if pd.isna(row['x']):
    #         if current_coords:
    #             boundary_lines.append(LineString(current_coords))
    #             current_coords = []
    #     else:
    #         current_coords.append((row['x'], row['y']))
    # if current_coords:
    #     boundary_lines.append(LineString(current_coords))
    return G, points_df


# A* algorithm implementation
def heuristic(a, b, G):
    pos_a = np.array(G.nodes[a]['pos'])
    pos_b = np.array(G.nodes[b]['pos'])
    return np.linalg.norm(pos_a - pos_b)


def a_star_search(graph, start, goal):
    open_set = set([start])
    came_from = {}
    g_score = {node: float('inf') for node in graph.nodes}
    g_score[start] = 0
    f_score = {node: float('inf') for node in graph.nodes}
    f_score[start] = heuristic(start, goal, graph)

    while open_set:
        current = min(open_set, key=lambda x: f_score[x])
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        open_set.remove(current)
        for neighbor in graph.neighbors(current):
            tentative_g_score = g_score[current] + graph.edges[current, neighbor]['weight']
            if tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = g_score[neighbor] + heuristic(neighbor, goal, graph)
                if neighbor not in open_set:
                    open_set.add(neighbor)
    return None


# Function to find A* path and return initial_state and latter_destinations
def a_star_path(start, goal, G, points_df):
    path = a_star_search(G, start, goal)

    if not path:
        print('start: ', start)
        print('goal: ', goal)
        return None, None

    # Extract coordinates from points_df for each point in the path
    coordinates = {row['name']: (row['x'], row['y']) for _, row in points_df.iterrows()}

    # Create initial_state list
    initial_state_single = []
    if len(path) > 1:
        initial_state_single.extend(coordinates[path[0]])
        initial_state_single.extend([1, 1])
        initial_state_single.extend(coordinates[path[1]])

    # Create latter_destinations list (as list of lists)
    latter_destinations_single = [list(coordinates[point]) for point in path[2:]]

    return path, initial_state_single, latter_destinations_single


# Function to visualize the graph
def plot_graph(G, points_df, path=None, file_path=None):

    plt.rcParams['font.sans-serif'] = ['SimHei']  # Set the default font to SimHei
    plt.rcParams['axes.unicode_minus'] = False  # Solve the problem that the minus sign '-' is displayed as a square

    pos = {name: (row['x'], row['y']) for name, row in points_df.set_index('name').iterrows()}
    fig, ax = plt.subplots(figsize=(10, 10))
    nx.draw(G, pos, with_labels=True, node_color='cyan', edge_color='gray', ax=ax)
    if path:
        path_edges = list(zip(path, path[1:]))
        nx.draw(G, pos, edgelist=path_edges, edge_color='red', width=2, ax=ax)
    # for line in boundary_lines:
    #     x, y = line.xy
    #     ax.plot(x, y, color='black')
    if file_path:
        plt.savefig(file_path)
    plt.show()


if __name__ == '__main__':
    G_ground, points_df_ground = load_data(
        "./data/ys_graph.gpickle",
        "./data/ys_dest.csv",
    )
    _, processed_intention, latter_destinations_single = a_star_path(
        'ys13栋大门', '东1人行门', G_ground, points_df_ground
    )


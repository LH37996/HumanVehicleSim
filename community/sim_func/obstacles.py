from PIL import Image, ImageFile, ImageDraw
import numpy as np
import matplotlib.pyplot as plt
import json
from tqdm import tqdm
from skimage import measure, morphology
from scipy.spatial import KDTree
from scipy.interpolate import interp1d
from skimage.measure import find_contours
import pandas as pd
import csv
from scipy.spatial.distance import cdist
import ast


def get_obstacle_pixels_from_image(image_path, density):
    # # Load the image
    # image = Image.open(image_path)
    # image_array = np.array(image)
    #
    # # Convert image to binary where red areas are True
    # red_areas = (image_array[:, :, 0] > 200) & (image_array[:, :, 1] < 50) & (image_array[:, :, 2] < 50)
    #
    # # Find contours
    # contours = measure.find_contours(red_areas, 0.5)
    #
    # # Extract points with specified density
    # all_points = []
    # for contour in contours:
    #     num_points = int(len(contour) * density)
    #     interp_func_x = interp1d(np.linspace(0, 1, len(contour)), contour[:, 1], kind='linear')
    #     interp_func_y = interp1d(np.linspace(0, 1, len(contour)), contour[:, 0], kind='linear')
    #     interval = np.linspace(0, 1, num_points)
    #     interpolated_x = interp_func_x(interval)
    #     interpolated_y = interp_func_y(interval)
    #     interpolated_points = np.vstack((interpolated_x, interpolated_y)).T
    #     all_points.extend(interpolated_points)
    #
    # # Convert list of points to a numpy array
    # all_points_array = np.unique(np.array(all_points), axis=0)
    #
    # # Visualization of all points
    # plt.figure(figsize=(10, 6))
    # plt.imshow(image_array)
    # plt.scatter(all_points_array[:, 0], all_points_array[:, 1], color='blue', s=0.1)  # mark points in blue
    # plt.title('Visualization of All Extracted Points')
    # plt.savefig('data/obstacles.jpg')  # Save the image instead of showing it
    # plt.close()
    #
    # return all_points_array

    # Load the image
    image = Image.open(image_path)
    image_array = np.array(image)

    # Improved threshold for red areas considering varying light conditions
    # Adjust these thresholds based on the actual image properties if needed
    red_areas = (image_array[:, :, 0] > 150) & (image_array[:, :, 1] < 100) & (image_array[:, :, 2] < 100)

    # Find contours using a suitable level value, 0.5 is common but adjust based on your thresholding
    contours = measure.find_contours(red_areas, 0.5)

    # Extract points with specified density and use cubic interpolation for smoother contours
    all_points = []
    for contour in contours:
        num_points = int(len(contour) * density)
        if num_points < 2:
            continue  # Avoid errors with contours too small to interpolate
        interp_func_x = interp1d(np.linspace(0, 1, len(contour)), contour[:, 1], kind='cubic')
        interp_func_y = interp1d(np.linspace(0, 1, len(contour)), contour[:, 0], kind='cubic')
        interval = np.linspace(0, 1, num_points)
        interpolated_x = interp_func_x(interval)
        interpolated_y = interp_func_y(interval)
        interpolated_points = np.vstack((interpolated_x, interpolated_y)).T
        all_points.extend(interpolated_points)

    # Remove duplicate points and convert to numpy array
    all_points_array = np.unique(np.array(all_points), axis=0)

    # Visualization improvements for clarity
    plt.figure(figsize=(10, 6))
    plt.imshow(image_array)
    plt.scatter(all_points_array[:, 0], all_points_array[:, 1], color='blue', s=1)  # Larger marker size for visibility
    plt.title('Visualization of All Extracted Points')
    plt.savefig('data/hk/hk_obstacles_points_visualized.jpg')  # Save the image to a specified path
    plt.close()

    return all_points_array


def get_ped_route_obstacle_pixels_from_image(image_path, density, shrink_pixels):
    # Load the image
    image = Image.open(image_path)
    image_array = np.array(image)

    # Convert image to binary where red areas are True
    red_areas = (image_array[:, :, 0] > 150) & (image_array[:, :, 1] < 100) & (image_array[:, :, 2] < 100)

    # Create a mask from red areas
    mask = morphology.binary_dilation(red_areas,
                                      morphology.disk(1))  # Adjust dilation if needed for better mask creation

    # Find contours
    contours = measure.find_contours(mask, 0.5)

    # Shrink the contours inward by 4 pixels using erosion
    erosion_structure = morphology.disk(shrink_pixels)  # Adjusting the erosion to 4 pixels
    shrunk_mask = morphology.binary_erosion(mask, erosion_structure)

    # Recompute contours on the shrunk mask
    shrunk_contours = measure.find_contours(shrunk_mask, 0.5)

    # Extract points with specified density from shrunk contours
    all_points = []
    for contour in shrunk_contours:
        num_points = int(len(contour) * density)
        if num_points < 2:
            continue  # Avoid errors with contours too small to interpolate
        interp_func_x = interp1d(np.linspace(0, 1, len(contour)), contour[:, 1], kind='cubic')
        interp_func_y = interp1d(np.linspace(0, 1, len(contour)), contour[:, 0], kind='cubic')
        interval = np.linspace(0, 1, num_points)
        interpolated_x = interp_func_x(interval)
        interpolated_y = interp_func_y(interval)
        interpolated_points = np.vstack((interpolated_x, interpolated_y)).T
        all_points.extend(interpolated_points)

    # Remove duplicate points and convert to numpy array
    all_points_array = np.unique(np.array(all_points), axis=0)

    # Visualization
    plt.figure(figsize=(10, 6))
    plt.imshow(image_array)
    plt.scatter(all_points_array[:, 0], all_points_array[:, 1], color='blue', s=1)  # Larger marker size for visibility
    plt.title('Visualization of All Points')
    # plt.show()
    # Save the plot to a file instead of showing it
    plt.savefig('data/ped_route_obstacles.png')  # Change the path as needed
    plt.close()

def affine_transform(points, image_coords, target_coords):
    """
    points: 待转换的坐标点，形式为list形式二维坐标构成的list数组
    image_coords：源坐标系的3个坐标
    target_coords：目标坐标系对应的3个坐标
    """
    # 解构输入的坐标点对
    image_coord_1, image_coord_2, image_coord_3 = image_coords
    target_coord_1, target_coord_2, target_coord_3 = target_coords

    # 构建仿射矩阵 A 的输入矩阵（使用增广矩阵来包含平移）
    A = np.array([
        [image_coord_1[0], image_coord_1[1], 1, 0, 0, 0],
        [0, 0, 0, image_coord_1[0], image_coord_1[1], 1],
        [image_coord_2[0], image_coord_2[1], 1, 0, 0, 0],
        [0, 0, 0, image_coord_2[0], image_coord_2[1], 1],
        [image_coord_3[0], image_coord_3[1], 1, 0, 0, 0],
        [0, 0, 0, image_coord_3[0], image_coord_3[1], 1]
    ])

    # 构建目标坐标向量
    B = np.array([
        target_coord_1[0], target_coord_1[1],
        target_coord_2[0], target_coord_2[1],
        target_coord_3[0], target_coord_3[1]
    ])

    # 求解线性方程组以找到仿射变换矩阵的参数
    params = np.linalg.solve(A, B)
    # 重构仿射变换矩阵
    T = np.array([
        [params[0], params[1], params[2]],
        [params[3], params[4], params[5]],
        [0, 0, 1]
    ])

    # 为输入的点添加齐次坐标
    points_homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    # 应用仿射变换
    transformed_points = points_homogeneous @ T.T

    # 返回变换后的坐标（去除齐次坐标部分）
    return transformed_points[:, :2]


def save_numpy_to_json(np_array, filename):
    # Convert the numpy array to a list of lists
    data_list = np_array.tolist()

    # Structure the data in the format of sampled_points.json
    formatted_data = [[point] for point in data_list]

    # Write the structured data to a JSON file
    with open(filename, 'w') as json_file:
        json.dump(formatted_data, json_file, indent=4)

    print(f"Data successfully saved to {filename}")


def transform_test():
    # 测试函数
    points = np.array([[0, 0], [2387, 1608], [0, 1608], [2387, 0]])
    image_coords = [(537.0, 573.0), (2244.0, 990.0), (554.0, 1397.0)]
    target_coords = [(1673.8, -3830.2), (1472.9, -3931.3), (1694.7, -3933.2)]
    transformed_points = affine_transform(points, image_coords, target_coords)
    print(transformed_points)


def get_sampled_points(density, sampled_points_path='data/sampled_points.json'):
    def plot_points(arr, file_path, dpi=100, point_size=1):
        """
        将二维数组中的点绘制到图表中，并将图表保存到指定的文件路径。

        参数:
            arr (np.array): 二维数组，每行表示一个点的x和y坐标。
            file_path (str): 图像保存的路径。
            dpi (int, optional): 图像的分辨率。默认为100。
            point_size (int, optional): 点的大小。默认为5。
        """
        # 检查输入数组的维度和形状
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("输入的数组必须是二维的，并且每行有两个元素（x和y坐标）")
        # 分解数组的列到x和y坐标
        x, y = arr[:, 0], arr[:, 1]
        # 创建图表和轴
        fig, ax = plt.subplots()
        ax.scatter(x, y, s=point_size)  # 设置点的大小
        ax.set_title('Plot of Points')  # 设置图表标题
        ax.set_xlabel('X coordinate')  # 设置x轴标签
        ax.set_ylabel('Y coordinate')  # 设置y轴标签
        # 保存图表到文件，指定分辨率
        plt.savefig(file_path, dpi=dpi)
        plt.close()  # 关闭图表，防止显示
    boundary_pixels = get_obstacle_pixels_from_image('data/hk/hk_ground.jpg', density=density)
    unique_points, counts = np.unique(boundary_pixels, axis=0, return_counts=True)
    duplicates = unique_points[counts > 1]
    print('duplicates: ', duplicates)
    # sampled_points = affine_transform(boundary_pixels,
    #                                   [(558, 1214), (2148, 1249), (2973, 95)],
    #                                   [(-1057.4, 2786.1), (21447.3, 2336.0), (33085.5, 18623.2)])
    sampled_points = boundary_pixels
    plot_points(sampled_points, 'data/hk/obstacle_points.jpg')
    save_numpy_to_json(sampled_points, sampled_points_path)


def evaluate_sampled_points():
    # Load the data from the JSON file
    with open('data/sampled_points.json', 'r') as file:
        points = json.load(file)

    # Convert list of lists to a numpy array for easier distance calculation
    points_array = np.array(points).reshape(-1, 2)

    # Build a KDTree from the points array
    tree = KDTree(points_array)

    # Query the nearest neighbor for each point (excluding itself, hence k=2)
    distances, _ = tree.query(points_array, k=2)

    # Extract the distances to the nearest neighbors (excluding self-distances)
    nearest_neighbor_distances = distances[:, 1]

    # Calculate the average distance to the nearest point
    average_distance = np.mean(nearest_neighbor_distances)

    print(f'Average distance: {average_distance}')


def get_hk_sampled_points(file_path, json_output_path, density=1):
    # 尝试读取数据，处理可能存在的标题行
    try:
        # 尝试不使用标题行读取数据
        data = pd.read_csv(file_path, header=None, names=['x', 'y'], skip_blank_lines=False)
        data['x'] = data['x'].astype(float)
        data['y'] = data['y'].astype(float)
    except ValueError:
        # 如果失败，说明文件可能有标题行，跳过第一行
        data = pd.read_csv(file_path, skip_blank_lines=False)
        data['x'] = data['x'].astype(float)
        data['y'] = data['y'].astype(float)

    # 将数据按空行分组
    boundaries = []
    boundary = []
    for idx, row in data.iterrows():
        if pd.isna(row['x']) or pd.isna(row['y']):
            if boundary:
                boundaries.append(np.array(boundary))
                boundary = []
        else:
            boundary.append([row['x'], row['y']])
    if boundary:
        boundaries.append(np.array(boundary))

    # 对每个边界进行处理
    sampled_points = []
    for boundary in boundaries:
        if len(boundary) > 0:
            # 闭合边界线
            if not np.array_equal(boundary[0], boundary[-1]):
                boundary = np.vstack([boundary, boundary[0]])

            # 计算每个线段的长度
            segment_lengths = np.sqrt(np.sum(np.diff(boundary, axis=0) ** 2, axis=1))
            cumulative_lengths = np.insert(np.cumsum(segment_lengths), 0, 0)

            # 总长度和采样点数
            total_length = cumulative_lengths[-1]
            num_original_points = len(boundary) - 1  # 闭合后多了一个点
            num_sample_points = int(density * num_original_points)

            # 生成等间距的采样点
            sample_distances = np.linspace(0, total_length, num=num_sample_points, endpoint=False)

            # 在边界线上插值得到采样点
            sampled_boundary = []
            for d in sample_distances:
                idx = np.searchsorted(cumulative_lengths, d) - 1
                idx = min(idx, len(boundary) - 2)
                t = (d - cumulative_lengths[idx]) / segment_lengths[idx]
                point = (1 - t) * boundary[idx] + t * boundary[idx + 1]
                sampled_boundary.append(point.tolist())

            sampled_points.extend(sampled_boundary)

    for i, l in enumerate(sampled_points):
        sampled_points[i] = [l]

    # 保存采样点到JSON文件
    with open(json_output_path, 'w') as file:
        json.dump(sampled_points, file)

    # 可视化采样点
    sampled_points_np = np.array(sampled_points)
    plt.scatter(sampled_points_np[:, 0, 0], sampled_points_np[:, 0, 1], color='blue', marker='o', s=10)
    plt.title("Sampled Boundary Points Visualization")
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.grid(True)
    plt.show()


def process_obstacles_to_image(r=100):
    # Load the data from the JSON file
    with open('data/sampled_points.json', 'r') as file:
        points_data = json.load(file)

    # Transform the list of lists into a flat list of tuples
    points = [tuple(point) for sublist in points_data for point in sublist]

    # Define the pixel dimensions based on the specified coordinate boundaries
    width = 35000 + 10000 + 1  # from -10000 to 35000
    height = 20000 + 5000 + 1  # from -5000 to 20000

    # Create an empty image with the specified dimensions, all pixels initially transparent
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Plot the points onto the image with a circle around each point
    for x, y in points:
        # Transform coordinates to image indices
        pixel_x = int(x + 10000)  # shifting the x coordinate right by 10000 and convert to integer
        pixel_y = int(height - (y + 5000))  # shifting and flipping y coordinate and convert to integer
        # Draw a circle with radius 100 pixels
        draw.ellipse([pixel_x - r, pixel_y - r, pixel_x + r, pixel_y + r], fill=(255, 0, 0, 255))

    # Save the image to a PNG file
    output_path = "data/ground_3dmax.png"
    image.save(output_path, "PNG")

    print(f"Image saved to {output_path}")
    return output_path


def process_obstacles_to_image_1024_height(output_path, r=100):
    # Load the data from the JSON file
    with open('data/sampled_points.json', 'r') as file:
        points_data = json.load(file)

    # Transform the list of lists into a flat list of tuples
    points = [tuple(point) for sublist in points_data for point in sublist]

    # Original coordinate boundaries
    original_width = 35000 + 10000 + 1  # from -10000 to 35000
    original_height = 20000 + 5000 + 1  # from -5000 to 20000

    # Calculate the aspect ratio based on original boundaries
    aspect_ratio = original_width / original_height

    # Define the new image dimensions
    height = 1024  # fixed height
    width = int(height * aspect_ratio)  # scaled width to maintain aspect ratio

    # Create an empty image with the new dimensions, all pixels initially transparent
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Recalculate scaling factors for new dimensions
    x_scale = width / original_width
    y_scale = height / original_height

    # Plot the points onto the image with a circle around each point
    for x, y in points:
        # Transform coordinates to new image indices
        pixel_x = int((x + 10000) * x_scale)
        pixel_y = int((height - 1) - (y + 5000) * y_scale)
        # Draw a circle with radius r pixels, scaled by x_scale or y_scale
        draw.ellipse([pixel_x - r * x_scale, pixel_y - r * y_scale, pixel_x + r * x_scale, pixel_y + r * y_scale], fill=(255, 0, 0, 255))

    # Save the image to a PNG file
    image.save(output_path, "PNG")

    # Print the new corner coordinates and image save path
    print(f"Image saved to {output_path}")
    print(f"New image dimensions: {width}x{height}")
    print("Corner coordinates in original space:")
    print(f"Lower-left: ({-10000}, {-5000})")
    print(f"Upper-right: ({35000}, {20000})")

    return output_path


def check_red_pixels(image_path):
    # 调整解压缩炸弹防护的像素限制
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    Image.MAX_IMAGE_PIXELS = None  # 移除像素上限限制

    try:
        # 打开图片
        img = Image.open(image_path)
        # 获取图片的分辨率
        width, height = img.size
        print(f"图片分辨率: {width} x {height}")

        # 加载图片数据
        pixels = img.load()

        # 计算红色像素点数量
        red_count = 0
        for x in tqdm(range(width)):
            for y in range(height):
                r, g, b = pixels[x, y][:3]  # 获取每个像素的RGB值
                if r > 200 and g < 50 and b < 50:  # 判断红色像素点的条件
                    red_count += 1

        # 输出红色像素点的信息
        if red_count > 0:
            print(f"图片中有红色像素点，总共有: {red_count}个。")
        else:
            print("图片中没有红色像素点。")
    except Exception as e:
        print(f"处理图片时发生错误: {e}")


def get_boundaries_with_nan(image_path, interval, output_csv_path, visualization_path):
    """
    获取boundaries_with_nan文件并画出障碍物边界图像
    """
    def simplify_contour(contour, interval):
        return contour[::interval]

    # Load the image and create a binary image where red regions are considered accessible
    image = Image.open(image_path)
    image_np = np.array(image)
    red_channel = image_np[:, :, 0]
    threshold = 150
    binary_image = (red_channel > threshold) & (image_np[:, :, 1] < 100) & (image_np[:, :, 2] < 100)

    # Find contours and simplify them
    contours = find_contours(binary_image, 0.5)
    simplified_contours = [simplify_contour(contour, interval) for contour in contours]

    # Prepare data for CSV output
    points_list = []
    for contour in tqdm(simplified_contours):
        for point in contour:
            points_list.append([point[1], point[0]])  # (col, row) to (x, y) conversion
        points_list.append([np.nan, np.nan])  # Separate each group with NaN

    # Save to CSV
    df = pd.DataFrame(points_list, columns=["x", "y"])
    df.to_csv(output_csv_path, index=False)

    # Plot and save the visualization
    plt.figure(figsize=(10, 6))
    for contour in tqdm(simplified_contours):
        plt.plot(contour[:, 1], contour[:, 0], linewidth=2)
    plt.gca().invert_yaxis()  # Invert y-axis to match image coordinates
    plt.axis('off')
    plt.savefig(visualization_path, bbox_inches='tight')
    plt.close()

    return output_csv_path, visualization_path


def get_boundaries_with_nan_enhanced(image_path, interval, output_csv_path, visualization_path):
    def simplify_contour(contour, interval):
        return contour[::interval]

    # Load the image and create a binary image where specific color regions are considered
    image = Image.open(image_path)
    image_np = np.array(image)
    red_channel = image_np[:, :, 0]
    green_channel = image_np[:, :, 1]
    blue_channel = image_np[:, :, 2]

    # Adjusted threshold for better contour extraction
    threshold_red = 50  # Lower red threshold if red is not bright enough
    threshold_other = 200  # Higher threshold for other channels if interference is less

    binary_image = (red_channel > threshold_red) & (green_channel < threshold_other) & (blue_channel < threshold_other)

    # Find contours and simplify them
    contours = find_contours(binary_image, 0.5)
    simplified_contours = [simplify_contour(contour, interval) for contour in contours]

    # Prepare data for CSV output
    points_list = []
    for contour in tqdm(simplified_contours):
        for point in contour:
            points_list.append([point[1], point[0]])  # (col, row) to (x, y) conversion
        points_list.append([np.nan, np.nan])  # Separate each group with NaN

    # Save to CSV
    df = pd.DataFrame(points_list, columns=["x", "y"])
    df.to_csv(output_csv_path, index=False)

    # Plot and save the visualization
    plt.figure(figsize=(10, 6))
    for contour in tqdm(simplified_contours):
        plt.plot(contour[:, 1], contour[:, 0], linewidth=2)
    plt.gca().invert_yaxis()  # Invert y-axis to match image coordinates
    plt.axis('off')
    plt.savefig(visualization_path, bbox_inches='tight')
    plt.close()

    return output_csv_path, visualization_path


def transform_coord_from_ue_to_image(community):
    """
    将标注好的UE坐标转换成对应的像素坐标
    """
    def read_coordinates_from_csv_x_y(file_path):
        coordinates = []
        with open(file_path, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                x, y = float(row['x']), float(row['y'])  # 确保x和y被转换为浮点数
                coordinates.append([x, y])
        return coordinates

    def write_coordinates_to_csv_x_y(coordinates, output_path):
        # 读取原始数据
        try:
            with open(output_path, mode='r', newline='', encoding='utf-8') as file:
                reader = csv.reader(file)
                header = next(reader)  # 读取表头
                rows = list(reader)
        except FileNotFoundError:
            # 文件不存在时创建新文件并设置表头
            header = ['x', 'y']
            rows = []

        # 找到目标列在表头中的索引
        x_index = header.index('x') if 'x' in header else None
        y_index = header.index('y') if 'y' in header else None

        # 更新数据
        for i, coord in enumerate(coordinates):
            if i >= len(rows):
                rows.append([''] * len(header))  # 确保有足够的列
            if x_index is not None:
                rows[i][x_index] = coord[0]
            if y_index is not None:
                rows[i][y_index] = coord[1]

        # 写回数据
        with open(output_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)

    def read_coordinates_from_csv_p_s(file_path):
        coordinates = []
        with open(file_path, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                # 分别处理每个坐标点
                starting_point = ast.literal_eval(row['starting_point'])
                parking_space = ast.literal_eval(row['parking_space'])
                coordinates.append(starting_point)
                coordinates.append(parking_space)
        return coordinates

    def write_coordinates_to_csv_p_s(coordinates, output_path):
        # 读取原始数据
        try:
            with open(output_path, mode='r', newline='', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                fieldnames = reader.fieldnames  # 获取列名
                rows = list(reader)
        except FileNotFoundError:
            # 文件不存在时创建新文件并设置列名
            fieldnames = ['starting_point', 'parking_space']
            rows = []
        # 找到目标列在列名列表中的索引
        sp_index = fieldnames.index('starting_point') if 'starting_point' in fieldnames else None
        ps_index = fieldnames.index('parking_space') if 'parking_space' in fieldnames else None
        # 更新数据
        for i in range(min(len(coordinates) // 2, len(rows))):
            if sp_index is not None:
                rows[i][fieldnames[sp_index]] = coordinates[2 * i]
            if ps_index is not None:
                rows[i][fieldnames[ps_index]] = coordinates[2 * i + 1]
        # 写回数据
        with open(output_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    if community == "hk":
        dest_csv_path = "data/hk/hk_dest.csv"
        basement_dest_csv_path = "data/hk/basement/hk_basement_dest.csv"
        parking_spaces_csv_path = "data/hk/basement/hk_parking_spaces.csv"
        ue_coords = [(-623700.0, 26830.0), (-650200.0, 25640.0), (-612230.0, 38710.0)]
        img_coords = [(1042.0, 616.0), (130.0, 757.0), (1518.0, 941.0)]
    elif community == "xy":
        dest_csv_path = "data/xy/xy_dest.csv"
        basement_dest_csv_path = "data/xy/basement/xy_basement_dest.csv"
        parking_spaces_csv_path = "data/xy/basement/xy_parking_spaces.csv"
        ue_coords = [(167380.0, -383020.0), (147290.0, -393130.0), (169470.0, -393320.0)]
        img_coords = [(537.0, 573.0), (2244.0, 990.0), (554.0, 1397.0)]
    else:
        raise ValueError("Community must be either 'hk' or 'xy'")

    write_coordinates_to_csv_x_y(
        affine_transform(
            np.array(read_coordinates_from_csv_x_y(dest_csv_path)),
            ue_coords, img_coords
        ),
        dest_csv_path
    )
    write_coordinates_to_csv_x_y(
        affine_transform(
            np.array(read_coordinates_from_csv_x_y(basement_dest_csv_path)),
            ue_coords, img_coords
        ),
        basement_dest_csv_path
    )
    write_coordinates_to_csv_p_s(
        affine_transform(
            np.array(read_coordinates_from_csv_p_s(parking_spaces_csv_path)),
            ue_coords, img_coords
        ),
        parking_spaces_csv_path
    )


def transform_lanes_coord_from_ue_to_image(input_filepath, output_filepath, image_coords, target_coords):
    # 定义仿射变换函数
    def affine_transform(points, image_coords, target_coords):
        image_coord_1, image_coord_2, image_coord_3 = image_coords
        target_coord_1, target_coord_2, target_coord_3 = target_coords

        A = np.array([
            [image_coord_1[0], image_coord_1[1], 1, 0, 0, 0],
            [0, 0, 0, image_coord_1[0], image_coord_1[1], 1],
            [image_coord_2[0], image_coord_2[1], 1, 0, 0, 0],
            [0, 0, 0, image_coord_2[0], image_coord_2[1], 1],
            [image_coord_3[0], image_coord_3[1], 1, 0, 0, 0],
            [0, 0, 0, image_coord_3[0], image_coord_3[1], 1]
        ])

        B = np.array([
            target_coord_1[0], target_coord_1[1],
            target_coord_2[0], target_coord_2[1],
            target_coord_3[0], target_coord_3[1]
        ])

        params = np.linalg.solve(A, B)
        T = np.array([
            [params[0], params[1], params[2]],
            [params[3], params[4], params[5]],
            [0, 0, 1]
        ])

        transformed_points = []
        for point in points:
            point_homogeneous = np.array([point[0], point[1], 1])
            transformed_point = point_homogeneous @ T.T
            transformed_points.append(transformed_point[:2].tolist())

        return transformed_points

    with open(input_filepath, 'r') as file:
        data = json.load(file)

    transformed_lanes = []
    for lane in data['lanes']:
        transformed_lane = [affine_transform([point], image_coords, target_coords)[0] for point in lane]
        transformed_lanes.append(transformed_lane)

    output_data = {'transformed_lanes': transformed_lanes}
    with open(output_filepath, 'w') as outfile:
        json.dump(output_data, outfile, indent=4)

    print("Transformation complete. The transformed data is saved in:", output_filepath)


def add_ramp_segments(hk_lanes_path, hk_dest_csv_path):
    """
    对于hk和xy小区，在lanes.json文件中加上通向ramp的车道。
    """
    # Load the JSON file with the lane data
    with open(hk_lanes_path, 'r') as file:
        hk_lanes = json.load(file)

    # Load the CSV file
    hk_dest_df = pd.read_csv(hk_dest_csv_path)

    # Function to calculate the Euclidean distance between two points
    def distance(point1, point2):
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    # Function to find the closest point on any line segment to a given point
    def find_closest_point(point, lanes):
        min_distance = float('inf')
        closest_point = None
        for lane in lanes:
            for line_point in lane:
                dist = distance(point, line_point)
                if dist < min_distance:
                    min_distance = dist
                    closest_point = line_point
        return closest_point

    # Filter the DataFrame for rows where the name starts with "ramp"
    ramps = hk_dest_df[hk_dest_df['name'].str.startswith('ramp')]

    # Iterate over each ramp point and find the closest point in the lanes
    for index, ramp in ramps.iterrows():
        ramp_point = (ramp['x'], ramp['y'])
        closest_point = find_closest_point(ramp_point, hk_lanes['lanes'])
        # Add the new line segment to the lanes
        hk_lanes['lanes'].append([list(ramp_point), closest_point])

    # Save the modified data back to JSON
    with open(hk_lanes_path, 'w') as file:
        json.dump(hk_lanes, file)

    return hk_lanes


if __name__ == '__main__':
    get_sampled_points(1, 'data/hk/hk_sampled_points.json')
    evaluate_sampled_points()

    # process_obstacles_to_image(r=20)
    # process_obstacles_to_image_1024_height("data/ground_3dmax_1024height.png", r=20)
    # check_red_pixels('data/ground_3dmax.png')

    # transform_test()

    # get_boundaries_with_nan_enhanced(
    #     "data/hk/hk_ground.jpg",
    #     10,
    #     "data/hk/hk_boundaries_with_nan.csv",
    #     "data/hk/hk_boundaries.png"
    # )

    # get_boundaries_with_nan_enhanced(
    #     "data/xy/xy_ground.jpg",
    #     10,
    #     "data/xy/xy_boundaries_with_nan.csv",
    #     "data/xy/xy_boundaries.png"
    # )

    # 已运行hk
    # transform_coord_from_ue_to_image("hk")
    # transform_lanes_coord_from_ue_to_image(
    #     "data/hk/basement/hk_lanes_ue.json",
    #     "data/hk/basement/hk_lanes.json",
    #     [(-623700.0, 26830.0), (-650200.0, 25640.0), (-612230.0, 38710.0)],
    #     [(1042.0, 616.0), (130.0, 757.0), (1518.0, 941.0)]
    # )

    # get_hk_sampled_points(
    #     "data/hk/hk_boundaries_with_nan.csv",
    #     "data/hk/hk_sampled_points.json",
    #     10
    # )

    # xy，已运行
    # transform_coord_from_ue_to_image("xy")
    # transform_lanes_coord_from_ue_to_image(
    #     "data/xy/basement/xy_lanes_ue.json",
    #     "data/xy/basement/xy_lanes.json",
    #     [(167380.0, -383020.0), (147290.0, -393130.0), (169470.0, -393320.0)],
    #     [(537.0, 573.0), (2244.0, 990.0), (554.0, 1397.0)]
    # )

    # add_ramp_segments("data/xy/basement/xy_lanes.json", )

    # get_ped_route_obstacle_pixels_from_image('data/ground.jpg', 10, 5)

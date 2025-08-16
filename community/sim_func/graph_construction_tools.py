import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


def plot_dest_on_img(file_path, img_path, save_path):
    """
    把hk_dest中标注的点可视化在像素图上
    """
    # Load the CSV file
    hk_dest_df = pd.read_csv(file_path)

    # Load the background image
    background_img = Image.open(img_path)

    # Extracting coordinates and names from the dataframe
    x_coords = hk_dest_df['x']
    y_coords = hk_dest_df['y']
    names = hk_dest_df['name']

    # Set up the plot
    plt.figure(figsize=(10, 10))
    plt.imshow(background_img)

    # Plot the points on the image
    plt.scatter(x_coords, y_coords, color='blue', s=10)

    # Annotate each point with its name
    for i in range(len(names)):
        plt.text(x_coords[i], y_coords[i], names[i], fontsize=8, color='white', ha='center', va='bottom')

    # Hide the axes
    plt.axis('off')

    # Save the plot to the specified path
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0, dpi=300)

    # Print the path where the file is saved
    print(f"The file has been saved at: {save_path}")


if __name__ == '__main__':
    plot_dest_on_img(
        "data/xy/xy_dest.csv",
        "data/xy/xy_ground.jpg",
        "data/xy/xy_dest_visualized.png"
    )

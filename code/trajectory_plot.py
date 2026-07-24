import numpy as np
import matplotlib.pyplot as plt

def plot_trajectory(center,shape,num_points):
    # Parameters for the "S" shape
    height = 20  # mm
    width = 20    # mm
    num_points = num_points
    center = center
    if shape == "S":	
        # Define sections of the "S" shape
        num_arc_points = num_points //8  # Approximate points for each arc

        # Top arc (half-circle, counterclockwise)
        theta_top_big = np.linspace(np.pi/2, 3*np.pi/2, num_arc_points*3)
        top_x = (width / 2) * np.cos(theta_top_big)
        top_y = (height / 2) * np.sin(theta_top_big)+ height / 2
        theta_top_small = np.linspace(0, np.pi/2,num_arc_points)
        top_x_small = (width / 4) * np.cos(theta_top_small)
        top_y_small = (height / 4) * np.sin(theta_top_small)+ 3*height / 4
        # Bottom arc (half-circle, clockwise)
        theta_bottom_big = np.linspace(-np.pi/2, np.pi/2, num_arc_points*3)
        bottom_x = (width / 2) * np.cos(theta_bottom_big)
        bottom_y = (height / 2) * np.sin(theta_bottom_big) - height / 2
        theta_bottom_small = np.linspace(-np.pi/2, -np.pi, num_arc_points)
        bottom_x_small = (width / 4) * np.cos(theta_bottom_small)
        bottom_y_small = (height / 4) * np.sin(theta_bottom_small) -3*height / 4
        # Combine all segments
        x_coords = np.concatenate([top_x_small,top_x, bottom_x, bottom_x_small])
        y_coords = np.concatenate([top_y_small,top_y, bottom_y,  bottom_y_small])

        # Plot the trajectory
        plt.figure(figsize=(4, 6))
        plt.plot(x_coords, y_coords, 'bo-', markersize=3, label="S Trajectory")
        plt.scatter([center[0]], [center[1]], color='r', label="Center (0,0)", zorder=3)
        plt.xlabel("X (mm)")
        plt.ylabel("Y (mm)")
        plt.title("S-Shaped Trajectory (20mm Height, 20mm Width)")
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.grid(True)
        plt.savefig("trajectory_S.png", dpi=300)

    elif shape == "R":
        # Define sections of the "R" shape
        num_arc_points = num_points // 3  # Points for the half-circle
        num_line_points = num_points // 3  # Points for the vertical line
        num_diag_points = num_points - (num_arc_points + num_line_points)  # Remaining for diagonal

        # Vertical line (left side of "R")
        line_x = np.full(num_line_points, -width / 2)  # Constant x for vertical line
        line_y = np.linspace(-height / 2, height / 2, num_line_points)

        # Right-side half-circle (top part of "R", clockwise)
        # Generate theta values from 0 to 2π (full ellipse)
        theta_arc = np.linspace(-np.pi/2, np.pi/2, num_arc_points)  # Right half-circle
        arc_x = (3*width/4) * np.cos(theta_arc)-width / 2
        arc_y = (height / 4) * np.sin(theta_arc) + height / 4

        # Diagonal line (lower leg of "R")
        diag_x = np.linspace(-width / 2, width / 2, num_diag_points)
        diag_y = np.linspace(0, -height / 2, num_diag_points)

        # Combine all segments
        x_coords = np.concatenate([line_x, arc_x, diag_x])
        y_coords = np.concatenate([line_y, arc_y, diag_y])

        # Plot the trajectory
        plt.figure(figsize=(4, 6))
        plt.plot(x_coords, y_coords, 'bo-', markersize=3, label="R Trajectory")
        plt.scatter([0], [0], color='r', label="Center (0,0)", zorder=3)
        plt.xlabel("X (mm)")
        plt.ylabel("Y (mm)")
        plt.title("R-Shaped Trajectory (10mm Height, 5mm Width)")
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.grid(True)
        plt.savefig("trajectory_R.png", dpi=300)
    
    elif shape == "L":
        num_vertical_points = int(0.7 * num_points)  # More points for the vertical line
        num_horizontal_points = num_points - num_vertical_points  # Remaining for horizontal

        # Vertical line (longer segment of "L")
        vertical_x = np.full(num_vertical_points, -width / 2)  # Constant x for vertical line
        vertical_y = np.linspace(-height / 2, height / 2, num_vertical_points)

        # Horizontal line (shorter segment of "L")
        horizontal_x = np.linspace(-width / 2, width / 2, num_horizontal_points)
        horizontal_y = np.full(num_horizontal_points, -height / 2)  # Constant y for horizontal line

        # Combine both segments
        x_coords = np.concatenate([vertical_x, horizontal_x])
        y_coords = np.concatenate([vertical_y, horizontal_y])

        # Plot the trajectory
        plt.figure(figsize=(4, 6))
        plt.plot(x_coords, y_coords, 'bo-', markersize=3, label="L Trajectory")
        plt.scatter([0], [0], color='r', label="Center (0,0)", zorder=3)
        plt.xlabel("X (mm)")
        plt.ylabel("Y (mm)")
        plt.title("L-Shaped Trajectory (10mm Height, 5mm Width)")
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.grid(True)
        plt.savefig("trajectory_L.png", dpi=300)

    elif shape == "square":
        # Compute corner points
        x_min, x_max = center[0] - width / 2, center[0] + width / 2
        y_min, y_max = center[1] - height / 2, center[1] + height / 2

        # Distribute points along the perimeter in a clockwise direction
        points_per_side = num_points // 4  # Approximate points per side

        # Top side (right to left)
        top_x = np.linspace(x_max, x_min, points_per_side, endpoint=False)
        top_y = np.full_like(top_x, y_max)

        # Left side (top to bottom)
        left_x = np.full(points_per_side, x_min)
        left_y = np.linspace(y_max, y_min, points_per_side, endpoint=False)

        # Bottom side (left to right)
        bottom_x = np.linspace(x_min, x_max, points_per_side, endpoint=False)
        bottom_y = np.full_like(bottom_x, y_min)

        # Right side (bottom to top)
        right_x = np.full(points_per_side, x_max)
        right_y = np.linspace(y_min, y_max, points_per_side, endpoint=False)

        # Combine all points
        x_coords = np.concatenate([top_x, left_x, bottom_x, right_x])
        y_coords = np.concatenate([top_y, left_y, bottom_y, right_y])

        # Close the loop by adding the first point at the end
        x_coords = np.append(x_coords, x_coords[0])
        y_coords = np.append(y_coords, y_coords[0])

        # Plot the trajectory
        plt.figure(figsize=(5, 5))
        plt.plot(x_coords, y_coords, 'bo-', markersize=3, label="Trajectory")
        plt.scatter([center[0]], [center[1]], color='r', label="Center (0,0)", zorder=3)
        plt.xlabel("X (mm)")
        plt.ylabel("Y (mm)")
        plt.title("Clockwise Rectangular Trajectory (10mm x 10mm)")
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.legend()
        plt.grid(True)
        plt.savefig("trajectory_square.png", dpi=300)
    

    trajectory_points = np.column_stack((x_coords, y_coords))

    return trajectory_points

if __name__ == '__main__':
    center = (0, 0)
    shape = "R"
    num_points = 100
    plot_trajectory(center,shape,num_points)
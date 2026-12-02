import numpy as np


def point_to_segment_dist(x1, y1, x2, y2, x3, y3):
    """
    Calculate the closest distance between point(x3, y3) and a line segment with two endpoints (x1, y1), (x2, y2)

    """
    px = x2 - x1
    py = y2 - y1

    if px == 0 and py == 0:
        return np.linalg.norm((x3-x1, y3-y1))

    u = ((x3 - x1) * px + (y3 - y1) * py) / (px * px + py * py)

    if u > 1:
        u = 1
    elif u < 0:
        u = 0

    # (x, y) is the closest point to (x3, y3) on the line segment
    x = x1 + u * px
    y = y1 + u * py

    return np.linalg.norm((x - x3, y-y3))

def vector_from_wall_to_robot(robot_pos, robot_radius, walls):
    px, py = robot_pos
    min_distance = float('inf')
    closest_wall = None
    adjusted_vector = None
    is_collision = False

    for wall in walls:
        x, y, width, height = wall

        # Find the closest point on the rectangle to the robot
        closest_x = max(x, min(px, x + width))
        closest_y = max(y, min(py, y + height))

        # Calculate the vector from the wall to the robot
        vx = px - closest_x
        vy = py - closest_y
        distance = np.sqrt(vx**2 + vy**2)

        # Check if this wall is closer
        if distance < min_distance:
            min_distance = distance
            wall_x = closest_x
            wall_y = closest_y
            closest_wall = wall
            if distance > 0:
                # Scale the vector to account for the robot's radius
                scale = max(0, (distance - robot_radius) / distance)
                adjusted_vector = (vx * scale, vy * scale)
            else:
                adjusted_vector = (0, 0)

    adjusted_distance = max(0, min_distance - robot_radius)
    position_wall = [wall_x,wall_y]
    is_collision = min_distance <= robot_radius

    return closest_wall, adjusted_vector, adjusted_distance, is_collision, position_wall

def does_circle_intersect_rectangle(cx, cy, r, rect, return_distance=False):
    """
    Check if a circle intersects with a rectangle, or return the distance.

    Parameters:
    - cx, cy: Center of the circle
    - r: Radius of the circle
    - rect: (x, y, width, height)
    - return_distance: If True, returns the distance instead of a boolean

    Returns:
    - If return_distance is False, returns True if circle intersects the rectangle, else False.
    - If return_distance is True, returns the shortest distance from the circle center to the rectangle.
    """
    x, y, width, height = rect

    # Find the closest point on the rectangle to the circle center
    # closest_x = max(x, min(cx, x + width))
    closest_y = max(y, min(cy, y + height))
    if 0 < x:
        closest_x = x
    elif 0 > x:
        closest_x = x + width
    # else:
    #     closest_x = cx

    # Calculate the distance from the circle center to this point
    distance = np.sqrt((closest_x - cx)**2 + (closest_y - cy)**2)
    if return_distance:
        return max(0, distance - r)  # Subtract radius if needed for actual circle distance

    return distance <= r

def does_circle_trajectory_intersect_rectangle(start_position, end_position, r, rect):
    """
    Check if a circular robot's trajectory intersects a rectangle.

    Parameters:
    - start_position: (x, y) start point of the trajectory
    - end_position: (x, y) end point of the trajectory
    - r: Radius of the circle
    - rect: Tuple (x, y, width, height) representing the rectangle

    Returns:
    - True if the circular trajectory intersects the rectangle, False otherwise
    """
    x, y, width, height = rect
    # Check if the start or end of the trajectory intersects the rectangle
    if does_circle_intersect_rectangle(start_position[0], start_position[1], r, rect) or \
       does_circle_intersect_rectangle(end_position[0], end_position[1], r, rect):
        return True

    # Rectangle edges as line segments
    edges = [
        ((x, y), (x + width, y)),  # Bottom edge
        ((x + width, y), (x + width, y + height)),  # Right edge
        ((x + width, y + height), (x, y + height)),  # Top edge
        ((x, y + height), (x, y)),  # Left edge
    ]

    # Check if the trajectory intersects any edge, accounting for the radius
    for edge in edges:
        if does_circle_segment_intersect_line(start_position, end_position, r, edge[0], edge[1]):
            return True

    return False


def does_circle_segment_intersect_line(start, end, r, line_start, line_end):
    """
    Check if a circle's trajectory segment intersects a line segment.

    Parameters:
    - start, end: Start and end points of the circle's trajectory
    - r: Radius of the circle
    - line_start, line_end: Start and end points of the line segment

    Returns:
    - True if the trajectory intersects the line, False otherwise
    """
    # Use a helper function to compute the closest distance from a point to a line segment
    dist = point_to_segment_dist(line_start[0], line_start[1], line_end[0], line_end[1], start[0], start[1])
    if dist <= r:
        return True

    dist = point_to_segment_dist(line_start[0], line_start[1], line_end[0], line_end[1], end[0], end[1])
    return dist <= r

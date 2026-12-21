#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                       StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 2B Planning Node of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  Responsibilities:
*    - Subscribe to /map (TRANSIENT_LOCAL) and /odom
*    - Build a costmap by inflating every occupied cell by INFLATION_CELLS
*    - Run A* to find a path from current pose to each goal in sequence
*    - Publish each path on /ebot_path (TRANSIENT_LOCAL, exactly 10 poses)
*    - Call /spawn_ore_package (std_srvs/srv/Trigger) after step 1 path is done
*
*  Topics / Services used:
*    Subscribing : /map  (nav_msgs/msg/OccupancyGrid)  TRANSIENT_LOCAL
*                  /odom (nav_msgs/msg/Odometry)
*    Publishing  : /ebot_path (nav_msgs/msg/Path)       TRANSIENT_LOCAL
*    Service     : /spawn_ore_package (std_srvs/srv/Trigger)  called once after step 1
*
*****************************************************************************************
'''

# Team ID:
# Author List:
# Filename:     task2B_planning.py

################### IMPORTS #######################

import rclpy
import sys
import math
import heapq

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from std_srvs.srv import Trigger


################### PLANNER CONSTANTS #######################

# How many grid cells to inflate around every occupied cell.
# 4 cells at typical 0.1 m/cell resolution = 0.4 m clearance — a safe default
# that balances path length (EP score) against collision risk.
# Increase to 5-6 if the eBot clips rocks; decrease to 3 for a higher EP score.
INFLATION_CELLS = 4

# Occupancy threshold: cells at or above this value are treated as obstacles.
OCCUPIED_THRESHOLD = 50

# A* heuristic weight. 1.0 = classic A* (optimal path).
# Slightly above 1 (e.g. 1.05) speeds up search with minimal path length penalty.
HEURISTIC_WEIGHT = 1.0

# 8-connected movement. Cost for diagonal vs cardinal moves.
CARDINAL_COST   = 1.0
DIAGONAL_COST   = math.sqrt(2.0)

# Goals for the two-step mission (world frame, metres).
# Step 1: drive to the Arm pose, pick up ore, return Home.
# Step 2: drive to Ore drop pose, return Home.
# These coordinates match the default Task 2B world. Adjust if your world differs.
#
# Format: list of (x, y) world-frame waypoints the planner will chain together.
# The path published on /ebot_path must contain EXACTLY 10 poses (Task 1C contract).
# We therefore split the mission into two separate 10-pose paths:
#   Path 1  (step 1): Home -> ... -> Arm pose -> ... -> Home      (10 waypoints)
#   Path 2  (step 2): Home -> ... -> Ore drop  -> ... -> Home     (10 waypoints)
#
# A* produces a dense cell-by-cell path. We down-sample it to exactly 10 evenly
# spaced poses so the navigation node receives the format it expects.

# Named locations (world frame). Read from the image labels:
#   Home         ~ bottom-left  of the arena
#   Arm pose     ~ left side, above Home
#   Ore drop     ~ right side
# Fine-tune these after inspecting the Gazebo world or the /map origin.
HOME_POSE     = (0.0,  0.0)   # eBot starts here; adjust if /odom origin differs
ARM_POSE      = (0.0,  3.0)   # Green  marker in the screenshot — tune as needed
ORE_DROP_POSE = (5.0,  2.0)   # Magenta marker in the screenshot — tune as needed

# Step definitions: each step is a list of (x, y) goals visited in order.
# The planner chains A* segments between consecutive goals to build one long path,
# then down-samples that path to exactly 10 waypoints.
STEP1_GOALS = [ARM_POSE, HOME_POSE]          # go to arm, come back
STEP2_GOALS = [ORE_DROP_POSE, HOME_POSE]     # go to drop, come back

WAYPOINTS_PER_PATH = 10   # Navigation node contract: exactly 10 poses per path


################### NODE CLASS #######################

class Task2BPlanner(Node):
    '''
    A* path planner for Task 2B.

    State machine:
      WAIT_MAP  -> WAIT_ODOM -> PLAN_STEP1 -> WAIT_NAV1
                                           -> SPAWN_ORE
                                           -> PLAN_STEP2 -> WAIT_NAV2 -> DONE
    '''

    def __init__(self):
        super().__init__(
            'task2b_planning_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # ── QoS profiles ──────────────────────────────────────────────────────
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # ── Subscriptions ──────────────────────────────────────────────────────
        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self._map_cb, latched_qos)

        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)

        # ── Publishers ─────────────────────────────────────────────────────────
        self.path_pub = self.create_publisher(Path, '/ebot_path', latched_qos)

        # ── Service clients ────────────────────────────────────────────────────
        self.spawn_client = self.create_client(Trigger, '/spawn_ore_package')

        # ── Internal state ─────────────────────────────────────────────────────
        self.map_data   = None   # OccupancyGrid message
        self.costmap    = None   # inflated binary grid (list of lists)
        self.odom_pose  = None   # (x, y) latest odometry position

        self.state          = 'WAIT_MAP'
        self.step1_done     = False
        self.step2_done     = False
        self.spawn_sent     = False
        self.nav1_complete  = False   # set when nav node reaches waypoint 10

        # Timer drives the planning state machine at 2 Hz (cheap polling).
        self.timer = self.create_timer(0.5, self._tick)

        self.get_logger().info('Task 2B Planning node started — waiting for /map ...')

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────────

    def _map_cb(self, msg: OccupancyGrid):
        '''Receive the occupancy grid and build the inflated costmap.'''
        if self.map_data is not None:
            return   # map is static; only process once

        self.map_data = msg
        self._build_costmap()
        self.get_logger().info(
            f'Map received: {msg.info.width}x{msg.info.height} cells, '
            f'resolution={msg.info.resolution:.3f} m/cell. '
            f'Costmap built with inflation={INFLATION_CELLS} cells.')

        if self.state == 'WAIT_MAP':
            self.state = 'WAIT_ODOM'

    def _odom_cb(self, msg: Odometry):
        '''Cache the latest odometry position.'''
        p = msg.pose.pose.position
        self.odom_pose = (float(p.x), float(p.y))

        if self.state == 'WAIT_ODOM':
            self.state = 'PLAN_STEP1'

    # ──────────────────────────────────────────────────────────────────────────
    # State machine tick
    # ──────────────────────────────────────────────────────────────────────────

    def _tick(self):
        '''Called at 2 Hz. Drives the planning state machine.'''

        if self.state == 'WAIT_MAP':
            self.get_logger().info('Waiting for /map ...', throttle_duration_sec=5.0)

        elif self.state == 'WAIT_ODOM':
            self.get_logger().info('Waiting for first /odom fix ...', throttle_duration_sec=5.0)

        elif self.state == 'PLAN_STEP1':
            self.get_logger().info('Planning step 1 path ...')
            path = self._plan_mission(self.odom_pose, STEP1_GOALS)
            if path is None:
                self.get_logger().error('A* failed for step 1 — retrying next tick.')
                return
            self._publish_path(path)
            self.get_logger().info(
                f'Step 1 path published ({len(path)} poses) on /ebot_path.')
            self.state = 'WAIT_NAV1'

        elif self.state == 'WAIT_NAV1':
            # Poll odom to detect when the eBot has returned close to Home after step 1.
            if self.odom_pose is not None:
                dist_to_home = math.hypot(
                    self.odom_pose[0] - HOME_POSE[0],
                    self.odom_pose[1] - HOME_POSE[1])
                if dist_to_home < 0.35:
                    self.get_logger().info('eBot returned Home after step 1.')
                    self.state = 'SPAWN_ORE'

        elif self.state == 'SPAWN_ORE':
            if not self.spawn_sent:
                self._call_spawn_ore()
            # _call_spawn_ore sets state to PLAN_STEP2 in the response callback

        elif self.state == 'PLAN_STEP2':
            self.get_logger().info('Planning step 2 path ...')
            path = self._plan_mission(self.odom_pose, STEP2_GOALS)
            if path is None:
                self.get_logger().error('A* failed for step 2 — retrying next tick.')
                return
            self._publish_path(path)
            self.get_logger().info(
                f'Step 2 path published ({len(path)} poses) on /ebot_path.')
            self.state = 'WAIT_NAV2'

        elif self.state == 'WAIT_NAV2':
            if self.odom_pose is not None:
                dist_to_home = math.hypot(
                    self.odom_pose[0] - HOME_POSE[0],
                    self.odom_pose[1] - HOME_POSE[1])
                if dist_to_home < 0.35:
                    self.get_logger().info('Step 2 complete. Mission finished.')
                    self.state = 'DONE'

        elif self.state == 'DONE':
            pass   # nothing left to do

    # ──────────────────────────────────────────────────────────────────────────
    # Costmap construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build_costmap(self):
        '''
        Build a binary costmap from the OccupancyGrid.

        Every cell whose occupancy value >= OCCUPIED_THRESHOLD is marked occupied.
        Then a square inflation pass grows every occupied cell outward by
        INFLATION_CELLS in all eight directions (Manhattan-distance dilation).

        Result: self.costmap[row][col] == True  →  cell is blocked (inflated obstacle)
                self.costmap[row][col] == False →  cell is free
        '''
        info   = self.map_data.info
        width  = info.width
        height = info.height
        data   = self.map_data.data

        # Step 1: raw occupied mask
        occupied = [[False] * width for _ in range(height)]
        for row in range(height):
            for col in range(width):
                idx = row * width + col
                val = data[idx]
                if val >= OCCUPIED_THRESHOLD:
                    occupied[row][col] = True

        # Step 2: inflate using a square kernel of radius INFLATION_CELLS
        costmap = [row_data[:] for row_data in occupied]   # deep copy

        for row in range(height):
            for col in range(width):
                if occupied[row][col]:
                    r_min = max(0,      row - INFLATION_CELLS)
                    r_max = min(height, row + INFLATION_CELLS + 1)
                    c_min = max(0,      col - INFLATION_CELLS)
                    c_max = min(width,  col + INFLATION_CELLS + 1)
                    for r in range(r_min, r_max):
                        for c in range(c_min, c_max):
                            costmap[r][c] = True

        self.costmap = costmap

    # ──────────────────────────────────────────────────────────────────────────
    # Coordinate helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _world_to_cell(self, wx: float, wy: float):
        '''Convert world coordinates (m) to grid (col, row). Returns None if out of bounds.'''
        info   = self.map_data.info
        ox     = info.origin.position.x
        oy     = info.origin.position.y
        res    = info.resolution

        col = int((wx - ox) / res)
        row = int((wy - oy) / res)

        if col < 0 or row < 0 or col >= info.width or row >= info.height:
            return None
        return col, row

    def _cell_to_world(self, col: int, row: int):
        '''Convert grid cell centre to world coordinates (m).'''
        info = self.map_data.info
        ox   = info.origin.position.x
        oy   = info.origin.position.y
        res  = info.resolution

        wx = ox + (col + 0.5) * res
        wy = oy + (row + 0.5) * res
        return wx, wy

    # ──────────────────────────────────────────────────────────────────────────
    # A* search
    # ──────────────────────────────────────────────────────────────────────────

    def _astar(self, start_cell, goal_cell):
        '''
        A* search on the inflated costmap.

        Parameters
        ----------
        start_cell : (col, row)
        goal_cell  : (col, row)

        Returns
        -------
        list of (col, row) from start to goal (inclusive), or None if no path.
        '''
        if self.costmap is None:
            return None

        info   = self.map_data.info
        width  = info.width
        height = info.height

        sc, sr = start_cell
        gc, gr = goal_cell

        # Clamp goal if it falls in an inflated cell (can happen for named poses
        # very close to rocks). Snap to nearest free cell within a small radius.
        if self.costmap[gr][gc]:
            self.get_logger().warning(
                f'Goal cell ({gc},{gr}) is inside inflated obstacle — snapping to nearest free cell.')
            goal_cell = self._snap_to_free(gc, gr, radius=INFLATION_CELLS + 2)
            if goal_cell is None:
                self.get_logger().error('Cannot snap goal cell — no free cell nearby.')
                return None
            gc, gr = goal_cell

        if self.costmap[sr][sc]:
            self.get_logger().warning(
                f'Start cell ({sc},{sr}) is inside inflated obstacle — snapping.')
            start_cell = self._snap_to_free(sc, sr, radius=INFLATION_CELLS + 2)
            if start_cell is None:
                return None
            sc, sr = start_cell

        def heuristic(col, row):
            return HEURISTIC_WEIGHT * math.hypot(col - gc, row - gr)

        # open heap: (f, g, col, row)
        open_heap = []
        heapq.heappush(open_heap, (heuristic(sc, sr), 0.0, sc, sr))

        came_from = {}          # (col,row) -> (col,row)
        g_score   = {(sc, sr): 0.0}

        # 8-connected neighbours
        neighbours = [
            (-1,  0, CARDINAL_COST),
            ( 1,  0, CARDINAL_COST),
            ( 0, -1, CARDINAL_COST),
            ( 0,  1, CARDINAL_COST),
            (-1, -1, DIAGONAL_COST),
            (-1,  1, DIAGONAL_COST),
            ( 1, -1, DIAGONAL_COST),
            ( 1,  1, DIAGONAL_COST),
        ]

        while open_heap:
            f, g, col, row = heapq.heappop(open_heap)

            if (col, row) == (gc, gr):
                # Reconstruct
                path = []
                node = (gc, gr)
                while node in came_from:
                    path.append(node)
                    node = came_from[node]
                path.append((sc, sr))
                path.reverse()
                return path

            # Skip stale entries
            if g > g_score.get((col, row), float('inf')) + 1e-9:
                continue

            for dc, dr, move_cost in neighbours:
                nc, nr = col + dc, row + dr

                if nc < 0 or nr < 0 or nc >= width or nr >= height:
                    continue
                if self.costmap[nr][nc]:
                    continue

                new_g = g + move_cost
                if new_g < g_score.get((nc, nr), float('inf')):
                    g_score[(nc, nr)] = new_g
                    came_from[(nc, nr)] = (col, row)
                    f_new = new_g + heuristic(nc, nr)
                    heapq.heappush(open_heap, (f_new, new_g, nc, nr))

        return None   # no path found

    def _snap_to_free(self, col, row, radius=6):
        '''Return the nearest free cell within `radius` cells, or None.'''
        info   = self.map_data.info
        width  = info.width
        height = info.height

        best      = None
        best_dist = float('inf')

        for dc in range(-radius, radius + 1):
            for dr in range(-radius, radius + 1):
                nc, nr = col + dc, row + dr
                if nc < 0 or nr < 0 or nc >= width or nr >= height:
                    continue
                if not self.costmap[nr][nc]:
                    d = math.hypot(dc, dr)
                    if d < best_dist:
                        best_dist = d
                        best = (nc, nr)
        return best

    # ──────────────────────────────────────────────────────────────────────────
    # Path building for a multi-goal mission step
    # ──────────────────────────────────────────────────────────────────────────

    def _plan_mission(self, start_world, goals_world):
        '''
        Chain A* segments from start through each goal in goals_world.

        Returns a list of (x, y) world-frame waypoints down-sampled to
        exactly WAYPOINTS_PER_PATH points, or None on failure.
        '''
        full_path_cells = []   # dense cell list
        current_world   = start_world

        for goal_w in goals_world:
            start_cell = self._world_to_cell(*current_world)
            goal_cell  = self._world_to_cell(*goal_w)

            if start_cell is None:
                self.get_logger().error(
                    f'Start world pos {current_world} is outside the map!')
                return None
            if goal_cell is None:
                self.get_logger().error(
                    f'Goal world pos {goal_w} is outside the map!')
                return None

            segment = self._astar(start_cell, goal_cell)
            if segment is None:
                self.get_logger().error(
                    f'A* found no path from {current_world} to {goal_w}')
                return None

            # Avoid duplicating the join point between segments
            if full_path_cells:
                segment = segment[1:]

            full_path_cells.extend(segment)
            current_world = goal_w

        if len(full_path_cells) < 2:
            self.get_logger().error('A* path is too short to down-sample.')
            return None

        # Convert dense cell path to world coordinates
        full_path_world = [self._cell_to_world(c, r) for c, r in full_path_cells]

        # Down-sample to exactly WAYPOINTS_PER_PATH evenly spaced waypoints
        waypoints = self._downsample(full_path_world, WAYPOINTS_PER_PATH)
        return waypoints

    def _downsample(self, path_world, n):
        '''
        Pick n evenly spaced points along the path by cumulative arc length.

        The first point is always path[0] and the last is always path[-1].
        '''
        if len(path_world) <= n:
            # Pad by repeating the last point if the raw path is shorter than n.
            padded = list(path_world)
            while len(padded) < n:
                padded.append(padded[-1])
            return padded

        # Compute cumulative arc length
        arc = [0.0]
        for i in range(1, len(path_world)):
            dx = path_world[i][0] - path_world[i - 1][0]
            dy = path_world[i][1] - path_world[i - 1][1]
            arc.append(arc[-1] + math.hypot(dx, dy))

        total_length = arc[-1]
        targets = [total_length * i / (n - 1) for i in range(n)]

        sampled = []
        j = 0
        for target_s in targets:
            while j < len(arc) - 1 and arc[j + 1] < target_s:
                j += 1
            sampled.append(path_world[j])

        sampled[-1] = path_world[-1]   # force exact last point
        return sampled

    # ──────────────────────────────────────────────────────────────────────────
    # Path publishing
    # ──────────────────────────────────────────────────────────────────────────

    def _publish_path(self, waypoints):
        '''
        Publish a nav_msgs/Path on /ebot_path.

        - frame_id = "map" in header and every pose
        - TRANSIENT_LOCAL publisher holds the message for late subscribers
        - Exactly WAYPOINTS_PER_PATH (10) poses
        '''
        msg = Path()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        for wx, wy in waypoints:
            ps = PoseStamped()
            ps.header.stamp    = msg.header.stamp
            ps.header.frame_id = 'map'
            ps.pose.position.x = wx
            ps.pose.position.y = wy
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)

        self.path_pub.publish(msg)

    # ──────────────────────────────────────────────────────────────────────────
    # Spawn ore service call
    # ──────────────────────────────────────────────────────────────────────────

    def _call_spawn_ore(self):
        '''
        Asynchronously call /spawn_ore_package once, then advance to PLAN_STEP2.
        '''
        if not self.spawn_client.service_is_ready():
            self.get_logger().info(
                '/spawn_ore_package service not ready yet — retrying ...',
                throttle_duration_sec=2.0)
            return

        self.spawn_sent = True
        req = Trigger.Request()
        future = self.spawn_client.call_async(req)
        future.add_done_callback(self._spawn_cb)
        self.get_logger().info('Called /spawn_ore_package.')

    def _spawn_cb(self, future):
        try:
            result = future.result()
            if result.success:
                self.get_logger().info(
                    f'/spawn_ore_package succeeded: {result.message}')
            else:
                self.get_logger().warning(
                    f'/spawn_ore_package returned failure: {result.message}')
        except Exception as e:
            self.get_logger().error(f'/spawn_ore_package call failed: {e}')

        # Advance regardless — the task must continue even if the service reports failure.
        self.state = 'PLAN_STEP2'


################### MAIN #######################

def main():
    rclpy.init(args=sys.argv)
    node = Task2BPlanner()
    node.get_logger().info('Task 2B Planner node running.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
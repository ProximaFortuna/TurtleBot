#!/usr/bin/env python3
"""TurtleBot maze navigation using LiDAR, relative odometry and remote inference.

Logan Purkiss and Mopel Kitele

Run only with a clear test area and an operator ready to stop the robot.
The external arrow detector implements interfaces/srv/ClassifyArrow.
"""
import math
import time
from enum import Enum
from statistics import median

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Point, Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32, String
from interfaces.srv import ClassifyArrow


class State(Enum):
    WAIT = 'WAIT_FOR_SENSORS'
    DRIVE = 'DRIVE_FORWARD'
    ALIGN = 'ALIGN_WITH_WALL'
    SETTLE = 'SETTLE'
    CLASSIFY = 'CLASSIFY_SIGN'
    TURN = 'TURN'
    SEARCH = 'SEARCH'
    GOAL = 'GOAL'
    FAULT = 'FAULT'


def wrap(angle):
    # Normalize angular error to the shortest signed rotation.
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    # Limit a controller output to the specified interval.
    return max(low, min(high, value))


class FinalNav(Node):
    def __init__(self):
        # Initialize the navigation node and configurable tuning parameters.
        super().__init__('final_nav')
        defaults = {
            'control_hz': 20.0, 'max_linear': 0.15, 'max_angular': 0.5,
            'wall_distance': 0.40, 'stop_distance': 0.20,
            'turn_clearance': 0.20, 'heading_kp': 1.5, 'turn_kp': 1.2,
            'approach_kp': 0.7, 'align_kp': 1.0, 'yaw_tolerance_deg': 2.0,
            'settle_seconds': 0.7, 'sensor_timeout': 0.5,
            'service_timeout': 3.0, 'classification_interval': 0.6,
            'classification_votes': 3, 'max_attempts': 9,
            'alignment_timeout': 8.0, 'turn_timeout': 20.0,
            'search_wall_distance': 0.85, 'lidar_yaw_offset_deg': 0.0,
            'corridor_half_width': 0.16,
        }
        # Declare each parameter so the operator can tune it without editing code.
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        # Cache the startup parameter values.
        self.p = {name: self.get_parameter(name).value for name in defaults}
        # Reject invalid parameters before enabling motion.
        if any(not math.isfinite(float(v)) for v in self.p.values()):
            raise ValueError('All parameters must be finite')
        if not (0 < self.p['stop_distance'] < self.p['wall_distance'] <= self.p['search_wall_distance']
                and 0 < self.p['max_linear'] <= 0.22 and 0 < self.p['max_angular'] <= 1.0
                and self.p['turn_clearance'] > 0 and self.p['corridor_half_width'] > 0
                and self.p['classification_votes'] >= 1
                and self.p['max_attempts'] >= self.p['classification_votes']
                and all(self.p[k] > 0 for k in ('control_hz', 'heading_kp', 'turn_kp',
                    'approach_kp', 'align_kp', 'yaw_tolerance_deg', 'settle_seconds',
                    'sensor_timeout', 'service_timeout', 'classification_interval',
                    'alignment_timeout', 'turn_timeout'))):
            raise ValueError('Invalid navigation parameters')
        # Store the latest sensor observations and monotonic reception times.
        self.scan = None
        self.pose = None
        self.scan_time = None
        self.pose_time = None
        # Initialize state, timing and heading references.
        self.state = State.WAIT
        self.state_since = time.monotonic()
        self.heading = None
        self.turn_target = None
        self.turn_is_search = False
        self.search_count = 0
        self.stable_count = 0
        self.align_scan_time = None
        self.turn_pose_time = None
        # Initialize asynchronous service bookkeeping.
        self.future = None
        self.request_time = None
        self.next_request = 0.0
        self.attempts = 0
        self.vote_class = None
        self.votes = 0
        # Subscribe to LiDAR and corrected relative pose.
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.pose_sub = self.create_subscription(Point, '/location', self.pose_cb, qos_profile_sensor_data)
        # Publish velocity commands and portfolio telemetry events.
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/navigation_state', 10)
        self.sign_pub = self.create_publisher(Int32, '/detected_sign', 10)
        # Create the remote ResNet18 service client without blocking startup.
        self.client = self.create_client(ClassifyArrow, '/classify_arrow')
        # Schedule the nonblocking navigation control loop.
        self.timer = self.create_timer(1.0 / self.p['control_hz'], self.tick)
        self.get_logger().info('Waiting for LiDAR, odometry and /classify_arrow')

    def scan_cb(self, msg):
        # Store the latest scan; geometry is processed in the timer callback.
        self.scan = msg
        self.scan_time = time.monotonic()

    def pose_cb(self, msg):
        # Accept only finite relative positions and yaw values.
        if all(math.isfinite(v) for v in (msg.x, msg.y, msg.z)):
            self.pose = (msg.x, msg.y, wrap(msg.z))
            self.pose_time = time.monotonic()
        else:
            # Invalidate malformed odometry rather than reusing an old pose.
            self.pose_time = None

    def command(self, linear=0.0, angular=0.0):
        # Construct a bounded differential-drive velocity command.
        msg = Twist()
        msg.linear.x = float(clamp(linear, 0.0, self.p['max_linear']))
        msg.angular.z = float(clamp(angular, -self.p['max_angular'], self.p['max_angular']))
        self.vel_pub.publish(msg)

    def transition(self, state):
        # Record the new state and reset convergence tracking.
        self.state = state
        self.state_since = time.monotonic()
        self.stable_count = 0
        self.align_scan_time = None
        self.turn_pose_time = None
        # Publish a zero command at every state boundary.
        self.command()
        self.get_logger().info(state.value)
        # Reset inference bookkeeping only when entering classification.
        if state == State.CLASSIFY:
            self.attempts = 0
            self.vote_class = None
            self.votes = 0
            self.next_request = self.state_since

    def abandon_request(self):
        # Detach timed-out requests so late replies cannot drive navigation.
        if self.future is not None:
            future = self.future
            self.future = None
            try:
                self.client.remove_pending_request(future)
            except (KeyError, ValueError):
                pass
            future.cancel()

    def fault(self, reason):
        # Latch faults; never automatically resume after unsafe conditions.
        self.command()
        self.abandon_request()
        self.get_logger().error(reason)
        self.transition(State.FAULT)

    def sensor_fresh(self, now):
        # Require both sensor streams to be recently received.
        return (self.scan_time is not None and self.pose_time is not None
                and now - self.scan_time <= self.p['sensor_timeout']
                and now - self.pose_time <= self.p['sensor_timeout'])

    def scan_points(self):
        # Convert valid LiDAR returns into robot-frame Cartesian points.
        scan = self.scan
        if (not math.isfinite(scan.angle_min) or not math.isfinite(scan.angle_increment)
                or scan.angle_increment == 0 or not math.isfinite(scan.range_max)
                or not math.isfinite(scan.range_min) or scan.range_max <= scan.range_min):
            return []
        # Apply an optional mounting yaw correction; translation is assumed negligible.
        offset = math.radians(self.p['lidar_yaw_offset_deg'])
        points = []
        for i, distance in enumerate(scan.ranges):
            # Ignore NaNs, infinities and out-of-range values.
            if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max and distance > 0:
                angle = wrap(scan.angle_min + i * scan.angle_increment + offset)
                points.append((angle, distance, distance * math.cos(angle), distance * math.sin(angle)))
        return points

    def geometry(self, points):
        # Inspect the forward sector and the robot's swept straight-line corridor.
        front = [p[1] for p in points if abs(p[0]) <= math.radians(12)]
        corridor = [p[2] for p in points if p[2] > 0 and abs(p[3]) <= self.p['corridor_half_width']]
        # Use robust frontal range for wall detection and nearest return for safety.
        distance = median(front) if len(front) >= 3 else None
        clearance = min(corridor, default=math.inf)
        nearest = min((p[1] for p in points), default=math.inf)
        return distance, clearance, nearest

    def wall_error(self, points):
        # Estimate the wall normal using a total least squares fit in the frontal sector.
        front = [(x, y) for a, r, x, y in points
                 if abs(a) <= math.radians(32) and r <= self.p['search_wall_distance'] * 1.4]
        if len(front) < 8:
            return None
        # Center the points and compute the planar covariance matrix.
        mx = sum(x for x, y in front) / len(front)
        my = sum(y for x, y in front) / len(front)
        xx = sum((x - mx) ** 2 for x, y in front) / len(front)
        yy = sum((y - my) ** 2 for x, y in front) / len(front)
        xy = sum((x - mx) * (y - my) for x, y in front) / len(front)
        # Reject point clusters and poorly defined lines, including many corners.
        spread = math.hypot(xx - yy, 2.0 * xy)
        major = (xx + yy + spread) / 2.0
        minor = max(0.0, (xx + yy - spread) / 2.0)
        if major < 0.003 or minor / major > 0.12:
            return None
        # The principal covariance axis is tangent to the wall.
        tangent = 0.5 * math.atan2(2.0 * xy, xx - yy)
        # Select the wall normal that points in the forward direction.
        normal = wrap(tangent - math.pi / 2.0)
        if math.cos(normal) < 0:
            normal = wrap(normal + math.pi)
        # Reject extreme alignments instead of turning toward unrelated geometry.
        return normal if abs(normal) <= math.radians(40) else None

    def begin_turn(self, delta, search=False):
        # Set the desired yaw relative to the current aligned orientation.
        self.turn_target = wrap(self.pose[2] + delta)
        self.turn_is_search = search
        self.transition(State.TURN)

    def classify(self, now):
        # Hold the robot stationary for the entire remote inference transaction.
        self.command()
        if self.future is not None:
            # Poll the future rather than blocking the ROS executor.
            if self.future.done():
                future = self.future
                self.future = None
                self.next_request = now + self.p['classification_interval']
                try:
                    response = future.result()
                    valid = response is not None and response.success and 0 <= response.class_id <= 5
                except Exception as error:
                    self.get_logger().warning(f'Classification failed: {error}')
                    valid = False
                # Require consecutive successful, agreeing classifications.
                if valid:
                    label = int(response.class_id)
                    self.votes = self.votes + 1 if label == self.vote_class else 1
                    self.vote_class = label
                    self.get_logger().info(f'Class {label}: {self.votes}/{self.p["classification_votes"]} votes')
                    if self.votes >= self.p['classification_votes']:
                        self.apply_sign(label)
                        return
                else:
                    self.votes = 0
                    self.vote_class = None
            elif now - self.request_time >= self.p['service_timeout']:
                # Invalidate the request and permit a bounded retry.
                self.abandon_request()
                self.votes = 0
                self.vote_class = None
                self.next_request = now + self.p['classification_interval']
                self.get_logger().warning('Inference request timed out')
            return
        # Bound the total number of attempts, including unavailable service checks.
        if self.attempts >= self.p['max_attempts']:
            self.fault('Unable to obtain classification consensus')
            return
        if now < self.next_request:
            return
        self.attempts += 1
        self.next_request = now + self.p['classification_interval']
        if not self.client.service_is_ready():
            return
        try:
            # Send the empty request to the external PC.
            self.future = self.client.call_async(ClassifyArrow.Request())
            self.request_time = now
        except Exception as error:
            self.get_logger().warning(f'Unable to dispatch inference: {error}')

    def apply_sign(self, label):
        # Publish accepted decisions for telemetry recording.
        msg = Int32()
        msg.data = label
        self.sign_pub.publish(msg)
        # A goal permanently latches the stopped state.
        if label == 5:
            self.transition(State.GOAL)
            self.get_logger().info('GOAL REACHED: maze navigation complete')
        elif label == 0:
            # Inspect up to three other cardinal orientations at this location.
            self.search_next()
        else:
            # Both wrong-way signs require a 180-degree turn.
            self.search_count = 0
            delta = {1: math.pi / 2, 2: -math.pi / 2, 3: math.pi, 4: math.pi}[label]
            self.begin_turn(delta)

    def search_next(self):
        # Bound stationary exploration to avoid endless spinning.
        if self.search_count >= 3:
            self.fault('No valid sign found in four orientations')
            return
        self.search_count += 1
        self.begin_turn(math.pi / 2, search=True)

    def tick(self):
        # Publish the current state at control frequency for offline replay.
        msg = String()
        msg.data = self.state.value
        self.state_pub.publish(msg)
        # Keep publishing zero velocity in terminal states.
        if self.state in (State.GOAL, State.FAULT):
            self.command()
            return
        now = time.monotonic()
        # Do not move until valid sensors and remote perception are available.
        if self.state == State.WAIT:
            self.command()
            if not self.sensor_fresh(now) or not self.client.service_is_ready():
                return
            self.heading = self.pose[2]
            self.transition(State.DRIVE)
            return
        # Stop and latch a fault if either sensor stream becomes stale.
        if not self.sensor_fresh(now):
            self.fault('LiDAR or odometry timeout')
            return
        points = self.scan_points()
        if len(points) < 8:
            self.fault('Insufficient valid LiDAR returns')
            return
        front, clearance, nearest = self.geometry(points)
        # Global proximity guard, including rotational clearance.
        if nearest <= self.p['stop_distance']:
            self.fault('Obstacle inside emergency stopping distance')
            return
        if self.state == State.DRIVE:
            # Require observed frontal geometry before commanding translation.
            if front is None:
                self.fault('No valid frontal LiDAR coverage')
                return
            # Stop at the wall or any obstacle in the swept corridor.
            distance = min(front, clearance)
            if distance <= self.p['wall_distance']:
                self.search_count = 0
                self.transition(State.ALIGN)
                return
            # Reduce velocity proportionally near the desired stopping distance.
            speed = clamp(self.p['approach_kp'] * (distance - self.p['wall_distance']), 0.0, self.p['max_linear'])
            # Avoid asymptotically approaching the threshold at unusably low speeds.
            if distance <= self.p['wall_distance'] + 0.025:
                self.transition(State.ALIGN)
                return
            # Maintain the heading captured at the start of the straight segment.
            error = wrap(self.heading - self.pose[2])
            self.command(speed * max(0.0, math.cos(error)), self.p['heading_kp'] * error)
        elif self.state == State.ALIGN:
            # Fit the wall and correct the yaw without translating.
            if now - self.state_since > self.p['alignment_timeout']:
                self.fault('Wall alignment timed out')
                return
            if nearest <= self.p['turn_clearance']:
                self.fault('Insufficient clearance for wall alignment')
                return
            error = self.wall_error(points)
            if error is None:
                self.command()
                self.stable_count = 0
                return
            if abs(error) <= math.radians(self.p['yaw_tolerance_deg']):
                self.command()
                # Count only newly received scans for convergence.
                if self.align_scan_time != self.scan_time:
                    self.align_scan_time = self.scan_time
                    self.stable_count += 1
                if self.stable_count >= 3:
                    self.transition(State.SETTLE)
            else:
                self.stable_count = 0
                self.command(angular=self.p['align_kp'] * error)
        elif self.state == State.SETTLE:
            # Allow physical motion and camera images to settle before inference.
            self.command()
            if now - self.state_since >= self.p['settle_seconds']:
                self.transition(State.CLASSIFY)
        elif self.state == State.CLASSIFY:
            self.classify(now)
        elif self.state == State.TURN:
            # Execute a bounded, odometry-feedback turn.
            if now - self.state_since > self.p['turn_timeout']:
                self.fault('Rotation timed out')
                return
            if nearest <= self.p['turn_clearance']:
                self.fault('Insufficient rotational clearance')
                return
            error = wrap(self.turn_target - self.pose[2])
            if abs(error) <= math.radians(self.p['yaw_tolerance_deg']):
                self.command()
                # Require three distinct odometry samples inside tolerance.
                if self.turn_pose_time != self.pose_time:
                    self.turn_pose_time = self.pose_time
                    self.stable_count += 1
                if self.stable_count >= 3:
                    self.heading = self.turn_target
                    self.transition(State.SEARCH if self.turn_is_search else State.DRIVE)
            else:
                self.stable_count = 0
                self.command(angular=self.p['turn_kp'] * error)
        elif self.state == State.SEARCH:
            # Inspect nearby walls only; do not classify distant corridor imagery.
            self.command()
            if now - self.state_since < self.p['settle_seconds']:
                return
            if front is not None and front <= self.p['search_wall_distance']:
                self.transition(State.ALIGN)
            else:
                self.search_next()


def main(args=None):
    # Initialize ROS and run the controller using a single-threaded executor.
    rclpy.init(args=args)
    node = None
    try:
        node = FinalNav()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Attempt a final stop before releasing ROS resources.
        if node is not None:
            if rclpy.ok():
                node.command()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Record TurtleBot ROS 2 telemetry on an external PC for offline replay.

Normal run: python3 final/telemetry_logger.py
Demo run (includes camera): python3 final/telemetry_logger.py --final
ROS parameters may follow --ros-args, e.g. -p output_dir:=recordings
Press Enter in the terminal while filming a visible sync cue; Ctrl+C to finish.
No motion commands are published. JSONL is the canonical replay dataset.
"""
import base64
import csv
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from datetime import datetime, timezone

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, JointState, CompressedImage
from std_msgs.msg import Int32, String
from tf2_msgs.msg import TFMessage
from rosidl_runtime_py.convert import message_to_ordereddict


def clean(value):
    """Convert ROS arrays and nonfinite measurements into strict JSON values."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, '__iter__'):
        return [clean(v) for v in value]
    return value


class TelemetryLogger(Node):
    def __init__(self, final_mode=False):
        super().__init__('telemetry_logger')
        # Camera recording is enabled exclusively by the --final launch flag.
        self.declare_parameter('output_dir', 'recordings')
        self.declare_parameter('queue_capacity', 2048)
        self.declare_parameter('record_tf', True)
        self.start_ns = time.monotonic_ns()
        self.start_wall_ns = time.time_ns()
        # Create a unique session directory without overwriting earlier runs.
        root = Path(self.get_parameter('output_dir').value).expanduser()
        session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.directory = root / session
        self.directory.mkdir(parents=True, exist_ok=False)
        self.records = queue.Queue(maxsize=max(1, int(self.get_parameter('queue_capacity').value)))
        self.stop_writer = threading.Event()
        self.writer_error = None
        self.received = {}
        self.dropped = {}
        self.written = {}
        self.count_lock = threading.Lock()
        self.camera = bool(final_mode)
        self.specs = [('/odom', Odometry), ('/location', Point),
                      ('/scan', LaserScan), ('/joint_states', JointState),
                      ('/cmd_vel', Twist), ('/navigation_state', String),
                      ('/detected_sign', Int32)]
        if self.get_parameter('record_tf').value:
            self.specs.extend([('/tf', TFMessage), ('/tf_static', TFMessage)])
        if self.camera:
            self.specs.append(('/image_raw/compressed', CompressedImage))
        # Best-effort subscriptions accept both reliable and best-effort publishers.
        self.subscriptions_ = []
        for topic, msg_type in self.specs:
            qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
            # Static transforms are normally latched using transient-local durability.
            if topic == '/tf_static':
                qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            # State and sign messages are sparse and our navigation node offers reliable QoS.
            elif topic in ('/navigation_state', '/detected_sign'):
                qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
            self.subscriptions_.append(self.create_subscription(
                msg_type, topic, lambda msg, t=topic: self.capture(t, msg), qos))
        self.metadata = {
            'schema_version': 1, 'session': session,
            'start_unix_ns': self.start_wall_ns,
            'start_ros_ns': self.get_clock().now().nanoseconds,
            'time_basis': 'elapsed_s is local monotonic reception time; source stamps retained separately',
            'ros_domain_id': os.getenv('ROS_DOMAIN_ID', '0'),
            'topics': {t: f'{m.__module__}.{m.__name__}' for t, m in self.specs},
            'units': {'position': 'm', 'angles': 'rad', 'time': 's'},
            'quaternion_order': 'xyzw', 'camera_enabled': self.camera,
            'final_mode': self.camera,
            'complete': False,
        }
        self.save_metadata()
        # Disk writes run on a separate thread; callbacks never wait for queue space.
        self.writer = threading.Thread(target=self.write_loop, name='telemetry-writer')
        self.writer.start()
        self.timer = self.create_timer(5.0, self.report)
        self.get_logger().info(f'Recording to {self.directory.resolve()}')
        # Announce the recording mode so the operator can verify camera capture.
        self.get_logger().info(f'Camera recording: {"ENABLED (--final)" if self.camera else "DISABLED (normal run)"}')
        self.get_logger().info('Press Enter while filming a visible sync cue; Ctrl+C to finish.')
        if sys.stdin.isatty():
            threading.Thread(target=self.marker_loop, daemon=True).start()

    def save_metadata(self):
        path = self.directory / 'metadata.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.metadata, indent=2), encoding='utf-8')
        temporary.replace(path)

    def enqueue(self, topic, message):
        # Preserve reception timestamps even when the writer falls behind.
        mono = time.monotonic_ns()
        item = (topic, (mono - self.start_ns) / 1e9, time.time_ns(),
                self.get_clock().now().nanoseconds, message)
        with self.count_lock:
            self.received[topic] = self.received.get(topic, 0) + 1
            try:
                self.records.put_nowait(item)
            except queue.Full:
                self.dropped[topic] = self.dropped.get(topic, 0) + 1

    def capture(self, topic, msg):
        self.enqueue(topic, msg)

    def marker_loop(self):
        index = 0
        while not self.stop_writer.is_set():
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                return
            if self.stop_writer.is_set():
                return
            index += 1
            self.enqueue('/sync_marker', {'label': f'marker_{index}'})
            print(f'SYNC MARKER {index}', flush=True)

    def write_loop(self):
        try:
            with (self.directory / 'telemetry.jsonl').open('w', encoding='utf-8') as stream, \
                 (self.directory / 'trajectory.csv').open('w', newline='', encoding='utf-8') as traj, \
                 (self.directory / 'joints.csv').open('w', newline='', encoding='utf-8') as joints:
                pose_writer = csv.writer(traj)
                joint_writer = csv.writer(joints)
                pose_writer.writerow(['elapsed_s', 'source_stamp_ns', 'frame_id', 'child_frame_id',
                                      'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'])
                joint_writer.writerow(['elapsed_s', 'source_stamp_ns', 'joint_name', 'position', 'velocity', 'effort'])
                last_flush = time.monotonic()
                while not self.stop_writer.is_set() or not self.records.empty():
                    try:
                        topic, elapsed, wall, ros, msg = self.records.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    header = getattr(msg, 'header', None)
                    stamp = None if header is None else header.stamp.sec * 10**9 + header.stamp.nanosec
                    if topic == '/image_raw/compressed':
                        # Store compressed bytes intact instead of decoding/re-encoding them.
                        payload = {'header': clean(message_to_ordereddict(msg.header)),
                                   'format': msg.format, 'data_base64': base64.b64encode(bytes(msg.data)).decode('ascii')}
                    else:
                        payload = clean(msg if isinstance(msg, dict) else message_to_ordereddict(msg))
                    stream.write(json.dumps({'topic': topic, 'elapsed_s': elapsed, 'receive_unix_ns': wall,
                                             'receive_ros_ns': ros, 'source_stamp_ns': stamp,
                                             'data': payload}, allow_nan=False, separators=(',', ':')) + '\n')
                    if topic == '/odom':
                        p, q = msg.pose.pose.position, msg.pose.pose.orientation
                        v, w = msg.twist.twist.linear, msg.twist.twist.angular
                        pose_writer.writerow(clean([elapsed, stamp, msg.header.frame_id, msg.child_frame_id,
                                                    p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                                                    v.x, v.y, v.z, w.x, w.y, w.z]))
                    elif topic == '/joint_states':
                        for i, name in enumerate(msg.name):
                            joint_writer.writerow(clean([elapsed, stamp, name,
                                msg.position[i] if i < len(msg.position) else None,
                                msg.velocity[i] if i < len(msg.velocity) else None,
                                msg.effort[i] if i < len(msg.effort) else None]))
                    with self.count_lock:
                        self.written[topic] = self.written.get(topic, 0) + 1
                    if time.monotonic() - last_flush >= 1.0:
                        stream.flush(); traj.flush(); joints.flush()
                        last_flush = time.monotonic()
        except Exception as exc:
            self.writer_error = repr(exc)

    def report(self):
        with self.count_lock:
            counts = dict(self.received)
            dropped = sum(self.dropped.values())
        missing = [t for t, _ in self.specs if not counts.get(t)]
        self.get_logger().info(f'Received {sum(counts.values())} | queue {self.records.qsize()} | dropped {dropped}')
        if missing:
            self.get_logger().warn('No messages yet: ' + ', '.join(missing))
        if self.writer_error:
            self.get_logger().error('Recording failed: ' + self.writer_error)
            raise RuntimeError(self.writer_error)

    def finish(self):
        # Called after the executor stops, so sensor callbacks cannot enqueue more work.
        self.stop_writer.set()
        self.writer.join()
        with self.count_lock:
            self.metadata.update(received=self.received, written=self.written,
                                 dropped=self.dropped, writer_error=self.writer_error,
                                 complete=self.writer_error is None and not self.dropped,
                                 duration_s=(time.monotonic_ns()-self.start_ns)/1e9)
        self.save_metadata()
        print(f'Recording saved: {self.directory.resolve()}', flush=True)


def main(args=None):
    # Extract the application-specific flag before passing arguments to ROS2.
    ros_args = list(sys.argv if args is None else args)
    final_mode = '--final' in ros_args
    ros_args = [arg for arg in ros_args if arg != '--final']
    # Preserve all remaining ROS2 arguments, including parameter overrides.
    rclpy.init(args=ros_args)
    node = None
    try:
        # Subscribe to the camera only when the demo flag is present.
        node = TelemetryLogger(final_mode=final_mode)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except rclpy.executors.ExternalShutdownException:
        pass
    finally:
        if node is not None:
            try:
                node.finish()
            finally:
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

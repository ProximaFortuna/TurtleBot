#!/usr/bin/env python3

# Logan Purkiss and Mopel Kitele

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    robot_package_directory = get_package_share_directory('turtlebot3_bringup')

    include_launch = IncludeLaunchDescription(
        os.path.join(robot_package_directory, 'launch', 'camera_robot.launch.py')
    )

    return LaunchDescription([
        Node(
            package='final_computer',
            executable='arrow_detector',
            name='arrow_detector',
        ),
        Node(
            package='final_computer',
            executable='telemetry_logger',
            name='telemetry_logger',
        ),
        include_launch
    ])

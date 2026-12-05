
#!/usr/bin/env python3

# Logan Purkiss and Mopel Kitele

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution
)

def generate_launch_description():

    # Declare the location of the TurtleBot repository.
    repository_argument = DeclareLaunchArgument(
        'repository_root',
        default_value=os.getcwd(),
        description='Absolute path to the TurtleBot repository'
    )

    # Declare whether demo-only camera recording is enabled.
    final_argument = DeclareLaunchArgument(
        'final',
        default_value='false',
        description='Enable camera recording for the final demo'
    )

    # Retrieve the repository location.
    repository_root = LaunchConfiguration('repository_root')

    # Retrieve the final demonstration recording configuration.
    final_mode = LaunchConfiguration('final')

    # Resolve the external ResNet18 inference script.
    arrow_detector_path = PathJoinSubstitution([
        repository_root,
        'final',
        'arrow_detector.py'
    ])

    # Resolve the telemetry recording script.
    telemetry_logger_path = PathJoinSubstitution([
        repository_root,
        'final',
        'telemetry_logger.py'
    ])

    # Launch the external ResNet18 inference server.
    arrow_detector = ExecuteProcess(
        cmd=[
            'python3',
            '-u',
            arrow_detector_path
        ],
        cwd=repository_root,
        output='screen'
    )

    # Launch telemetry recording without camera capture.
    telemetry_normal = ExecuteProcess(
        cmd=[
            'python3',
            '-u',
            telemetry_logger_path
        ],
        cwd=repository_root,
        output='screen',
        condition=UnlessCondition(final_mode)
    )

    # Launch telemetry recording with camera capture.
    telemetry_final = ExecuteProcess(
        cmd=[
            'python3',
            '-u',
            telemetry_logger_path,
            '--final'
        ],
        cwd=repository_root,
        output='screen',
        condition=IfCondition(final_mode)
    )

    # Return the complete external computing configuration.
    return LaunchDescription([
        repository_argument,
        final_argument,
        arrow_detector,
        telemetry_normal,
        telemetry_final
    ])

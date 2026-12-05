
cmake_minimum_required(VERSION 3.8)
project(final)

# Configure compiler warnings.
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Locate the ROS2 build system.
find_package(ament_cmake REQUIRED)

# Install the corrected odometry node.
install(PROGRAMS
  src/find_robot_pos.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME find_robot_pos
)

# Install the autonomous navigation controller.
install(PROGRAMS
  src/final_nav.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME final_nav
)

# Install the ROS2 launch configurations.
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}/
)

# Configure package testing and linting.
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

# Register the ROS2 package.
ament_package()
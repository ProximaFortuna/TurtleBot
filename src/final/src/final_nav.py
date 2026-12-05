# Script that takes in Lidar data and fixed odometry data.
# If there is no wall within [SOME DISTANCE] in front of robot and not turning, then go forward until wall within distance.
# If wall within distance. Stop and publish request for image processing of the arrow.
# Then recieve a number 0-5 corresponding to which thing you saw and execute the corresponding action. i.e. if left arrow turn left 90. If goal stop.
# Once action is completed, go back to the first step and repeat.

# 1 = left arrow
# 2 = right arrow
# 3 = u turn arrow
# 4 = stop sign
# 5 = goal sign
# 0 = nothing detected

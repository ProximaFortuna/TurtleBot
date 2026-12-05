# Script that takes in Lidar data and fixed odometry data.
# If there is no wall within [SOME DISTANCE] in front of robot and not turning, then go forward until wall within distance.
# If wall within distance. Stop and publish request for image processing of the arrow.
# Then recieve a number 0-5 corresponding to which thing you saw and execute the corresponding action. i.e. if left arrow turn left 90. If goal stop.
# Once action is completed, go back to the first step and repeat.

# If the service is called, process the current frame and return a number corresponding to the detected object
# 1 = left arrow (Turn left 90)
# 2 = right arrow (Turn right 90)
# 3 = u turn arrow (Turn left 180)
# 4 = stop sign (Stop)
# 5 = goal sign (End)
# 0 = nothing detected (Rerun? or do something idk)

# nav_node.py
# Drives to a GNSS point. It only SUGGESTS a speed: mission.py decides whether to use it.
# Topics in:  /fix (NavSatFix)      where the rover is
#             /zed/zed_node/imu/data (Imu)       which way the rover faces
#             /nav/goal (NavSatFix) where to go
# Topics out: /nav/cmd_vel (Twist)  suggested speed
#             /nav/event (String)   "ARRIVED"
# Send a goal:
#   ros2 topic pub --once /nav/goal sensor_msgs/msg/NavSatFix "{latitude: 38.4, longitude: -110.8}"

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import String

ARRIVE_DISTANCE = 2.0  # m; rule is within 3 m, the rest is margin for GPS error (astronaut stands there)
NAV_SPEED = 0.3        # m/s, CALIBRATE
MAX_TURN = 0.5         # rad/s, CALIBRATE
K_TURN = 0.02          # rad/s of turning per degree of error, CALIBRATE
TURN_FIRST = 20        # degrees; a bigger error than this: turn on the spot first
STALE_AFTER = 2.0      # seconds; older data is not trusted (many GPS send only once per second)


def haversine(lat1, lon1, lat2, lon2):
    # distance in metres between two points on the Earth
    radius = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    # compass direction from point 1 to point 2: 0 = north, 90 = east
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x = math.sin(dlam) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return math.degrees(math.atan2(x, y)) % 360


def angle_error(target, heading):
    # -180..180, positive means the target is to the RIGHT
    return (target - heading + 180) % 360 - 180


def heading_from_quaternion(q):
    # ROS yaw: 0 = east, counter-clockwise is positive. Compass: 0 = north, clockwise.
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return (90 - math.degrees(yaw)) % 360


class NavNode(Node):
    def __init__(self):
        super().__init__("nav_node")
        self.goal = None      # (latitude, longitude)
        self.position = None  # (latitude, longitude)
        self.heading = None   # compass degrees
        self.position_time = 0.0
        self.heading_time = 0.0

        # sensor QoS: many drivers send "best effort", a normal subscriber hears nothing
        self.create_subscription(NavSatFix, "/fix", self.on_fix, qos_profile_sensor_data)
        self.create_subscription(Imu, "/zed/zed_node/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(NavSatFix, "/nav/goal", self.on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, "/nav/cmd_vel", 10)
        self.event_pub = self.create_publisher(String, "/nav/event", 10)
        self.create_timer(0.1, self.tick)  # 10 Hz

    def on_fix(self, msg):
        if msg.status.status < 0:  # the GPS has no fix
            return
        self.position = (msg.latitude, msg.longitude)
        self.position_time = time.monotonic()

    def on_imu(self, msg):
        self.heading = heading_from_quaternion(msg.orientation)
        self.heading_time = time.monotonic()

    def on_goal(self, msg):
        self.goal = (msg.latitude, msg.longitude)
        self.get_logger().info(f"new goal {self.goal}")

    def tick(self):
        cmd = Twist()  # all zeros = stand still
        now = time.monotonic()

        # don't move without a goal or with old sensor data
        if (self.goal is None or self.position is None or self.heading is None
                or now - self.position_time > STALE_AFTER
                or now - self.heading_time > STALE_AFTER):
            self.cmd_pub.publish(cmd)
            return

        lat, lon = self.position
        goal_lat, goal_lon = self.goal

        if haversine(lat, lon, goal_lat, goal_lon) <= ARRIVE_DISTANCE:
            self.cmd_pub.publish(cmd)
            # Sent every tick on purpose: state_machine ignores it outside GO_TO_GNSS,
            # so one lost message does not matter.
            event = String()
            event.data = "ARRIVED"
            self.event_pub.publish(event)
            return

        error = angle_error(bearing(lat, lon, goal_lat, goal_lon), self.heading)
        # minus sign: in ROS a positive angular.z turns LEFT
        cmd.angular.z = max(-MAX_TURN, min(-K_TURN * error, MAX_TURN))
        if abs(error) <= TURN_FIRST:
            cmd.linear.x = NAV_SPEED
        self.cmd_pub.publish(cmd)


def main():
    # keep Ctrl+C for our own code, so the stop command still goes out
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = NavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())  # stop
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

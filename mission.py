# mission.py
# Mission control: the ONLY node that drives the rover (publishes /cmd_vel).
# All the rules are in state_machine.py. This file only connects them to ROS.
# Topics in:  /astronaut/cmd, /nav/event, /c2/cmd (String)  events
#             /nav/cmd_vel, /follow/cmd_vel, /teleop/cmd_vel (Twist)  suggested speeds
# Topics out: /cmd_vel (Twist), /mission/state (String), /led (String)

import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from state_machine import next_state

STALE_AFTER = 0.5  # seconds; an older suggested speed is not used
MAX_SPEED = 0.5    # m/s, forward or backward, CALIBRATE
MAX_TURN = 0.5     # rad/s, left or right, CALIBRATE

# whose speed to use in each state; a state not listed here means stand still
SPEED_SOURCE = {"GO_TO_GNSS": "nav", "FOLLOW": "follow", "COME": "follow", "TELEOP": "teleop"}

# Arm code comes later: FETCH/GIVE stand still for now, and the arm node will
# listen to /mission/state and answer ARM_DONE.


class Mission(Node):
    def __init__(self):
        super().__init__("mission")
        self.state = "GO_TO_GNSS"
        self.led = "RED"
        self.speeds = {}  # source name -> (Twist, time it arrived)

        for topic in ["/astronaut/cmd", "/nav/event", "/c2/cmd"]:
            self.create_subscription(String, topic, self.on_event, 10)
        self.create_subscription(Twist, "/nav/cmd_vel", self.on_nav_speed, 10)
        self.create_subscription(Twist, "/follow/cmd_vel", self.on_follow_speed, 10)
        self.create_subscription(Twist, "/teleop/cmd_vel", self.on_teleop_speed, 10)

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/mission/state", 10)
        self.led_pub = self.create_publisher(String, "/led", 10)
        self.create_timer(0.1, self.tick)  # 10 Hz

    def on_event(self, msg):
        new = next_state(self.state, msg.data)
        if new == self.state:
            return
        self.get_logger().info(f"{self.state} -> {new} ({msg.data})")
        if new == "TELEOP":
            self.led = "BLUE"
        elif self.state == "GO_TO_GNSS" and new == "STAY":
            self.led = "GREEN_FLASH"  # we arrived
        else:
            self.led = "RED"
        self.state = new

    def on_nav_speed(self, msg):
        self.speeds["nav"] = (msg, time.monotonic())

    def on_follow_speed(self, msg):
        self.speeds["follow"] = (msg, time.monotonic())

    def on_teleop_speed(self, msg):
        self.speeds["teleop"] = (msg, time.monotonic())

    def tick(self):
        cmd = Twist()  # all zeros = stand still
        source = SPEED_SOURCE.get(self.state)
        if source in self.speeds:
            speed, arrived = self.speeds[source]
            if time.monotonic() - arrived <= STALE_AFTER:
                cmd = speed

        # limit the speed before it goes to the motors
        safe = Twist()
        safe.linear.x = max(-MAX_SPEED, min(cmd.linear.x, MAX_SPEED))
        safe.angular.z = max(-MAX_TURN, min(cmd.angular.z, MAX_TURN))
        self.cmd_pub.publish(safe)

        # sent every tick so a node that starts late still hears them
        state = String()
        state.data = self.state
        self.state_pub.publish(state)
        led = String()
        led.data = self.led
        self.led_pub.publish(led)


def main():
    # keep Ctrl+C for our own code, so the stop command still goes out
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Mission()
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

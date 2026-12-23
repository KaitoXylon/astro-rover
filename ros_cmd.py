"""Publishes velocity commands (Twist) and simple words (String) on ROS 2 Jazzy.

If rclpy is not installed this runs as a dry run that only prints, so the rest of
the project can be developed on a machine without ROS 2.

Safety:
  * a background timer republishes the last command at PUBLISH_HZ, and replaces it
    with zeros if no new command arrived for STALE_AFTER seconds (vision loop hung)
  * speeds are clamped to the limits in steering.py
  * zeros are published on exit, including after an uncaught exception
This does not replace a physical emergency stop.
"""
import atexit
import threading
import time

from steering import MAX_ANGULAR, MAX_LINEAR

try:
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from geometry_msgs.msg import Twist, TwistStamped
    from std_msgs.msg import String
    from rclpy.node import Node
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False

USE_STAMPED = False   # check what the motor driver wants: ros2 topic info /cmd_vel --verbose
PUBLISH_HZ = 10
STALE_AFTER = 0.5     # seconds


class CmdVelPublisher:
    def __init__(self, node_name, topic, word_topic=None):
        """topic: where speeds go. word_topic: where say() sends words (optional)."""
        self._cmd = (0.0, 0.0)
        self._stamp = time.monotonic()
        self._closed = False
        self._last_printed = None
        self._word_topic = word_topic

        if HAVE_ROS:
            # keep Ctrl+C for our own code, so the stop command still goes out
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            self._node = Node(node_name)
            msg_type = TwistStamped if USE_STAMPED else Twist
            self._pub = self._node.create_publisher(msg_type, topic, 10)
            if word_topic is not None:
                self._word_pub = self._node.create_publisher(String, word_topic, 10)
            self._node.create_timer(1.0 / PUBLISH_HZ, self._tick)
            threading.Thread(target=rclpy.spin, args=(self._node,), daemon=True).start()
        else:
            self._node = None
            print("rclpy not found: DRY RUN, commands are only printed")

        atexit.register(self.shutdown)

    def send(self, linear, angular):
        linear = max(0.0, min(float(linear), MAX_LINEAR))
        angular = max(-MAX_ANGULAR, min(float(angular), MAX_ANGULAR))
        self._cmd = (linear, angular)
        self._stamp = time.monotonic()

        if self._node is None and self._cmd != self._last_printed:
            print(f"cmd_vel linear={linear:.2f} angular={angular:.2f}")
            self._last_printed = self._cmd

    def say(self, word):
        """Send one word, e.g. "FOLLOW", on word_topic."""
        if self._node is None:
            print(f"{self._word_topic}: {word}")
            return
        msg = String()
        msg.data = word
        self._word_pub.publish(msg)

    def _tick(self):
        linear, angular = self._cmd
        if time.monotonic() - self._stamp > STALE_AFTER:
            linear, angular = 0.0, 0.0
        self._publish(linear, angular)

    def _publish(self, linear, angular):
        if USE_STAMPED:
            msg = TwistStamped()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            twist = msg.twist
        else:
            msg = Twist()
            twist = msg
        twist.linear.x = linear
        twist.angular.z = angular
        self._pub.publish(msg)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._cmd = (0.0, 0.0)
        self._stamp = time.monotonic()
        if self._node is not None:
            for _ in range(5):
                try:
                    self._publish(0.0, 0.0)
                except Exception:
                    pass  # best effort: keep trying to send the stop
                time.sleep(0.05)
            try:
                rclpy.shutdown()
            except Exception:
                pass  # already shut down
        else:
            print("cmd_vel linear=0.00 angular=0.00 (shutdown)")

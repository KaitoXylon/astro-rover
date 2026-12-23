# gesture_node.py
# Watches the camera and reports what the astronaut does.
#   right hand above head -> LOCK onto that person (inside this file only)
#   T-pose         -> sends "FOLLOW" on /astronaut/cmd
#   locked person gone -> sends "PERSON_LOST" on /astronaut/cmd
# Every frame it also sends a suggested speed on /follow/cmd_vel.
# It never drives the rover: mission control decides whether to use the speed.
# Topic in: /zed/zed_node/rgb/color/rect/image (Image)  the ZED picture

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO
from steering import steer, same_person

# keypoint numbers (COCO)
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10

HOLD_FRAMES = 3    # a gesture must be held this many frames in a row
LOST_FRAMES = 8    # frames without the locked person before PERSON_LOST


def hand_above_head(person, wrist):
    wrist_y = person[wrist][1]
    nose_y = person[NOSE][1]
    if wrist_y == 0 or nose_y == 0:  # 0 means not seen
        return False
    return wrist_y < nose_y  # y grows downward


def t_pose(person):
    # both arms straight out: wrists at shoulder height and far apart
    lw_x, lw_y = person[L_WRIST]
    rw_x, rw_y = person[R_WRIST]
    ls_x, ls_y = person[L_SHOULDER]
    rs_x, rs_y = person[R_SHOULDER]
    if lw_y == 0 or rw_y == 0 or ls_y == 0 or rs_y == 0:
        return False

    shoulder_width = abs(ls_x - rs_x)
    if shoulder_width == 0:
        return False
    level = abs(lw_y - ls_y) < 0.5 * shoulder_width and abs(rw_y - rs_y) < 0.5 * shoulder_width
    wide = abs(lw_x - rw_x) > 3 * shoulder_width
    return level and wide


def get_gesture(person):
    if t_pose(person):
        return "FOLLOW"
    if hand_above_head(person, R_WRIST) and not hand_above_head(person, L_WRIST):
        return "LOCK"
    return "NONE"


class GestureNode(Node):
    def __init__(self):
        super().__init__("gesture_node")
        self.model = YOLO("yolo26m-pose.pt")

        self.locked_id = None   # tracker id of the astronaut, None = nobody locked
        self.prev_box = None    # their box last frame, to catch tracker id swaps
        self.missing = 0

        self.last_gesture = "NONE"
        self.last_who = None
        self.count = 0
        self.armed = True       # hands must go back to NONE before the next command

        self.cmd_pub = self.create_publisher(Twist, "/follow/cmd_vel", 10)
        self.word_pub = self.create_publisher(String, "/astronaut/cmd", 10)

        # keep only the newest picture, YOLO is slower than the camera
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, "/zed/zed_node/rgb/color/rect/image", self.on_image, qos)
        print("waiting for the ZED picture...")

    def on_image(self, msg):
        channels = msg.step // msg.width   # ZED sends BGRA: 4 numbers per pixel
        pixels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, channels)
        frame = pixels[:, :, :3].copy()    # OpenCV wants only B, G, R
        frame_h, frame_w = frame.shape[0], frame.shape[1]

        detect = self.model.track(frame, persist=True, verbose=False)
        annotate = detect[0].plot()

        gesture, who, box = self.find_gesture(detect[0], frame_w)
        self.check_lost(box)
        self.use_gesture(gesture, who)

        lin, ang = steer(box, frame_w, frame_h)
        cmd = Twist()
        cmd.linear.x = lin
        cmd.angular.z = ang
        self.cmd_pub.publish(cmd)

        cv2.putText(annotate, f"locked={self.locked_id} gesture={gesture} v={lin:.2f} w={ang:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("gesture_node", annotate)
        cv2.waitKey(1)  # needed to draw the window

    def find_gesture(self, result, frame_w):
        kp = result.keypoints.xy.tolist()

        ids = result.boxes.id
        if ids is None:
            id_list = [None] * len(kp)
        else:
            id_list = ids.int().tolist()

        gesture = "NONE"
        who = None   # id of the person giving the gesture
        box = None   # box of the locked person, if seen

        if self.locked_id is None:
            # nobody locked: anyone may LOCK
            for i in range(len(kp)):
                if id_list[i] is not None and get_gesture(kp[i]) == "LOCK":
                    gesture = "LOCK"
                    who = id_list[i]
                    break
        elif self.locked_id in id_list:
            # locked: only listen to the astronaut
            i = id_list.index(self.locked_id)
            box = result.boxes.xywh[i].tolist()
            if self.prev_box is None or same_person(self.prev_box, box, frame_w):
                gesture = get_gesture(kp[i])
                who = self.locked_id
            else:
                box = None  # same id, very different box: tracker swapped people

        return gesture, who, box

    def check_lost(self, box):
        # is the locked astronaut still here?
        if self.locked_id is not None:
            if box is None:
                self.missing += 1
                if self.missing == LOST_FRAMES:
                    self.say("PERSON_LOST")
                    print("lost astronaut", self.locked_id)
                    self.locked_id = None
                    self.prev_box = None
            else:
                self.missing = 0
                self.prev_box = box

    def use_gesture(self, gesture, who):
        # debounce: same gesture from the same person for HOLD_FRAMES frames
        if gesture == self.last_gesture and who == self.last_who:
            self.count += 1
        else:
            self.last_gesture = gesture
            self.last_who = who
            self.count = 1

        if self.count == HOLD_FRAMES:
            if gesture == "NONE":
                self.armed = True
            elif self.armed:
                self.armed = False
                if gesture == "LOCK" and self.locked_id is None:
                    self.locked_id = who
                    self.prev_box = None
                    self.missing = 0
                    print("locked astronaut", who)
                elif gesture == "FOLLOW":
                    self.say("FOLLOW")

    def say(self, word):
        msg = String()
        msg.data = word
        self.word_pub.publish(msg)


def main():
    # keep Ctrl+C for our own code, so the stop command still goes out
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = GestureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())  # stop
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# gesture_node.py
# Watches the camera and reports what the astronaut does.
#   right hand above head -> LOCK onto that person (inside this file only)
#   T-pose         -> sends "FOLLOW" on /astronaut/cmd
#   locked person gone -> sends "PERSON_LOST" on /astronaut/cmd
# Every frame it also sends a suggested speed on /follow/cmd_vel.
# It never drives the rover: mission control decides whether to use the speed.

import cv2
from ultralytics import YOLO
from steering import steer, same_person
from ros_cmd import CmdVelPublisher

model = YOLO("yolo26m-pose.pt")
cam = cv2.VideoCapture(0)
out = CmdVelPublisher("gesture_node", "/follow/cmd_vel", "/astronaut/cmd")

# keypoint numbers (COCO)
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10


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


hold_frames = 3    # a gesture must be held this many frames in a row
lost_frames = 8    # frames without the locked person before PERSON_LOST

locked_id = None   # tracker id of the astronaut, None = nobody locked
prev_box = None    # their box last frame, to catch tracker id swaps
missing = 0

last_gesture = "NONE"
last_who = None
count = 0
armed = True       # hands must go back to NONE before the next command

while True:
    ret, frame = cam.read()
    if not ret:
        print("Could NOT read the camera.")
        break
    frame_h, frame_w = frame.shape[0], frame.shape[1]

    detect = model.track(frame, persist=True, verbose=False)
    annotate = detect[0].plot()
    kp = detect[0].keypoints.xy.tolist()

    ids = detect[0].boxes.id
    if ids is None:
        id_list = [None] * len(kp)
    else:
        id_list = ids.int().tolist()

    gesture = "NONE"
    who = None   # id of the person giving the gesture
    box = None   # box of the locked person, if seen

    if locked_id is None:
        # nobody locked: anyone may LOCK
        for i in range(len(kp)):
            if id_list[i] is not None and get_gesture(kp[i]) == "LOCK":
                gesture = "LOCK"
                who = id_list[i]
                break
    elif locked_id in id_list:
        # locked: only listen to the astronaut
        i = id_list.index(locked_id)
        box = detect[0].boxes.xywh[i].tolist()
        if prev_box is None or same_person(prev_box, box, frame_w):
            gesture = get_gesture(kp[i])
            who = locked_id
        else:
            box = None  # same id, very different box: tracker swapped people

    # is the locked astronaut still here?
    if locked_id is not None:
        if box is None:
            missing += 1
            if missing == lost_frames:
                out.say("PERSON_LOST")
                print("lost astronaut", locked_id)
                locked_id = None
                prev_box = None
        else:
            missing = 0
            prev_box = box

    # debounce: same gesture from the same person for hold_frames frames
    if gesture == last_gesture and who == last_who:
        count += 1
    else:
        last_gesture = gesture
        last_who = who
        count = 1

    if count == hold_frames:
        if gesture == "NONE":
            armed = True
        elif armed:
            armed = False
            if gesture == "LOCK" and locked_id is None:
                locked_id = who
                prev_box = None
                missing = 0
                print("locked astronaut", who)
            elif gesture == "FOLLOW":
                out.say("FOLLOW")

    lin, ang = steer(box, frame_w, frame_h)
    out.send(lin, ang)

    cv2.putText(annotate, f"locked={locked_id} gesture={gesture} v={lin:.2f} w={ang:.2f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("gesture_node", annotate)
    if cv2.waitKey(1) == ord("q"):
        break

out.shutdown()
cam.release()
cv2.destroyAllWindows()

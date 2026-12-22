import cv2
from ultralytics import YOLO
from brain import next_mode
from steering import steer, same_person
from ros_cmd import CmdVelPublisher


model = YOLO("yolo26m-pose.pt")  

cam = cv2.VideoCapture(0)

def HandRaised (person, wr,sh) -> bool:
    wrist_y = person[wr][1]
    shoulder_y = person[sh][1]
    if wrist_y ==0 or shoulder_y == 0:
        return False

    if wrist_y < shoulder_y:
        return True
    return False


def get_gesture(person):
    right_up = HandRaised(person,10,6)
    left_up = HandRaised(person,9,5)

    if right_up and left_up:
        return "LOCK"

    if right_up:
        return "FOLLOW"
    if left_up:
        return "STAY"    
    return "NONE"



hold_frames = 3

last_gesture = "NONE"

count = 0
mode = "SEARCH"

# tracker id of the locked astronaut, None while nobody is locked
locked_id = None

# frames in a row with nobody in view; ~5 fps, so 8 frames is about 1.5 s
lost_frames = 8

last_candidate = None  # who gave the last LOCK gesture
armed = True           # True when hands were down, so a new command is accepted
prev_box = None        # box of the locked person in the previous frame
missing = 0


cmd = CmdVelPublisher()

while True:
    ret, frame = cam.read()

    if not ret:
        print("Could NOT read the camera.")
        break
    
    detect = model.track(frame, persist=True)

    annotate = detect[0].plot()

    kp = detect[0].keypoints.xy
    people = len(kp)

    # tracker ids, one per person; None until the tracker has assigned them
    ids = detect[0].boxes.id
    if ids is None:
        id_list = [None] * people
    else:
        id_list = ids.int().tolist()

    candidate = None  # id of whoever gives LOCK this frame
    box = None        # (cx, cy, w, h) in pixels of the locked person
    if locked_id is None:
        # nobody locked yet: look for anyone showing LOCK
        present = people > 0
        gesture = "NONE"
        for i in range(people):
            if id_list[i] is not None and get_gesture(kp[i]) == "LOCK":
                gesture = "LOCK"
                candidate = id_list[i]
                break
    elif locked_id in id_list:
        # locked: read only the locked person, ignore everyone else
        present = True
        idx = id_list.index(locked_id)
        gesture = get_gesture(kp[idx])
        box = detect[0].boxes.xywh[idx].tolist()
        if prev_box is not None and not same_person(prev_box, box, frame.shape[1]):
            # same id but a very different box: the tracker probably swapped people
            present = False
            gesture = "NONE"
            box = None
    else:
        present = False
        gesture = "NONE"

    if box is not None:
        prev_box = box  # the next frame is compared against this box

    if present:
        # a person is in view
        # (the locked person, or anyone while nobody is locked)
        mode = next_mode(mode, "PERSON_SEEN")
        missing = 0
        
    else:
        # nobody in view, or the locked astronaut is gone
        missing += 1
        if missing == lost_frames:
            mode = next_mode(mode, "PERSON_LOST")
            print("person lost", mode)
            locked_id = None  # astronaut has to LOCK again
            prev_box = None
    
    if gesture == last_gesture and candidate == last_candidate:
        count+=1

    else:
        last_gesture = gesture
        last_candidate = candidate
        count = 1
    if count== hold_frames:

        if last_gesture == "NONE":
            armed = True  # hands are down: ready for the next command
        elif armed:
            armed = False  # one command per raise: hands must come down first
            new_mode = next_mode(mode, last_gesture)
            if mode == "FOUND" and new_mode == "STAY":
                locked_id = candidate  # lock onto whoever gave the LOCK
                prev_box = None
            mode = new_mode
        print(last_gesture, mode)
       

    lin, ang = steer(mode, box, frame.shape[1], frame.shape[0])
    cmd.send(lin, ang)
    cv2.putText(annotate, f"{mode} v={lin:.2f} w={ang:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('CAM', annotate)


    if cv2.waitKey(1)==ord('q'):
        break


cmd.shutdown()
cam.release()

cv2.destroyAllWindows()




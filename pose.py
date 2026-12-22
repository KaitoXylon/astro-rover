import cv2
from ultralytics import YOLO
from brain import next_mode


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
missing = 0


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
        gesture = get_gesture(kp[id_list.index(locked_id)])
    else:
        present = False
        gesture = "NONE"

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
    
    if gesture == last_gesture:
        count+=1

    else:
        last_gesture = gesture
        count = 1
    if count== hold_frames:

        new_mode = next_mode(mode, last_gesture)
        if mode == "FOUND" and new_mode == "STAY":
            locked_id = candidate  # lock onto whoever gave the LOCK
        mode = new_mode
        print(last_gesture, mode)
       

    cv2.imshow('CAM', annotate)


    if cv2.waitKey(1)==ord('q'):
        break


cam.release()

cv2.destroyAllWindows()




import cv2
from ultralytics import YOLO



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
    return "NO COMMAND"



hold_frames = 3

last_gesture = "NONE"

count = 0



while True:
    ret, frame = cam.read()

    if not ret:
        print("Could NOT read the camera.")
        break
    
    detect = model(frame)

    annotate = detect[0].plot()

    kp = detect[0].keypoints.xy
    people = len(kp)

    if people > 0:
        #righthand raised
        gesture = get_gesture(kp[0])
    else:
        gesture = "NONE"
    
    if gesture == last_gesture:
        count+=1

    else:
        last_gesture = gesture
        count = 1
    if count== hold_frames:
        print(last_gesture)
       

    cv2.imshow('CAM', annotate)


    if cv2.waitKey(1)==ord('q'):
        break


cam.release()

cv2.destroyAllWindows()




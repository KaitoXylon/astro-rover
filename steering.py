"""Turn the locked person's bounding box into (linear_x m/s, angular_z rad/s).

Pure maths: no camera and no ROS, so it can be tested with asserts.
ROS convention: +angular_z turns LEFT, so a person on the right of the image
needs a negative angular_z.

Every number below is a first guess. Calibrate on the real rover, and raise the
speeds only after the directions and stopping have been checked.
"""

MAX_LINEAR = 0.15    # m/s, forward only (the rover never reverses)
MAX_ANGULAR = 0.5    # rad/s

K_LINEAR = 0.5       # m/s per unit of height gap
K_ANGULAR = 0.8      # rad/s when the person is at the edge of the frame

TURN_DEAD_ZONE = 0.1    # ignore offsets smaller than this (fraction of half-width)
DIST_DEAD_ZONE = 0.03   # ignore gaps smaller than this (fraction of frame height)

# Box height as a fraction of the frame height stands in for distance.
TARGET_HEIGHT = 0.70    # CALIBRATE: box height when the astronaut is at the wanted distance
STOP_HEIGHT = 0.90      # at or above this the astronaut is too close (or cropped): stop


def steer(mode, box, frame_w, frame_h):
    """box is (cx, cy, w, h) in pixels for the locked person, or None."""
    if mode != "FOLLOW" or box is None:
        return 0.0, 0.0

    cx, _, _, h = box
    offset = (cx - frame_w / 2) / (frame_w / 2)   # -1 far left ... +1 far right
    height = h / frame_h

    if height >= STOP_HEIGHT:
        return 0.0, 0.0

    angular = 0.0
    if abs(offset) > TURN_DEAD_ZONE:
        angular = -K_ANGULAR * offset

    linear = 0.0
    gap = TARGET_HEIGHT - height
    if gap > DIST_DEAD_ZONE:
        # turn first, then drive: the further off-centre, the slower
        linear = K_LINEAR * gap * (1 - min(abs(offset), 1.0))

    linear = min(linear, MAX_LINEAR)
    angular = max(-MAX_ANGULAR, min(MAX_ANGULAR, angular))
    return linear, angular


MAX_JUMP = 0.25     # biggest sideways move between frames (fraction of frame width)
MAX_RESIZE = 0.4    # biggest height change between frames (fraction of the old height)


def same_person(old_box, new_box, frame_w):
    """False if the box moved or changed size too much to be the same person."""
    moved = abs(new_box[0] - old_box[0]) > MAX_JUMP * frame_w
    resized = abs(new_box[3] - old_box[3]) > MAX_RESIZE * old_box[3]
    return not (moved or resized)


W, H = 640, 480
FAR = (320, 240, 100, 0.30 * H)       # centred, small box: far away
AT_TARGET = (320, 240, 200, TARGET_HEIGHT * H)
TOO_CLOSE = (320, 240, 300, 0.95 * H)

# only FOLLOW moves, and no box means no motion
assert steer("STAY", FAR, W, H) == (0.0, 0.0)
assert steer("SEARCH", FAR, W, H) == (0.0, 0.0)
assert steer("FOUND", FAR, W, H) == (0.0, 0.0)
assert steer("FOLLOW", None, W, H) == (0.0, 0.0)

# far and centred: drive forward, no turn
lin, ang = steer("FOLLOW", FAR, W, H)
assert 0 < lin <= MAX_LINEAR and ang == 0.0

# person on the right turns right (negative), on the left turns left (positive)
assert steer("FOLLOW", (560, 240, 100, 0.30 * H), W, H)[1] < 0
assert steer("FOLLOW", (80, 240, 100, 0.30 * H), W, H)[1] > 0

# small offset is inside the dead zone
assert steer("FOLLOW", (330, 240, 100, 0.30 * H), W, H)[1] == 0.0

# off-centre is slower than centred
assert steer("FOLLOW", (560, 240, 100, 0.30 * H), W, H)[0] < lin

# at the target distance: stop; too close: stop everything; closer than target: never reverse
assert steer("FOLLOW", AT_TARGET, W, H) == (0.0, 0.0)
assert steer("FOLLOW", TOO_CLOSE, W, H) == (0.0, 0.0)
assert steer("FOLLOW", (320, 240, 200, 0.80 * H), W, H)[0] == 0.0

# speed caps hold even for a huge error
lin, ang = steer("FOLLOW", (639, 240, 10, 5), W, H)
assert 0 <= lin <= MAX_LINEAR and abs(ang) <= MAX_ANGULAR

# same_person: small movement is fine, a big jump or a big size change is not
old = (320, 240, 100, 300)
assert same_person(old, (330, 240, 100, 310), W)
assert not same_person(old, (320 + 0.3 * W, 240, 100, 300), W)
assert not same_person(old, (320, 240, 100, 100), W)

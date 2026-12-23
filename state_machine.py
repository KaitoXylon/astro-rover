# state_machine.py
# Decides what the rover does next. No ROS, no camera. Just rules.
#
# States: GO_TO_GNSS, STAY, FOLLOW, COME, FETCH, GIVE, TELEOP

ASTRONAUT_COMMANDS = ["FOLLOW", "STAY", "COME", "FETCH", "GIVE"]


def next_state(state, event):
    # 1. The operator always wins
    if event == "C2_TELEOP":
        return "TELEOP"
    if state == "TELEOP":
        if event == "C2_AUTO":
            return "STAY"
        return "TELEOP"  # a human is driving, ignore everything else

    # 2. Driving to the GNSS point: only arriving matters
    if state == "GO_TO_GNSS":
        if event == "ARRIVED":
            return "STAY"
        return "GO_TO_GNSS"

    # 3. STAY always stops the rover
    if event == "STAY":
        return "STAY"

    # 4. Arm is busy: don't drive away until it finishes
    if state == "FETCH" or state == "GIVE":
        if event == "ARM_DONE":
            return "STAY"
        return state

    # 5. Moving toward the astronaut
    if state == "COME" and event == "REACHED":
        return "STAY"
    if (state == "FOLLOW" or state == "COME") and event == "PERSON_LOST":
        return "STAY"  # stopping on our own is free (rule 1.e.xi)

    # 6. A new command from the astronaut
    if event in ASTRONAUT_COMMANDS:
        return event

    return state


# Tests: the rules that matter most
assert next_state("GO_TO_GNSS", "ARRIVED") == "STAY"
assert next_state("GO_TO_GNSS", "FOLLOW") == "GO_TO_GNSS"   # no commands before arrival
assert next_state("STAY", "FOLLOW") == "FOLLOW"
assert next_state("FOLLOW", "STAY") == "STAY"
assert next_state("FOLLOW", "PERSON_LOST") == "STAY"         # lost = stop
assert next_state("STAY", "PERSON_LOST") == "STAY"           # stay means stay
assert next_state("COME", "REACHED") == "STAY"
assert next_state("FETCH", "FOLLOW") == "FETCH"              # arm busy, don't drive
assert next_state("FETCH", "STAY") == "STAY"                 # but STAY still stops
assert next_state("GIVE", "ARM_DONE") == "STAY"
assert next_state("FOLLOW", "C2_TELEOP") == "TELEOP"
assert next_state("TELEOP", "FOLLOW") == "TELEOP"            # human driving, ignore astronaut
assert next_state("TELEOP", "C2_AUTO") == "STAY"
print("state_machine OK")

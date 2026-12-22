def next_mode(mode, event):
    if (mode == "FOUND" or mode == "STAY" or mode == "FOLLOW") and event == "PERSON_LOST":
        return "SEARCH"
    if mode == "SEARCH" and event == "PERSON_SEEN":
        return "FOUND"
    if mode == "FOUND" and event == "LOCK":
        return "STAY"
    if mode == "STAY" and event == "FOLLOW":
        return "FOLLOW"
    if mode == "FOLLOW" and event == "STAY":
        return "STAY"

    return mode

assert next_mode("FOUND", "LOCK") == "STAY"
assert next_mode("SEARCH", "PERSON_SEEN")=="FOUND"
assert next_mode("FOLLOW", "NONE") == "FOLLOW"
assert next_mode("FOUND", "FOLLOW") == "FOUND"
assert next_mode("SEARCH", "PERSON_LOST") == "SEARCH"
assert next_mode("FOLLOW", "PERSON_LOST") == "SEARCH"
assert next_mode("FOLLOW", "LOCK") == "FOLLOW"
assert next_mode("STAY", "FOLLOW") == "FOLLOW"
assert next_mode("FOLLOW", "STAY") == "STAY"
assert next_mode("FOUND", "PERSON_LOST") == "SEARCH"
assert next_mode("STAY", "PERSON_LOST") == "SEARCH"
assert next_mode("SEARCH", "STAY") == "SEARCH"
assert next_mode("SEARCH", "FOLLOW") == "SEARCH"
assert next_mode("FOUND", "STAY") == "FOUND"
assert next_mode("STAY", "NONE") == "STAY"
assert next_mode("SEARCH", "NONE") == "SEARCH"

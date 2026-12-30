import re


GOALS = {
    "a": (0.65, 0.30),
    "b": (0.60, -0.45),
    "c": (-0.55, 0.45),
    "d": (-0.60, -0.35),
}
GOAL_WORDS = {
    "a": "a", "ay": "a", "alpha": "a",
    "b": "b", "bee": "b", "be": "b", "bravo": "b",
    "c": "c", "see": "c", "sea": "c", "charlie": "c",
    "d": "d", "dee": "d", "delta": "d",
}
COMMANDS = {
    "stop": ("stop", "halt", "freeze", "stop moving", "emergency stop"),
    "wave": ("wave", "wave hello", "say hello", "wave your hand", "give a wave"),
    "look": ("look", "look ahead", "what do you see", "check the camera"),
    "cross": ("cross", "cross the course", "climb", "climb over the obstacle", "start the course"),
    "forward": ("forward", "move forward", "walk forward", "go forward"),
    "backward": ("backward", "backwards", "move backward", "walk backward", "go back"),
    "left": ("left", "turn left", "rotate left"),
    "right": ("right", "turn right", "rotate right"),
}
INTENT_NAMES = set(COMMANDS) | {f"go_{goal}" for goal in GOALS} | {"unknown"}


def parse_command(text):
    phrase = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    phrase = re.sub(r"^(?:(?:hey )?midori |please )+", "", phrase)
    phrase = phrase.removesuffix(" please")
    for intent, aliases in COMMANDS.items():
        if phrase in aliases:
            return intent
    match = re.fullmatch(r"(?:go to|walk to|head to|navigate to) (?:(?:checkpoint|marker|point) )?([a-z]+)", phrase)
    if match and match[1] in GOAL_WORDS:
        return f"go_{GOAL_WORDS[match[1]]}"
    return "unknown"

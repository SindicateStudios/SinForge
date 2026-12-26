"""Where the camera is and which way the person faces. Each choice is a sentence at the start of the prompt,
because what comes first counts most."""
import random
from itertools import product

ANGLES = {
    "Eye level": "Eye-level shot, the camera is at the height of the subject's eyes",
    "Top down": "Bird's-eye view, shot straight down from directly overhead, the floor fills the whole background",
    "High, looking down": "High-angle shot, the camera is up high and looks down",
    "Low, looking up": "Low-angle shot, the camera is near the ground and looks up",
    "Underneath, looking up": "Extreme worm's-eye view, the camera lies on the ground and points straight up, the subject "
                              "towers overhead against the sky or ceiling",
    "Dutch angle": "Dutch angle, the camera is tilted sideways, so the horizon and every wall and door frame run diagonally",
    "Viewer's eyes (POV)": "First-person point of view of someone standing right in front of the subject",
    "Selfie": "Arm's-length selfie, one arm of the subject reaches toward the camera",
    "Over someone's shoulder": "Over-the-shoulder shot, the blurred shoulder of another person is in the foreground",
    "Mirror": "Shot as a reflection in a mirror, the mirror's frame is visible",
    "Through a doorway": "Seen from the next room through an open doorway, the dark door frame surrounds the view",
    "Security camera": "Security camera footage from a high corner of the room, slightly grainy and wide",
    "Drone": "Aerial drone shot from high above at a slant",
}
FACING = {
    "Facing the camera": "Front view, the body and face are turned straight to the camera",
    "Three-quarter view": "Three-quarter view, the body is turned halfway to one side, the face still visible",
    "Side profile": "Side profile view, the body and face are turned fully sideways, only one side of the face is visible",
    "Facing away": "Seen from behind, back to the camera, the face is not visible",
    "Facing away, looking back": "Seen from behind, back to the camera, the head is turned to look back over one shoulder",
    "Three-quarter back": "Three-quarter back view, the body is turned mostly away from the camera, the face in lost profile",
}
BODY = {
    "Standing": "standing", "Walking": "walking, mid-step", "Running": "running, mid-stride", "Jumping": "jumping in mid-air",
    "Sitting": "sitting", "Sitting cross-legged": "sitting cross-legged on the floor", "Kneeling": "kneeling upright",
    "Crouching": "crouching low", "Lying on the back": "lying flat on the back",
    "Lying on the stomach": "lying on the stomach, propped up on the elbows", "Lying on the side": "lying on one side",
    "Leaning on a wall": "leaning against a wall", "Arms raised": "both arms raised overhead", "Dancing": "dancing",
}
FRAMING = {
    "Face close-up": "Close-up of the face, filling the picture", "Head and shoulders": "Framed from the shoulders up",
    "Waist up": "Framed from the waist up", "Thighs up": "Framed from the thighs up",
    "Full body": "Full body in frame from head to feet", "Wide": "Wide shot, the person is small and the place is the star",
}
LENS = {
    "Wide 24mm": "24mm wide-angle lens, stretched perspective", "Natural 50mm": "50mm lens, natural perspective",
    "Portrait 85mm": "85mm portrait lens, soft blurred background", "Telephoto 200mm": "200mm telephoto lens, compressed background",
    "Fisheye": "Fisheye lens, strongly curved edges", "Everything sharp": "Deep focus, everything sharp from front to back",
}
GROUPS = [ANGLES, FACING, BODY, FRAMING, LENS]
AWAY = ("Facing away", "Facing away, looking back", "Three-quarter back")


def combinations(*picked) -> list[tuple[str, ...]]:
    """One entry for each image to make. Two angles and two ways of facing give four."""
    return list(product(*[[name for name in names or [] if name in group] or [""] for names, group in zip(picked, GROUPS)]))


def add(prompt: str, view: tuple[str, ...]) -> str:
    angle, facing, body, framing, lens = (group.get(name, "") for group, name in zip(GROUPS, view))
    body = f"The person is {body}" if body else ""
    first = ". ".join(filter(None, [angle, facing, body, framing]))
    text = f"{first}. {prompt.strip()}" if first else prompt
    return f"{text.rstrip('. ')}. {lens}." if lens else text


# What someone sees looking down at themselves. It only works written this way: as soon as the prompt describes
# a person, the camera turns around to look at them. So it is a whole prompt, not a choice under Camera angle.
_FEET = ["bare feet on wooden sauna floorboards", "bare feet on a soft white rug", "bare feet on wet pool tiles",
         "bare feet on a tatami floor", "bare feet on warm sand", "bare feet on dark wooden floorboards"]
_LAP = ["a white towel", "a silk robe", "a white bed sheet", "a soft blanket"]
_WORN = ["a red summer dress", "a white knitted sweater", "a black evening dress", "a blue yukata", "a grey hoodie",
         "a green silk blouse"]
_LIT = ["warm golden lamplight, light steam", "soft morning window light", "bright midday sun", "pink and blue neon light",
        "flickering candlelight"]


def own_eyes(adult: bool) -> str:
    start = "Looking down at my own {} and feet, POV, camera at eye height pointing down. Close to the camera my own "
    feet, light = random.choice(_FEET), random.choice(_LIT)
    if adult:
        return (f"{start.format('cleavage')}enormous, round, heavy bare breasts seen from above, they hide most of my lap. "
                f"Behind them my knees under {random.choice(_LAP)} and my {feet}. Adult woman, {light}.")
    return (f"{start.format('chest')}large bust in {random.choice(_WORN)} seen from above, it hides most of my lap. "
            f"Behind it my knees and my {feet}. Adult woman, {light}.")

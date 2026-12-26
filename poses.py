"""Ready-made poses, drawn as the coloured stick figures the pose model reads."""
from functools import lru_cache

from PIL import Image, ImageDraw

NONE = "None"

# The 18 points, in order: nose, neck, then shoulder, elbow, wrist on the figure's right (our left), the same on
# the other side, hip, knee, ankle on each side, right eye, left eye, right ear, left ear.
_BONES = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
          (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
_COLOURS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
            (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
            (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def _head(x, y, look=0.0):
    """Nose, eyes and ears for a head at x, y. `look` turns it: -1 to our left, 1 to our right."""
    points = [(x + 5 * look, y), (x - 4 + 4 * look, y - 4), (x + 4 + 4 * look, y - 4), (x - 9 + 3 * look, y - 2),
              (x + 9 + 3 * look, y - 2)]
    if look > 0.5:
        points[4] = None
    if look < -0.5:
        points[3] = None
    return points


def _figure(head, look, neck, right_arm, left_arm, right_leg, left_leg):
    nose, right_eye, left_eye, right_ear, left_ear = _head(*head, look)
    return [nose, neck, *right_arm, *left_arm, *right_leg, *left_leg, right_eye, left_eye, right_ear, left_ear]


# Each figure is drawn in its own box. The units don't matter: it is scaled to fit the image.
_OFF = [None, None, None]
POSES = {
    "Standing, arms at sides": _figure(
        (50, 14), 0, (50, 30), [(36, 31), (32, 52), (31, 72)], [(64, 31), (68, 52), (69, 72)],
        [(42, 76), (42, 108), (42, 140)], [(58, 76), (59, 108), (60, 140)]),
    "Standing, hands on hips": _figure(
        (50, 14), 0, (50, 30), [(36, 31), (20, 50), (38, 70)], [(64, 31), (80, 50), (62, 70)],
        [(42, 76), (39, 108), (37, 140)], [(58, 76), (61, 108), (64, 140)]),
    "Standing, arms crossed": _figure(
        (50, 14), 0, (50, 30), [(36, 31), (30, 52), (59, 48)], [(64, 31), (70, 52), (41, 50)],
        [(42, 76), (42, 108), (42, 140)], [(58, 76), (59, 108), (61, 140)]),
    "Leaning, one hand in hair": _figure(
        (54, 15), 0.2, (50, 31), [(37, 34), (32, 55), (35, 74)], [(63, 31), (79, 20), (64, 5)],
        [(45, 77), (40, 108), (43, 140)], [(60, 75), (64, 107), (58, 139)]),
    "Waving": _figure(
        (50, 14), 0, (50, 30), [(36, 31), (18, 24), (16, 2)], [(64, 31), (69, 52), (70, 72)],
        [(42, 76), (42, 108), (42, 140)], [(58, 76), (59, 108), (60, 140)]),
    "Pointing to the side": _figure(
        (50, 14), 0.4, (50, 30), [(36, 31), (30, 50), (42, 66)], [(64, 31), (86, 32), (108, 30)],
        [(42, 76), (42, 108), (41, 140)], [(58, 76), (60, 108), (62, 140)]),
    "Both arms raised": _figure(
        (50, 14), 0, (50, 30), [(36, 30), (22, 12), (18, -12)], [(64, 30), (78, 12), (82, -12)],
        [(42, 76), (39, 108), (36, 140)], [(58, 76), (61, 108), (64, 140)]),
    "Holding a phone up (selfie)": _figure(
        (46, 15), 0.2, (46, 31), [(33, 33), (28, 54), (36, 72)], [(59, 31), (76, 34), (84, 13)],
        [(39, 77), (39, 109), (39, 141)], [(54, 77), (56, 109), (57, 141)]),
    "Filming with a gimbal": _figure(
        (50, 14), 0.5, (50, 30), [(37, 32), (40, 53), (62, 56)], [(62, 31), (68, 51), (84, 43)],
        [(43, 76), (40, 108), (34, 140)], [(57, 76), (63, 107), (68, 139)]),
    "Walking": _figure(
        (50, 14), 0.3, (50, 30), [(39, 32), (30, 51), (36, 69)], [(61, 31), (70, 50), (80, 64)],
        [(45, 76), (56, 106), (62, 138)], [(56, 76), (46, 107), (30, 133)]),
    "Running": _figure(
        (60, 14), 0.8, (55, 30), [(47, 32), (32, 46), (46, 60)], [(62, 32), (74, 48), (90, 38)],
        [(46, 74), (70, 88), (66, 118)], [(53, 75), (40, 104), (12, 108)]),
    "Sitting on a chair": _figure(
        (50, 14), 0, (50, 30), [(36, 31), (30, 52), (38, 70)], [(64, 31), (70, 52), (62, 70)],
        [(41, 76), (35, 90), (36, 124)], [(59, 76), (66, 90), (65, 124)]),
    "Sitting cross-legged": _figure(
        (50, 14), 0, (50, 30), [(36, 31), (27, 52), (26, 72)], [(64, 31), (73, 52), (74, 72)],
        [(41, 78), (14, 86), (52, 96)], [(59, 78), (86, 86), (48, 98)]),
    "Crouching": _figure(
        (50, 16), 0.2, (50, 32), [(37, 34), (30, 55), (42, 72)], [(63, 34), (72, 54), (62, 72)],
        [(42, 78), (28, 68), (33, 102)], [(58, 78), (74, 70), (68, 103)]),
    "Waist up, facing camera": _figure(
        (50, 14), 0, (50, 30), [(35, 32), (29, 56), (30, 80)], [(65, 32), (71, 56), (70, 80)],
        _OFF, _OFF),
    "Waist up, chin on hand": _figure(
        (52, 15), 0.1, (50, 31), [(35, 34), (30, 62), (58, 68)], [(64, 33), (72, 62), (58, 29)],
        _OFF, _OFF),
}


def names():
    return [NONE, *POSES]


@lru_cache(maxsize=32)
def draw(name: str, width: int, height: int, flip: bool = False) -> Image.Image:
    points = POSES[name]
    known = [point for point in points if point]
    left, right = min(x for x, _ in known), max(x for x, _ in known)
    top, bottom = min(y for _, y in known) - 9, max(y for _, y in known)
    waist_up = points[8] is None
    # A full figure keeps a little room around it. A waist-up one runs out of the bottom of the picture.
    scale = min(width * 0.82 / (right - left), height * (0.80 if waist_up else 0.86) / (bottom - top))
    x0 = (width - (right + left) * scale) / 2
    y0 = height - bottom * scale - (0 if waist_up else height * 0.05)
    place = [point and (point[0] * scale + x0, point[1] * scale + y0) for point in points]
    if flip:
        place = [point and (width - point[0], point[1]) for point in place]
        for a, b in ((2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13), (14, 15), (16, 17)):
            place[a], place[b] = place[b], place[a]
    big = 2
    canvas = Image.new("RGB", (width * big, height * big))
    pen = ImageDraw.Draw(canvas)
    thick = max(3, round(min(width, height) / 110)) * big

    def dot(point, size, colour):
        x, y = point[0] * big, point[1] * big
        pen.ellipse((x - size, y - size, x + size, y + size), fill=colour)

    for (a, b), colour in zip(_BONES, _COLOURS):
        if place[a] and place[b]:
            dim = tuple(round(value * 0.6) for value in colour)
            pen.line([(place[a][0] * big, place[a][1] * big), (place[b][0] * big, place[b][1] * big)], dim, thick)
    for point, colour in zip(place, _COLOURS):
        if point:
            dot(point, thick * 0.55, colour)
    return canvas.resize((width, height), Image.LANCZOS)

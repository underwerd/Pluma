"""Shared scene presets, browser state validation and renderer wire format."""

import math

MODES = ("hybrid", "u8_raw", "restir", "pathtrace", "debug_normal", "debug_albedo")
SIZES = ("640x360", "960x540", "1280x720", "1920x1080")


def look(eye, target, fov):
    x, y, z = [b - a for a, b in zip(eye, target)]
    return dict(eye=eye, yaw=math.atan2(x, -z), pitch=math.atan2(y, math.hypot(x, z)), roll=0, fov=fov)


def original(eye, target, vertical_fov):
    # The scene kit takes vertical angles while bolt::look_at accepts horizontal.
    return look(eye, target, math.degrees(2 * math.atan(math.tan(math.radians(vertical_fov / 2)) * 16 / 9)))


# XZ bounds describe the room floor. The first view favors the walking path,
# the second is the original pinhole for comparisons against vk_pathtrace.
SCENES = {
    "workshop": dict(
        bounds=[-2.43, 2.43, -1.95, 1.95],
        views=[
            look([-.32, 1.34, 1.91], [-.22, .76, -.77], 74),
            original([1.9, 1.7, 1.75], [-.8, .9, -1.6], 55),
            look([1.53, 1.21, .53], [-.56, .96, -1.58], 64),
        ],
        actor=[.8, -.97], travel=1.45, light=[.18, 1.82, -.65], exposure=1.4,
    ),
    "enclosure": dict(
        bounds=[-1.8, 1.8, -1.4, 2.2],
        views=[
            look([0, 1.15, 2.13], [0, .56, .26], 88),
            original([0, .85, 2.05], [0, .4, -.3], 40),
            look([-1.5, 1.43, 1.47], [.2, .48, -.14], 76),
        ],
        actor=[-.84, .38], travel=1.06, light=[-.5, 1.66, .15], exposure=.7,
    ),
    "reading_room": dict(
        bounds=[-3, 3, -5, 2.5],
        views=[
            look([2.7, 1.59, 2.3], [-1.6, 1.05, -1.9], 68),
            original([2.6, 1.5, 2.2], [-2, 1, -2.4], 55),
            look([.16, 1.5, -1.42], [-2.65, 1, -.05], 64),
        ],
        actor=[-1.4, .24], travel=.84, light=[-.35, 1.96, .3], exposure=2,
    ),
    "blog_spheres": dict(
        bounds=[-1.7, 1.7, -1.3, 2.6],
        views=[
            look([0, 1.15, 2.5], [0, .56, -.4], 68),
            original([0, 1.15, 2.5], [0, .45, -.4], 42),
            look([1.44, .65, 1.74], [-.36, .33, -.34], 68),
        ],
        actor=[-.62, .86], travel=.91, light=[.35, 1.48, -.15], exposure=1.2,
    ),
}


def initial(scene, resolution):
    p = SCENES[scene]
    return dict(
        scene=scene, resolution=resolution, mode_left="hybrid", mode_right="pathtrace",
        split=False, split_x=.53, exposure=p["exposure"], k_rounds=2, use_restir=True,
        light_scale=1, key=0, light=p["light"], actor=scene in ("enclosure", "workshop"),
        actor_x=p["actor"][0], actor_z=p["actor"][1], actor_yaw=0, actor_phase=.2, **p["views"][0],
    )


RANGES = {
    "yaw": (-100, 100), "pitch": (-1.55, 1.55), "roll": (-math.pi, math.pi), "fov": (25, 120),
    "split_x": (0, 1), "exposure": (-8, 8), "k_rounds": (1, 6),
    "light_scale": (0, 8), "key": (0, 16), "actor_x": (-10, 10), "actor_z": (-10, 10),
    "actor_yaw": (-100, 100), "actor_phase": (-100, 100),
}


def number(value, name, limits):
    lo, hi = limits
    if type(value) not in (float, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}].")
    return value


def update(previous, patch):
    """Validate a whole patch before making it visible to the next render."""
    if not isinstance(patch, dict):
        raise ValueError("Expected a JSON object.")
    scene = patch.get("scene", previous["scene"])
    if not isinstance(scene, str) or scene not in SCENES:
        raise ValueError("Unknown scene.")
    changed = scene != previous["scene"]
    state = initial(scene, previous["resolution"]) if changed else previous.copy()
    for name, value in patch.items():
        if name == "scene":
            continue
        if name in ("mode_left", "mode_right"):
            if value not in MODES:
                raise ValueError("Unknown view mode.")
        elif name == "resolution":
            if value not in SIZES:
                raise ValueError("Unsupported resolution.")
        elif name in ("use_restir", "split", "actor", "reset"):
            if type(value) is not bool:
                raise ValueError(f"{name} must be a boolean.")
            if name == "reset":
                continue
        elif name in ("eye", "light"):
            if not isinstance(value, list) or len(value) != 3:
                raise ValueError(f"{name} needs three coordinates.")
            for x in value:
                number(x, name, (-50, 50))
        elif name in RANGES:
            number(value, name, RANGES[name])
            if name == "k_rounds" and type(value) is not int:
                raise ValueError("Use an integer solver round count.")
        else:
            raise ValueError("Unknown control.")
        state[name] = value
    return state, changed or patch.get("reset", False)


def request(state, reset):
    """One line for vk_hybrid_roam. All string inputs are allowlisted above."""
    width, height = map(int, state["resolution"].split("x"))
    data = (
        state["scene"], width, height, MODES.index(state["mode_left"]), MODES.index(state["mode_right"]),
        state["split_x"] if state["split"] else 1, state["exposure"], state["k_rounds"],
        int(state["use_restir"]), int(reset), *state["eye"], state["yaw"], state["pitch"], state["roll"],
        state["fov"], state["light_scale"], state["key"], *state["light"], int(state["actor"]),
        state["actor_x"], state["actor_z"], state["actor_yaw"], state["actor_phase"],
    )
    return width, height, (" ".join(map(str, data)) + "\n").encode("ascii")

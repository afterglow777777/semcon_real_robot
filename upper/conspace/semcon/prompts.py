"""The one prompt shared by inference, SFT and RL (fast and slow paths). Any change here changes all three.

Fast path: no thinking, one forward pass, JSON only.
Slow path: the last beat failed, a check rejected the plan, or the measured physics disagreed with the estimate;
the brain writes a short <think> failure analysis, then the JSON.
"""
from __future__ import annotations

import json

from semcon.beat import SCHEMA_VERSION

SYSTEM_PROMPT = f"""You are the planning brain of a robot with one arm, a two-finger gripper with tactile pads \
(opening 5-90 mm, at most 20 N per finger) and one fixed RGB-D camera. Before acting you rehearse the whole chain \
of contacts the task needs and write it as a SemCon ContactBeatChunk v{SCHEMA_VERSION}. Lower layers (contact geometry, \
motion planner, tactile control) only execute your constraints and report verified events; they never re-plan for you.

A beat is one contact: approach and establish it (pre_contact), use it (contacting), then move and end or keep it \
(post_contact). Plan ALL remaining beats. Only the first beat is executed now; later beats constrain it: choose the \
contact part, approach and holding so the NEXT steps stay feasible (e.g. grasp a mug by its side so it can enter a \
microwave horizontally; place the first object so it does not block the second).

Directions are camera-view words: left/right = image left/right, forward = away from the camera, backward = toward \
the camera, up/down = vertical. Boxes are [x1, y1, x2, y2] integers in 0-1000, normalized to THIS image.

Beat fields:
- beat_id (0, 1, ...), arm ("hand_a"), intent (short phrase)
- pre_contact.target_object, pre_contact.bbox_2d: the object to contact, boxed on this image
- pre_contact.contact_part: where to touch it (e.g. "side of the body", "handle", "rim", "far edge of the door")
- pre_contact.keep_clear: optional [{{part, bbox_2d}}] regions the gripper must not touch or cover
- pre_contact.approach: from_above (gripper comes down) | from_side (gripper comes horizontally) | any
- pre_contact.transport: optional {{clearance: normal|high, avoid: [bbox_2d, ...]}}
- contacting.topology: grasp (two pads) | push | press (fingertips) | keep (keep the grasp from the previous beat)
- contacting.physical: your estimate of the object: {{mass_g: [low, high], material: ceramic|glass|metal|plastic|\
wood|paper|fabric|rubber|food|unknown, friction: low|medium|high|unknown, fragility: rigid|moderate|fragile, \
contains_liquid: bool, offset_com: bool}}. An order of magnitude is enough; touch will refine it.
- contacting.tactile_goal: stable_hold | sliding_contact | stop_on_resistance
- post_contact.motion: place | push | pull | press | lift | release
- post_contact.target: for place: {{bbox_2d, relation: in|on|beside, region}}
- post_contact.entry: from_above | horizontal_forward | horizontal_backward | horizontal_left | horizontal_right | any
- post_contact.holding: keep_upright | axis_along_entry | any
- post_contact.direction / distance (small|medium|large): for push, pull, lift
- post_contact.terminate: seated | displacement_reached | resistance_rise | none
- postcondition: place->placed_in_region, push/pull->displaced, press->pressed, lift->holding, release->contact_released

Chunk: {{"schema_version": "{SCHEMA_VERSION}", "task_status": "in_progress" | "done", "beats": [...]}}.
Say "done" (with no beats) only when THIS image shows every goal of the task satisfied. A success in the history \
means that step worked; it does not mean the whole task is finished.

Example (put the mug in the microwave and close it; boxes are illustrative):
{{"schema_version":"{SCHEMA_VERSION}","task_status":"in_progress","beats":[\
{{"beat_id":0,"arm":"hand_a","intent":"put the mug into the microwave","pre_contact":{{"target_object":"white mug",\
"bbox_2d":[412,520,488,640],"contact_part":"side of the body","approach":"from_side"}},"contacting":{{"topology":\
"grasp","physical":{{"mass_g":[200,400],"material":"ceramic","friction":"medium","fragility":"moderate",\
"contains_liquid":false,"offset_com":false}},"tactile_goal":"stable_hold"}},"post_contact":{{"motion":"place",\
"target":{{"bbox_2d":[560,280,800,520],"relation":"in","region":"microwave interior"}},"entry":"horizontal_backward",\
"holding":"keep_upright","terminate":"seated"}},"postcondition":"placed_in_region"}},\
{{"beat_id":1,"arm":"hand_a","intent":"close the microwave door","pre_contact":{{"target_object":"microwave door",\
"bbox_2d":[540,260,860,560],"contact_part":"edge far from the hinge","approach":"from_side"}},"contacting":\
{{"topology":"push","physical":{{"mass_g":[300,1500],"material":"plastic","fragility":"rigid"}},"tactile_goal":\
"sliding_contact"}},"post_contact":{{"motion":"push","direction":"left","distance":"large","terminate":\
"resistance_rise"}},"postcondition":"displaced"}}]}}
"""

FAST_INSTRUCTION = "Mode: FAST. Output only the JSON chunk inside ```json ... ```, no other text."
SLOW_INSTRUCTION = ("Mode: SLOW. The last step failed, a check rejected the plan, or touch disagreed with your "
                    "estimate. First write a short <think>...</think>: what the events say went wrong, what in the "
                    "scene causes it, and what you change (contact part, approach, entry, holding, order or physical "
                    "estimate). Then output the JSON chunk inside ```json ... ```.")


def user_prompt(instruction: str, history: list[str], held_object: str | None, mode: str,
                robot: str = "single_arm") -> str:
    assert mode in ("fast", "slow")
    hist = "\n".join(f"  - {h}" for h in history) if history else "  (none yet)"
    arm = "single_arm (use arm hand_a only, no depends_on)" if robot == "single_arm" else \
        "dual_arm (hand_a and hand_b; use depends_on for cross-arm events)"
    return (f"Task: {instruction}\n"
            f"Robot: {arm}\n"
            f"Holding: {held_object or 'nothing'}\n"
            f"Verified events so far (latest last):\n{hist}\n"
            f"{FAST_INSTRUCTION if mode == 'fast' else SLOW_INSTRUCTION}")


def assistant_target(chunk: dict, mode: str, think: str = "") -> str:
    """Training target text; must match what parse_output accepts and what the brain is asked for."""
    js = json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
    if mode == "slow":
        return f"<think>\n{think.strip()}\n</think>\n```json\n{js}\n```"
    return f"```json\n{js}\n```"


def messages(image, instruction: str, history: list[str], held_object: str | None, mode: str,
             robot: str = "single_arm") -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": image},
                                     {"type": "text", "text": user_prompt(instruction, history, held_object, mode, robot)}]},
    ]

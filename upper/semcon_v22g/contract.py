"""Prompts shared by training and inference. No teacher API."""

import json

BRAIN = """You plan semantic Contact Beats for a single two-finger arm. Given a current view, task, held object and history, return JSON only {"task_status":"in_progress","beats":[...]} with up to five remaining beats. One uninterrupted pick-carry-place producing one effect is one beat. Plan prerequisites before the final goal. Reuse an existing grasp via keep, never grasp again while holding. After finish.hand=hold the next beat uses keep. When empty, use two_finger or fingertip. Each beat has arm (single), held_before (name or null), object, region, contact, stay_off and leave_behind (lists), motion {kind,destination,direction_hint}, finish {hand:open or hold}, expected_visual_state {object,relation,reference,released}, until. Describe objects and directions in words. No coordinates or force numbers. Return {"task_status":"done","beats":[]} only when all goals are evidenced, nothing is held and no findings remain."""


def brain_user(task, held, history, note=""):
    return json.dumps(
        dict(robot_config="single_arm", task=task, held_before=held, history=history or [], feedback=note),
        ensure_ascii=False,
    )

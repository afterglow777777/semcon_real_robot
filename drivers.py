"""THE HARDWARE API: the only file that talks to devices. Every body below is empty on purpose and is yours to write.

All numbers in SI units. "Base frame" = reBot base_link. "G" = gripper frame: origin between the pads, x closing (finger 1 is
the one on the +x side), y pad width, z from the palm to the object. Two threads may call arm, gripper and touch, but never
at the same time (the worker holds a lock), so no locking is needed here. A method that fails should raise.
"""
from __future__ import annotations

import numpy as np


class Arm:
    """reBot B601-RS."""

    def __init__(self, cfg):
        """Connect and enable the motors at the position they are in (no jump)."""
        raise NotImplementedError("Arm.__init__")

    def read_q(self) -> np.ndarray:
        """(6,) measured joint angles, rad, joint1..joint6, zero and sign as in the URDF / assets/rebot_kin.json.
        If the motor's own zero or sign differs, convert here."""
        raise NotImplementedError("Arm.read_q")

    def send_q(self, q: np.ndarray) -> None:
        """Position setpoint for the 6 joints, rad. Returns at once; called about every 50 ms with nearby setpoints, so
        interpolate to the motor rate. The arm must keep holding the last setpoint (gravity compensated) until the next."""
        raise NotImplementedError("Arm.send_q")

    def external_force(self) -> np.ndarray:
        """(3,) force the outside world exerts on the arm, N, base frame, expressed as a force at the TCP: from the motor
        torques minus gravity, friction and the weight of the hand. Forces on the fingers and the weight of a held object
        may be in it: the worker subtracts what the touch sensor feels. With no contact it must read about zero."""
        raise NotImplementedError("Arm.external_force")

    def close(self) -> None:
        """Called at the end of an episode, the arm at rest. Must not let the arm drop."""
        raise NotImplementedError("Arm.close")


class Gripper:
    """gripper_cheap, both fingers driven symmetrically."""

    def __init__(self, cfg):
        raise NotImplementedError("Gripper.__init__")

    def read_width(self) -> float:
        """Distance between the two pad faces, m (0.005 .. 0.090)."""
        raise NotImplementedError("Gripper.read_width")

    def send_half_gap(self, h: float) -> None:
        """Position setpoint of each finger, m from the centre, -0.012 .. 0.045. It may lie inside the object: each finger then
        presses with KP_FINGER * (actual half gap - h). Set the motor's stiffness to that KP_FINGER (config.py) and limit the
        force to 20 N per finger in the driver. Returns at once; holds the last setpoint."""
        raise NotImplementedError("Gripper.send_half_gap")

    def close(self) -> None:
        raise NotImplementedError("Gripper.close")


class Touch:
    """What the fingers feel."""

    def __init__(self, cfg):
        raise NotImplementedError("Touch.__init__")

    def tare(self) -> None:
        """Set the present reading to zero. Called once at the start, the hand open and touching nothing."""
        raise NotImplementedError("Touch.tare")

    def read(self) -> np.ndarray:
        """(3, 3) forces the world exerts on the fingers, N, in G. Rows: pad face of finger 1, pad face of finger 2, and
        everything on the fingers that is not a pad face (fingertip ends), summed.
        Squeezing something gives row 0 about [+F, 0, 0] and row 1 about [-F, 0, 0]. An object of weight W hanging in a hand
        that points down pulls the pads along +z of G (rows 0 + 1 sum to about [0, 0, +W])."""
        raise NotImplementedError("Touch.read")

    def close(self) -> None:
        raise NotImplementedError("Touch.close")


class Camera:
    """One RealSense: name "front" = D435i, "wrist" = D405. Stream sizes are in config.py."""

    def __init__(self, name: str, cfg):
        raise NotImplementedError("Camera.__init__")

    def intrinsics(self) -> np.ndarray:
        """(3, 3) pinhole matrix of the colour stream at its streaming size."""
        raise NotImplementedError("Camera.intrinsics")

    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """(rgb uint8 [H, W, 3] in R, G, B order; depth float32 [H, W] in metres ALIGNED TO COLOUR, 0 = no measurement).
        Must be a frame exposed after this call began: the arm has just stopped."""
        raise NotImplementedError("Camera.read_rgbd")

    def latest_rgb(self) -> np.ndarray:
        """The newest colour image, without waiting. Only for the review video (once per control step)."""
        raise NotImplementedError("Camera.latest_rgb")

    def close(self) -> None:
        raise NotImplementedError("Camera.close")

"""SemCon v1: brain-centric Contact Beat system (design doc "ConSpace 系统设计文档", 2026-12-12). Supersedes the ConSpace v4-v6 code under conspace/, which stays untouched.

Layout
  beat.py        Contact Beat (interface 1.0) schema, validation, parsing, field-consumer table, JSON value spans
  events.py      verified events and the history the brain sees
  physics.py     brain's physical-attribute estimate -> grip force plan, slip update, mismatch check
  prompts.py     the one prompt shared by inference, SFT and RL (fast and slow paths)
  brain.py       Qwen3-VL wrapper that turns (image, history) into a beat chunk
  simclient.py   sim worker client with a privilege guard (no simulator truth inside decisions)
  sim_worker.py     LIBERO worker: force-controlled gripper, tactile load, strict planning commands
  perception.py  RGB-D observation, SAM grounding of beat fields, depth-change checks
  constraints.py hard filters for TaskGeo candidates (approach, keep-clear, centre of mass)
  executor.py    executes one beat; never falls back to a rejected candidate or a failed plan
  verify.py      post-condition checks (tactile first, vision at beat boundaries)
  runner.py      episode loop: fast path, slow path, cheap lookahead, brain-declared termination
  oracle.py      hand-specified beat chunks for E1 (executor ceiling) and gold search skeletons
  reward.py      verified-outcome reward for RL, with the required ordering
  splits.py      dev / held-out / locked-test splits and leakage checks
  gate.py        contract gate (static privilege scan + required checks)
  human/         human-video label extraction pipeline and v0.4 -> SemCon v1 conversion
"""

__all__ = []

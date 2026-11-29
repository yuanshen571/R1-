# Task 008: black tabletop, dual-view policy

`docs/EXECUTOR_TASK_008.md` is the execution specification. This note records only what
changed in code so the new task is distinguishable from task 007 and from task 009.

## Profile

- New profile: `leftward_12cm_left_mount_rx_minus90_black_table_v1`
  (authorization `user_authorized_task008_black_table_collection_and_training`).
- Mount `xyz euler [-π/2, 0, -π/2]`, position `[0.075, 0, 0]`, common left home and all-open
  left hand are identical to task 007 and are re-checked for task 008.
- Cameras, sampling disk (radius 2 cm), bottle geometry and physics thresholds are unchanged.

## Table colour

- `scene.py` now reads `table.rgba` from the scene configuration; the default stays the
  historical brown `[0.42, 0.28, 0.17, 1]`, so task 007 output is byte-for-byte unchanged.
- `configs/task8_scene.yaml` sets `[0.03, 0.03, 0.03, 1]`. The value is written into the
  generated MJCF and re-checked from the compiled `MjModel.geom_rgba`, never trusted from YAML.
- `pipeline_checks.check_profile` accepts black only for task 008 and brown only for task 007,
  so a relabelled scene fails before preflight or training.

## Entry points

- `configs/task8_{scene,motion,collect,act}.yaml`, `scripts/task8.sh`
  (`preview|center|preflight|collect|approve|train|rollout`), `src/r1_handover/task8.py`.
- `scripts/preview_task8_scene.py` renders head, left wrist, external overview and hand
  closeup from the static home pose and records the compiled table colour.
- `check_training_profile` requires `cameras: [head, left_wrist]` for both aligned profiles;
  the ACT model, data loader and rollout keep the two-view paper-aligned behaviour unchanged.

## Seeds

- Collection `20261129`, training `20261129`, final rollout `20261130`.
- Preflight, batch, index, checkpoint and rollout all carry the task 008 profile, so task 007
  or task 009 artefacts cannot be mixed in.

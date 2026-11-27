# Third-party sources

Model versions and individual file hashes are pinned in `configs/models.lock.json`.

- Unitree R1 MJCF and meshes: https://github.com/unitreerobotics/unitree_mujoco/tree/main/unitree_robots/r1 . Upstream license is downloaded intact to `vendor/r1/LICENSE`.
- Linker Hand O6 left/right URDF and collision meshes: https://github.com/linker-bot/linkerhand-urdf/tree/main/O6 . Upstream license is downloaded intact to `vendor/o6/LICENSE` (Apache License 2.0 in the inspected source). Mimic ratios come directly from those URDFs.
- MuJoCo MJCF reference: https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html . Source robot geometry and physical model are converted/assembled at build time; generated absolute mesh paths are local and should be regenerated after moving the repository.
- uv project environment configuration: https://docs.astral.sh/uv/concepts/projects/config/ . All server runtime locations are scoped under `/home/yang/ACT` using explicit environment variables.
- R1 public camera and mechanical specifications: https://support.unitree.com/home/zh/R1_developer/about_R1 . These are public specifications, not calibration measurements of this particular robot.
- R1 video and calibration download service: https://support.unitree.com/home/zh/R1_developer/video_service . The calibration file was not obtained during preparation; preview cameras remain uncalibrated.

Upstream model content is downloaded by the user/executor, rather than copied into this repository. Preserve original licensing and attribution with model caches and derived distributions. No endorsement or validation of this assembled scene by either hardware manufacturer is implied.

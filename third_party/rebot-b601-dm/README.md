# reBot Arm B601-DM simulation model

Isaac Sim USD model of the Seeed Studio reBot Arm B601-DM (six revolute joints plus a parallel
gripper), used by `sim/rebot_workcell.py`. Open `ReBot_Arm_DM/ReBot_Arm_DM.usda`.

`payloads/geometries.usd` is stored with Git LFS. Install Git LFS before cloning, or run
`git lfs pull` afterwards; without it that file is a small text pointer and the model loads
without meshes.

## Source and licence

Converted from `Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf` in
[Seeed-Projects/reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) at commit
`cd0b0e89a842d8def393e5c5ac9d7dc6d960e76d`, licensed under the CERN Open Hardware Licence
Version 2 - Weakly Reciprocal (`ReBot_Arm_DM/LICENSE`). This model is a modified version of that
source.

## Modifications (5 December 2026)

- Converted with Isaac Sim 6.0.1's URDF importer: fixed base, Manipulator robot type, separate
  links kept (fixed joints not merged), self-collision off, convex-hull colliders.
- Joint drives: the URDF has no gains, so these are estimates sized to hold the arm against
  gravity within about 1.5 degrees, not values identified from the Damiao motors.
  Stiffness / damping per radian: joint1-3 600 / 30, joint4-6 100 / 3; fingers 2000 / 20 per
  metre. Force limits are the URDF's (27 Nm, 7 Nm, 8 N).
- `finger_right` follows `finger_left` through the importer's mimic joint (gearing -1). Its own
  drive is set to zero stiffness and damping in `payloads/Physics/physics.usda`; otherwise it
  fights the mimic and the gripper opens only part way. Command `finger_left` alone.

## Measured in Isaac Sim 6.0.1

- Fingers mirror within 0.001 mm; jaw gap is `finger_left - finger_right`, 0 mm closed to
  100 mm fully open.
- All joints at zero is the folded rest pose (upper arm lying back, forearm folded over it).
  Check that the physical arm's zero and joint directions match before sending it sim commands.

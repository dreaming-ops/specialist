# YAM + Specialist gripper (v2 internal-hex adapter) - URDF

Open `yam_specialist.urdf` from this folder: mesh paths are relative (`meshes/...`).

- Arm: dream_ik `yam.urdf` kinematics, limits and inertials; `setup_view` YAM meshes.
- `link6_to_specialist_adapter` (fixed): 10.5 mm back along link_6 z, turned 180 deg about the flange axis
  (camera body on top, approach tilted 20 deg down at joint6 = 0).
- `specialist_tcp`: centre of the finger pads. x = jaw, +y = camera side, z = approach.
  In link_6: xyz (0, 0.0277, 0.1385) m, rpy (0.349066, 0, 0). Stock YAM TCP is (0, 0, 0.1347) m.
- End-effector mass 0.45 kg (assumed, not weighed).
- `tcp.json`: the same numbers in machine-readable form.

Status: CAD-derived. Not yet confirmed on hardware: adapter seating depth (+-1 mm), the 180 deg mounting, mass.
Specialist handheld datasets put their tool point 26.4 mm ahead of `specialist_tcp` along z (approach).

Fingers: revolute `specialist_left_finger` (actuated) and `specialist_right_finger` (mimic, multiplier 1), hinges from
the official specialist_actuated URDF; positive angle opens. Dataset grip (0 closed .. 1 open) -> angle
0.47 * grip - 0.12 rad (-0.12 closed, 0.35 fully open). The adapter project's meshes are a mirror image of the official
ones: our left_* parts are the official right finger.

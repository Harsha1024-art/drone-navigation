# Vehicle models

`src/drone_nav/vehicle.py` holds two models; choose one with `MujocoPilot(vehicle=...)`.

**`point_force` (default)** is the original 1 kg body pushed directly by a velocity controller. It can accelerate in any direction without tilting. It stays the default so earlier results remain reproducible.

**`quadrotor`** adds thrust along the body axis only, so the vehicle must tilt to accelerate (30 degree limit); attitude control; four rotors with a mixer, a thrust-to-weight limit of 2 and a 40 ms response lag; and linear drag. It hovers and tracks 1 m/s in `tests/test_units.py`.

It does not represent blade aerodynamics, ground effect, wind, battery sag, sensor or state-estimation error, or structural flexibility. Its constants are plausible choices for a 1 kg airframe and were not measured on any vehicle. LiDAR rays stay world-aligned, as if gimballed, and collision uses the same 0.20 m sphere. Control runs at 100 Hz, slower than a real attitude loop. It is a sensitivity check, not evidence of flight readiness.

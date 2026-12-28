# Classical planner pilot

A*, RRT, and RRT* ran against the same seeded static snapshots of both moving obstacles for each matched seed (1, 7, 19). Every route passed the same dense segment collision check. The dynamic obstacle is frozen at its seed's initial pose for this planner-only pilot; closed-loop obstacle tracking and replanning are not part of these results.

| Planner | Valid routes | Mean path (m) | Approx. mean planning time (s) |
|---|---:|---:|---:|
| A* | 3/3 | 10.953 | 0.365
| RRT | 3/3 | 13.064 | 0.004
| RRT* | 3/3 | 11.673 | 8.773

Raw rows: `results/classical_pilot.csv`. These are a small implementation pilot, not a general performance ranking.

# Perception and safety

## Two separate sensing paths

**Geometry-ID path (default, privileged).** LiDAR returns are labeled with MuJoCo geometry IDs. `SensorAssociator` in `perception.py` also matches camera masks to LiDAR by ID. No real sensor provides this.

**ID-free path** (`camera.py`, enabled with `MujocoPilot(perception={...})`). It never reads mover positions, segmentation renders or LiDAR IDs.

| Taken from the sensors | Still assumed |
|---|---|
| Which RGB pixels have an obstacle's hue | Each obstacle's paint hue, unique in the scene |
| The outline of those pixels, giving direction and apparent size | Each obstacle's true radius, which turns size into range |
| Unlabeled LiDAR ranges | A map of the pillars, walls and floor, used to remove static returns |
| | Camera intrinsics and the exact camera pose from the simulator |

The localizer fits the cone tangent to a sphere, rejects outline points from occluders with RANSAC, and refuses outlines covering too little of the circle. Detections and LiDAR clusters join the nearest predicted Kalman track within 0.9 m; tracks expire after 1 s unseen.

This is color-based localization in a simulator, not a trained detector, and says nothing about real images. Results, including noise, dimming, occlusion and dropped detections, are in `docs/v2_results.md`.

## Safety layer

The avoidance push uses raw LiDAR ranges under 0.8 m. The hold gate stops the vehicle when a track is predicted to come within 0.65 m of its position 0.7 s ahead. Holding still does not avoid an obstacle that is moving towards the vehicle, and contacts still occur.

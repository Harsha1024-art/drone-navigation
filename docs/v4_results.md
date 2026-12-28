# Fourth-round results: why flights stalled (28 December 2026)

New macOS reconstruction results, never results of the unavailable Windows project. The choice rule and confirmation test were written down in `docs/v4_plan.md` before courses 301-400 were flown. Each CSV has a `_metadata.json` with its command, settings and code hashes.

## Cause

**The avoidance layer, not the planners, caused most of the timeouts.** It pushes the vehicle away from anything within 0.8 m, with more weight (0.85) than the route's forward pull (0.45). The planners accept routes with 0.65 m of clearance. In a gap under about 1.6 m wide, the pushes from both sides can cancel the forward pull and the vehicle stops for good.

- Of the 46 replanned planner flights that timed out in the third round, 35 ended with their two nearest static surfaces both 0.75-0.83 m away (`results/v4_stop_points.csv`). The pairs were two pillars, or a pillar and a wall.
- This also explains why replanning did not help there: planners kept proposing routes through gaps the avoidance layer refuses.

Changing one thing at a time on the five courses that defeated every replanned planner (14, 28, 41, 45, 84) and the two that defeated three of four (18, 88), four planners each, RRT* at 1,000 iterations (`results/v4_diagnosis.csv`):

| Change | Clean of 28 | Contact runs |
|---|---:|---:|
| As benchmarked | 2 | 1 |
| No moving obstacles | 4 | 0 |
| No hold gate | 3 | 0 |
| Twice the time limit | 10 | 2 |
| Planning margin 0.85 m | 7 | 1 |
| Static push from 0.65 m | 20 | 0 |
| Static push from 0.5 m | 24 | 1 |
| Slide past instead of pushing back | 23 | 2 |

These courses had already been seen, so this table finds the cause but does not prove a fix.

## Choosing a fix

Development courses 3001-3060, four planners (`results/v4_avoidance_dev.csv`): original 221/240 clean, static push from 0.65 m 234, from 0.5 m 237, slide 235. Contact runs were 0, 1, 1 and 3. Pushing from 0.5 m for static obstacles was chosen; `docs/v4_plan.md` records a tie the rule did not cover. The push from moving obstacles stays at 0.8 m.

## Confirmation on unused courses

Courses 301-400, benchmark settings (`results/v4_avoidance_test.csv`):

| Method | Original push | Static push from 0.5 m | Gained / lost | Exact paired p | Contact runs |
|---|---:|---:|---:|---:|---:|
| A* | 91 | 97 | 7 / 1 | 0.070 | 0 / 0 |
| RRT | 93 | 99 | 6 / 0 | 0.031 | 1 / 1 |
| RRT* | 92 | 100 | 8 / 0 | 0.008 | 0 / 0 |
| PPO-guided RRT* | 93 | 97 | 5 / 1 | 0.22 | 1 / 1 |
| DQN | 15 | 22 | 12 / 5 | 0.14 | 2 / 3 |
| PPO | 53 | 79 | 27 / 1 | <0.001 | 2 / 3 |

- **Primary outcome:** averaged over the four planners, clean reaches rose from 92.3% to 98.3%, up 6.0 points (95% interval 3.0 to 9.5). The change is supported.
- **Safety:** runs with contact were 2 of 400 before and after (difference 0.0 points, interval -0.75 to 0.75). A small increase cannot be ruled out.
- Planner-by-planner p values are secondary and uncorrected.
- PPO gained most. The policies were not retrained, so much of its earlier shortfall came from the avoidance layer.
- The planners still cannot be ranked: they score 97 to 100.

## Effect on earlier results

- Earlier tables stand as measured, with the original push. It remains the default, so all 90 first-round rows still reproduce. Use `static_avoid_radius=.5` for new work.
- Courses 301-400 were somewhat easier than 1-100 for the original setup (planners 91-93 against 85-90), so do not compare scores across the two sets.
- The PPO guidance planning test does not involve the avoidance layer and is unaffected. The guided flights used the original push and were not repeated.

## Limits

- The new setting tells pillars and walls from moving obstacles using simulator geometry IDs, which a real sensor does not provide. "Slide" needs no IDs and did nearly as well in development, with more contact runs (3 against 1 of 240), but was not confirmed.
- Not tested with the quadrotor, the ID-free sensing path or the original arena.

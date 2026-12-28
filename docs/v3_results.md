# Third-round results: varied courses (28 December 2026)

New macOS reconstruction results, never results of the unavailable Windows project. The plan in `docs/v3_plan.md` was written before any benchmark course was run. Each CSV has a `_metadata.json` with its command, settings and code hashes; intervals and tests are in `results/v3_statistics.json`.

Each course has its own start, goal, 9-14 pillars and 4-7 movers. "Clean" means reaching the goal with zero contact steps within 2,000 control steps.

## Does PPO guidance help RRT*?

**By the planned test, yes, but only at the smallest search budget and only per iteration. It gave no measurable benefit in flight, and it loses once its computing time is counted.**

Routes found out of 900 searches (300 courses, 3 planner seeds, movers frozen at their starting positions):

| Guidance | 100 iterations (primary) | 200 | 400 |
|---|---:|---:|---:|
| None (plain RRT*) | 407 | 674 | 835 |
| Random directions | 242 | 613 | 814 |
| Hand-written goal rule | 385 | 670 | 821 |
| PPO trained on the original arena | 218 | 514 | 772 |
| **PPO trained on varied courses** | **445** | **681** | **829** |

PPO (varied courses) minus each control, in percentage points, with 95% intervals from resampling whole courses:

| Compared with | 100 iterations (primary) | 200 | 400 |
|---|---:|---:|---:|
| None | +4.2 (0.3 to 8.2) | +0.8 (-2.7 to 4.2) | -0.7 (-2.6 to 1.2) |
| Random directions | +22.6 (18.6 to 26.5) | +7.6 (4.2 to 11.0) | +1.7 (-0.3 to 3.8) |
| Goal rule | +6.7 (3.3 to 10.1) | +1.2 (-1.6 to 3.9) | +0.9 (-0.9 to 2.7) |

- All three primary intervals exclude zero, so the planned criterion is met. The margin over no guidance is thin.
- **Route length:** on searches every arm solved at 400 iterations, PPO routes were 0.84 m shorter than unguided ones (interval 0.64 to 1.06) but no different from the goal rule's (0.01 m longer, -0.10 to 0.14). Pointing the search at the goal explains the shorter routes; the learned policy is not needed for it.
- **Computing time (not in the plan):** alone on the M4, 100 PPO-guided iterations take 0.013 s, while 200 unguided ones take 0.009 s. In less time, plain RRT* finds 25 points more routes (21 to 30).
- One PPO checkpoint was tested. The result may differ for another training seed.

### In flight

100 courses, replanning every second, 150 iterations per search:

| Guidance | Clean | Contact runs | Contact steps | Failed replans | Exact paired p against PPO |
|---|---:|---:|---:|---:|---:|
| None | 81 | 2 | 335 | 55 | 0.34 |
| Random directions | 71 | 2 | 153 | 98 | 0.21 |
| Goal rule | 75 | 6 | 458 | 54 | 0.77 |
| PPO, varied courses | 77 | 1 | 7 | 39 | |

No comparison shows a benefit from PPO. With 100 courses, a difference of a few points in either direction cannot be ruled out.

## All six methods

100 courses, usual search budgets (A* 0.5 m grid, RRT 2,500, RRT* 3,500, hybrid 1,200 iterations), 0.65 m margin:

| Method | Fixed route | Replanned every 1 s | Contact runs, fixed / replanned | Exact paired p |
|---|---:|---:|---:|---:|
| A* | 86 | 87 | 1 / 0 | 1.00 |
| RRT | 85 | 89 | 3 / 1 | 0.39 |
| RRT* | 90 | 85 | 1 / 1 | 0.18 |
| PPO-guided RRT* | 88 | 90 | 3 / 2 | 0.69 |

| Method | Policy from the original arena | Policy from varied courses | Contact runs |
|---|---:|---:|---:|
| DQN | 0 | 10 | 2 / 3 |
| PPO | 0 | 50 | 1 / 1 |

- **Replanning did not measurably help here.** The second round's gain came from combining it with the wider margin; both columns above already use the wider margin.
- **The planners cannot be ranked.** The replanned hybrid does not differ measurably from A* (p=0.51), RRT (p=1.00) or RRT* (p=0.27).
- **The second-round policies did not transfer at all.** Their 60/60 was specific to one arena and goal.
- Most failures are timeouts, not contacts. Five courses (14, 28, 41, 45, 84) defeated all four replanned planners; the cause was found later and is in `docs/v4_results.md`. Every planner contact was with a moving obstacle.
- The tested PPO scored 23/30 on validation and 50/100 here. It was picked as the best of three seeds on 30 courses, so its validation score was expected to be optimistic.
- DQN had 400,000 training decisions and PPO 2.4 million, so this is not a fair DQN-PPO comparison.

## Training

Best validation clean reach on courses 2001-2030:

| Run | Seeds | Clean of 30 |
|---|---|---|
| DQN, 400,000 decisions (`v3`) | 61, 62, 63 | 8, 8, **11** |
| PPO, 400,000 decisions (`v3`) | 61, 62, 63 | 4, 8, 8 |
| PPO, 2.4 million decisions with curriculum (`v3b`) | 71, 72, 73 | 20, **23**, 21 |

Bold marks the selected checkpoints. For reference, flying straight at the goal with the safety layer on scored 18/30 and the goal rule 15/30.

## Choosing the course difficulty and margin

A first, easier course design (5-9 pillars, 2-4 movers) was dropped because development scores were near the ceiling (`results/v3_dev_margin_first_easier_courses.csv`). On the final design, clean reaches of 40 development courses at margins 0.24, 0.45 and 0.65 m were A* 28/34/39, RRT 24/34/38 and RRT* 29/31/37 (`results/v3_dev_margin.csv`), so 0.65 m was kept.

## Limits

- Courses must have a static grid route at a 0.5 m margin, which slightly favors A*.
- Planners read true mover positions. Movers pass through pillars and each other.
- Simulated time pauses during a search, so slower searches are not penalized in flight scores.
- Main vehicle model only; the quadrotor and camera were not run on these courses.

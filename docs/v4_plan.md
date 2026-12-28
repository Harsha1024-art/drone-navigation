# Fourth-round test plan

Written 28 December 2026, after diagnosing the failed courses (`results/v4_diagnosis.csv`, already-used courses) and before running any development comparison or any of courses 301-400.

**Diagnosis so far.** On courses 14, 18, 28, 41, 45, 84 and 88, most planner runs end at a standstill between pillars or between a pillar and a wall. The avoidance layer pushes away from anything within 0.8 m, harder than the route pulls forward. A gap can be wide enough to plan through (0.65 m margin) and still stop the vehicle. Removing the movers or the hold gate does not help; weakening the push from static obstacles does.

**Candidates.** (a) static obstacles push only from 0.65 m, (b) from 0.5 m, (c) "slide": drop the part of the push that opposes the heading unless something is within 0.4 m. Movers keep the 0.8 m push in (a) and (b), which needs to know which returns come from movers; (c) does not.

**Choosing.** Development courses 3001-3060, four replanned planners, RRT* at 1,000 iterations. Take the candidate with the most clean reaches. If others are within 5 of 240, take the one with the fewest contact runs, then the one needing no labels.

**Confirming.** Courses 301-400, never used before, with the benchmark settings of `docs/v3_plan.md` (RRT* at 3,500 iterations). Original push against the chosen candidate only.

- Primary: clean reaches averaged over the four planners, with a 95% bootstrap interval over whole courses. The change is supported if the interval excludes zero in its favor.
- Safety: runs with contact, pooled over planners, with the same kind of interval. An increase is reported next to the primary result whatever its size.
- Secondary: each planner alone (exact McNemar), and DQN and PPO with the new avoidance, not retrained.

## Choice, recorded before the confirmation run

Development clean reaches of 240 and contact runs: original 221 and 0, (a) 234 and 1, (b) 237 and 1, (c) 235 and 3. All three candidates fall within 5 of the best, and (a) and (b) tie on contact runs and both need labels. The rule did not cover that tie, so (b), with more clean reaches, was taken: static obstacles push from 0.5 m.

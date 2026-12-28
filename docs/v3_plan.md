# Third-round test plan

Written 28 December 2026 after development runs and before any benchmark course (1-300) was run.

**Question.** Does PPO guidance help RRT* on courses with varied starts, goals, pillar layouts and obstacle counts?

**Courses.** `layout.make_layout(seed)`: 9-14 pillars, 4-7 movers, start and goal at least 6 m apart, straight line blocked. A grid search must find a static route at a 0.5 m margin, which slightly favors A*. An easier version (5-9 pillars, 2-4 movers) was dropped because development scores were near the ceiling.

| Seeds | Use |
|---|---|
| 1-300 | Benchmark (flights use 1-100) |
| 2001-2030 | Checkpoint selection |
| 3001-3040 | Development |
| 10000-99999 | Training |

**Fixed settings.** Margin 0.65 m, replanning every 1 s, 2,000-step limit. The PPO checkpoint is retrained on varied courses and chosen by validation score only.

**Primary outcome.** Routes found by RRT* with 100 iterations, 300 courses with 3 planner seeds each, movers frozen at their starting positions. PPO guidance is compared with (a) no guidance, (b) random directions, and (c) a hand-written rule that prefers directions pointing at the goal. Differences use a 95% bootstrap interval that resamples whole courses.

**Reading it.** Guidance counts as helpful only if the intervals against (a) and (b) both exclude zero in its favor. The learned policy adds something beyond a simple rule only if it also beats (c).

**Secondary outcomes.** Routes found at 200 and 400 iterations; route length at 400 on courses every arm solved; search time; clean reaches in flight at 150 iterations with replanning; and all six methods in flight at their usual budgets, with fixed and replanned routes.

## Changes made before any benchmark course was run

- The first varied-course policies (tag `v3`, 400,000 decisions) reached only 27-37% of validation courses, below flying straight at the goal (60%). A guidance test with them would have said little about PPO, so PPO was retrained (tag `v3b`) with parallel rollouts, 2.4 million decisions, a sparse-to-dense curriculum and 128-unit layers. The outcomes and reading rules above did not change.
- DQN was not given the longer training. DQN and PPO are therefore not compared at equal training effort in this round.

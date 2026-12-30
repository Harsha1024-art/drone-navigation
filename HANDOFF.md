# Handoff

Work in this folder with its `.venv` (Python 3.12, MuJoCo 3.17, Apple silicon). Start with `docs/faculty_requirements.md` for what is finished and `docs/v5_results.md` for the numbers.

## Start the application

Double-click `launch_app.command`, or run:

```bash
./launch_app.command
```

It creates the Python environment if needed and opens the console in the browser. Details: `docs/application_guide.md`.

## Check that everything works

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover tests
```

36 tests, about 45 seconds. They include a rerun of all 90 first-round benchmark rows and three final-round flights, which must match exactly.

Seven of them, in `tests/test_graphics.py`, draw camera pictures and need a logged-in macOS desktop session. A sandboxed assistant such as Codex, or a remote shell, cannot reach the desktop (`invalid CoreGraphics connection`). There the same command runs the other 29, says that the seven were not checked and ends with `OK (skipped=1)`. That is not a full pass. From Terminal, this runs the seven and fails if graphics are missing:

```bash
DRONE_REQUIRE_GRAPHICS=1 PYTHONPATH=src .venv/bin/python -m unittest discover tests -p test_graphics.py
```

## Reproduce the final round

| Output | Command (prefix `.venv/bin/python`) | Time on an M4 |
|---|---|---|
| `data/missions/` | `scripts/make_missions.py` (already saved; do not overwrite) | minutes |
| `models/*_v5*` | `docs/v5_training.md` | about 90 minutes |
| `results/v5_t*.csv` | `scripts/run_final.py` (skips finished flights) | about 2 h 50 min |
| `results/v5_statistics.json`, `results/v5_summary.json`, `docs/v5_tables.md` | `scripts/analyze_v5.py` | under a minute |
| `results/figures/v5_*.png` | `scripts/make_v5_figures.py` | seconds |
| Final video | `docs/final_video.md` | about 10 minutes |

`run_final.py` refuses to start if the code, models, missions or plan differ from the last commit. To repeat it without touching the evidence, work in a copy of the project and move the `v5_t*` files out of `results/` there.

## Things to know

- Tag `v5-plan` is the exact code, models, missions and test plan, committed before any test flight. Tag `round4-baseline` is the last state of the previous round.
- After the final round only `src/drone_nav/operator_app.py` changed (the Stop button, 30 December). It is not used by any test flight.
- Changing anything else in `src/drone_nav/`, `models/*_v5*` or `data/missions/` makes the results describe different code. Start a new round with new names instead.
- The Kollwitz missions and arena seeds 501-600 have now been flown. Use new ones for any further confirmatory test.
- Planning times are valid only from test T10, which flew one mission at a time.
- MuJoCo renderers must be closed before new ones are made in the same process.
- The original Windows project is unavailable, and the AirSim study's files were never supplied. Neither contributes a number here.
- Rounds 1 to 4: `docs/rounds_1_to_4_report.md` and `docs/rounds_1_to_4_reproduce.md`.

## Deliverables

| | |
|---|---|
| Application | `launch_app.command`, `docs/application_guide.md`, clean start in `docs/clean_start.md` |
| Final video | `results/final_video.mp4`, how it was made in `docs/final_video.md` |
| Plain flight footage | `results/drone_flights_by_method.mp4` (one flight per method) and `results/drone_flights.mp4`; not in Git or the 29 December backup |
| Report | `CAPSTONE_REPORT.md` |
| Research paper | [Claude Doc](https://claude.ai/artifact/L7V42bF5Twkyd8CA7hwQ2s), private to Sai; copy of 29 December in `docs/research_paper.md` |
| Slides | [Claude Slides deck](https://claude.ai/artifact/RY36kDQ1C33wyLNiBZKPYf), private to Sai; source of 29 December in `docs/slides/` |
| Backup | `backups/project_final_20261229.tar.gz` with its `.sha256`; contains everything except the Python environment, logs and older backups |
| Viva questions | `docs/viva_questions.md` |

The research paper still needs author names, a venue's format and the supervisor's review.

# Final video

`results/final_video.mp4`. Every flight in it is a recording of the application running live in a browser, started from a fresh copy of the project. Nothing in the flights was edited; parts are shortened, and any speed-up is written on screen.

Rebuild it on macOS, with the application running, Node.js and Google Chrome installed, and a folder of the `playwright-core` package:

```bash
sh scripts/record_final_video.sh PLAYWRIGHT_CORE_DIR http://127.0.0.1:8765
```

```bash
.venv/bin/python scripts/make_final_video.py scripts/final_video_storyboard.json results/NEW.mp4
```

Numbers on the cards are read from `results/v5_statistics.json`.

## Plain flight footage

`results/drone_flights.mp4` shows only the drone flying, with no cards, captions or panels. It holds four test missions, uncut and in real time: A* on busy missions 9 and 12, RRT* on busy mission 2, and the hybrid on arena course 586. All four were chosen because they finished without contact and passed close to moving objects, so they do not show the failure rate. Each flight ended exactly like its saved test row. The green goal markers are drawn for the viewer only.

```bash
.venv/bin/python scripts/make_drone_video.py results/NEW.mp4
```

The file is kept out of Git because of its size (96 MB).

### One flight per method

`results/drone_flights_by_method.mp4` shows all seven methods on the same mission, busy mission 9, each after a card with its name. Whole flights at 2x speed, 3 min 26 s, also kept out of Git. The mission was chosen because every method completed it without contact, so it does not show how often each one fails: over the 250 test missions APF, DQN and PPO failed far more often than the planners. Every flight ended exactly like its saved test row.

```bash
.venv/bin/python scripts/make_methods_video.py results/NEW.mp4
```

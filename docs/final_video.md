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

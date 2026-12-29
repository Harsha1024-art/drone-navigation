# Clean-start test

29 December 2026, on the project's own Mac (Apple M4, macOS). A fresh copy was made with `git clone` into an empty folder, so nothing outside version control was available to it.

| Step | Result |
|---|---|
| `./launch_app.command 8771` in the new folder | created its own Python environment, installed the locked packages and answered in 15 seconds (packages may have come from the local pip cache) |
| Flights launched from the browser | see below; every one gave the same outcome, contact count and time as the saved test row |

| Flight in the fresh copy | Outcome | Contacts | Time |
|---|---|---|---|
| A*, busy mission 2 | completed | 0 | 32.92 s |
| A*, busy mission 2, safety check off | completed with contact (a failure) | 2 | 34.29 s |
| A*, busy mission 14 | ground crash | 2 | 53.09 s |
| A*, neighbourhood mission 45, 3.3 kJ battery | landed early | 0 | 10.89 s |
| PPO, neighbourhood mission 17 | completed | 0 | 46.63 s |
| PPO-guided RRT*, arena 501 | completed | 0 | 9.69 s |

One more flight has no saved test row: A* on neighbourhood mission 2 with the 2 kJ "critical" battery. The drone sped up to save energy but ran out in the air after 19.6 s, and the application reported a failure. Early landing is not guaranteed when the battery is almost empty.

This shows that the project starts and repeats its results from version control alone on this Mac. It has not been tried on a second computer.

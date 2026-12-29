# Operator application

A browser console for the simulated drone. It runs the same flight code, trained models and saved missions as the final evaluation, live. It is not connected to a real drone.

## Start

Double-click `launch_app.command`, or run:

```bash
sh launch_app.command
```

It opens http://127.0.0.1:8765. On the first start it creates the Python environment (Python 3.12, internet needed once). It listens on this computer only. Another port: `sh launch_app.command 9000`.

## Use

1. Choose a navigation method, environment, mission number, drone model, conditions and battery, then press **Launch**.
2. Watch the chase view, the onboard camera with its detections, and the map. The map shows what the drone knows: LiDAR hits, estimated moving objects with their predicted path, and the planned route. True object positions are drawn only if you tick the box, and are never given to the drone.
3. **Stop and land** ends a mission early.
4. **Test results** shows the final evaluation. **Flight log** lists the flights flown here (`logs/app_flights.jsonl`).

## How failures are shown

| Message | Meaning |
|---|---|
| Green | every goal reached, no contact |
| Amber: landed early | the battery could not cover the rest, or the operator stopped it. Not a completed mission |
| Red | contact, timeout, ground crash, empty battery, or a simulator error |

A flight that touches anything is marked failed from that moment, even if it goes on to reach every goal. If the simulator stops answering, the page says so.

To see a failure on purpose, choose *Safety check off* in the busy neighbourhood, or *Critical battery*.

## JSON API

`GET /api/options`, `POST /api/missions`, `GET /api/state`, `POST /api/stop`, `POST /api/rate`, `GET /api/map`, `GET /api/results`, `GET /api/history`. Example:

```bash
curl -X POST http://127.0.0.1:8765/api/missions -d '{"method":"A*","environment":"arena","seed":501,"rate":4}'
```

Requests from other websites are refused.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m unittest tests.test_app
```

# Machine Learning-Driven Smart Waste Segregation and Recycling Management System

Student prototype built around a Raspberry Pi that photographs one waste item, classifies it across 3 averaged frames, moves it into the matching bin with servos, logs events and bin fill levels to a FastAPI/SQLite backend, and visualizes activity on a Streamlit dashboard.

> **Scope note:** Sanitary waste is **not** handled by the camera and must be disposed of separately.

## Project Structure

```text
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── config/
│   └── settings.yaml        # single source of truth for classes, bins, threshold, pins, paths, URLs
├── data/                    # datasets & local DBs (not committed)
│   ├── raw/
│   └── processed/
├── ml/
│   ├── prepare_data.py      # validate, deduplicate (SHA-256 + dHash), group-aware split
│   ├── train.py             # train Ultralytics YOLO26n-cls on train/val splits
│   ├── evaluate.py          # metrics, threshold simulation, confusion matrix PNG
│   └── export.py            # export best.pt to NCNN for Raspberry Pi
├── models/                  # exported weights (not committed)
├── edge/
│   ├── config.py            # YAML loader and validation
│   ├── decision.py          # pure logic: frame averaging, threshold/bin lookup, fill level
│   ├── camera.py            # Picamera2, OpenCV, and SimulatedCamera
│   ├── classifier.py        # Ultralytics NCNN/PT and SimulatedClassifier
│   ├── sensors.py           # GPIO IR presence + HC-SR04 and simulated sensors
│   ├── actuators.py         # GPIO servos (with homing) and SimulatedActuator
│   ├── uploader.py          # SQLite offline retry queue + HTTP uploader
│   └── main.py              # sorting loop CLI (`--simulate` supported)
├── backend/
│   ├── database.py          # SQLAlchemy engine, session factory, bin seeding
│   ├── models.py            # SortingEvent, BinStatus, BinLevelReading
│   ├── schemas.py           # Pydantic v2 schemas
│   └── app.py               # FastAPI endpoints
├── dashboard/
│   └── app.py               # Streamlit dashboard + correction workflow
├── tests/
│   ├── test_decision.py
│   ├── test_api.py
│   ├── test_edge_sim.py
│   └── test_prepare_data.py
└── docs/
    └── wiring.md            # BCM pin table, ASCII wiring diagram, safety rules
```

## Quickstart (Laptop Simulation)

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Run the backend, simulated edge loop, and dashboard in three terminals:

```bash
# Terminal 1: FastAPI backend
uvicorn backend.app:app --reload

# Terminal 2: Edge sorting loop in simulation mode (no Pi hardware needed)
python -m edge.main --simulate --max-items 10

# Terminal 3: Streamlit dashboard
streamlit run dashboard/app.py
```

## ML Pipeline

1. Place raw images under `data/raw/<class_name>/` using the classes in `config/settings.yaml`:
   `organic`, `paper`, `cardboard`, `plastic`, `metal`, `glass`, `special_care`, `other`.
   To prevent data leakage across splits, group multiple shots of the same object either in
   subdirectories (`<class>/<object_id>/img.jpg`) or with shared filename prefixes (`bottle01_1.jpg`, `bottle01_2.jpg`).
2. Prepare, train, evaluate, and export:

```bash
python ml/prepare_data.py
python ml/train.py
python ml/evaluate.py --split test
python ml/export.py
```

## REST API Endpoints

- `GET /health` — liveness check
- `POST /events` — log a sorting event
- `GET /events` — list events (supports `limit`, `offset`, `bin`, `predicted_class`, `rejected_only`, `corrected_only`)
- `GET /events/{id}` — retrieve a single event
- `POST /events/{id}/correction` — record a human label correction (derives `corrected_bin` from `config/settings.yaml`)
- `GET /bins` — list bins and latest fill levels
- `POST /bins/{id}/level` — update fill level from `distance_cm` or `fill_level_pct`
- `GET /stats` — aggregate sorting counts, reject rate, average confidence, corrections, daily counts, and bin status

## Hardware Safety & Raspberry Pi Deployment

See [docs/wiring.md](docs/wiring.md) for the full BCM pin table, schematic, and safety checklist:

- Servos **must** use a separate 5 V supply sharing a common ground with the Raspberry Pi.
- Every HC-SR04 `ECHO` pin **must** pass through a 1 kΩ / 2 kΩ voltage divider before the 3.3 V Pi GPIO.
- Servos are homed on startup, after each drop, on error, and on shutdown.
- Create the Pi venv with `--system-site-packages` so `picamera2` remains importable:
  ```bash
  python3 -m venv --system-site-packages .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  pip install gpiozero RPi.GPIO ncnn
  python -m edge.main
  ```

## Testing & Linting

```bash
pytest
ruff check .
```

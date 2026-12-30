# CLAUDE.md

## Project
Machine Learning-Driven Smart Waste Segregation and Recycling Management System.
A Raspberry Pi photographs one waste item, classifies it, moves it into a bin with servos,
logs the event to an API and shows statistics on a dashboard. Student prototype.

Status: core codebase scaffolded and ready for dependency installation, dataset collection,
training, and hardware deployment. Pure-logic edge and ML smoke checks passed with stdlib/numpy/Pillow;
full `pytest` and `ruff` runs require installing `requirements.txt` first.

## Stack
- Python 3.11+
- Ultralytics YOLO26n-cls (training), NCNN (inference on Pi)
- OpenCV, Picamera2
- FastAPI, SQLite, SQLAlchemy
- Streamlit dashboard
- pytest, ruff

## Structure
```
smart-waste/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── config/
│   └── settings.yaml        # threshold, class-to-bin map, GPIO pins, API URL, paths, ML params
├── data/                    # not committed
│   ├── raw/
│   └── processed/{train,val,test}/<class>/
├── ml/
│   ├── __init__.py
│   ├── prepare_data.py      # clean, deduplicate (SHA-256 + dHash), group-aware split
│   ├── train.py
│   ├── evaluate.py          # metrics, confusion matrix
│   └── export.py            # to NCNN
├── models/                  # exported weights, not committed
├── edge/
│   ├── __init__.py
│   ├── config.py            # YAML loader & validation
│   ├── main.py              # sorting loop
│   ├── camera.py
│   ├── classifier.py
│   ├── decision.py          # pure logic: frame avg, threshold, bin lookup, fill level
│   ├── sensors.py
│   ├── actuators.py
│   └── uploader.py          # offline SQLite queue and retry
├── backend/
│   ├── __init__.py
│   ├── app.py
│   ├── database.py
│   ├── models.py
│   └── schemas.py
├── dashboard/
│   └── app.py
├── tests/
│   ├── __init__.py
│   ├── test_decision.py
│   ├── test_api.py
│   ├── test_edge_sim.py
│   └── test_prepare_data.py
└── docs/
    └── wiring.md            # wiring diagram, pin table, safety guide
```

## Commands
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python ml/prepare_data.py
python ml/train.py
python ml/evaluate.py
python ml/export.py

uvicorn backend.app:app --reload
streamlit run dashboard/app.py
python -m edge.main --simulate     # no hardware needed
python -m edge.main                # on the Pi

pytest
ruff check .
```

On the Pi, create the venv with `--system-site-packages` so Picamera2 is importable.

## Domain rules
- Classes: organic, paper, cardboard, plastic, metal, glass, special_care, other.
- Bins: wet, dry, special_care, reject.
- Class-to-bin mapping lives only in `config/settings.yaml`.
- Confidence below the threshold (default 0.70) goes to reject.
- Average probabilities over 3 frames per item.
- Sanitary waste is not handled by the camera.

## API
- `GET /health`
- `POST /events`, `GET /events`, `GET /events/{id}`
- `POST /events/{id}/correction`
- `GET /bins`, `POST /bins/{id}/level`
- `GET /stats`

## Conventions
- Type hints and short docstrings on public functions.
- No magic numbers: pins, thresholds and paths come from config.
- Hardware access only in `camera.py`, `sensors.py` and `actuators.py`, each with a
  simulated version so tests run on a laptop.
- Use `logging`, not `print`.
- Sorting must keep working when the API is down.

## Safety
- Servos use a separate 5 V supply with common ground.
- HC-SR04 echo needs a voltage divider before the Pi GPIO.
- Return servos to home position on startup, error and shutdown.

## Testing and data
- Add tests for any change to `decision.py`, the API or fill-level calculation.
- Never tune on the test set. Keep photos of one object in a single split.
- Report only metrics produced by `evaluate.py`; never invent results.
- Do not commit datasets, weights, the database or secrets.

## Build order
1. Data preparation and training (scripts implemented; awaiting raw dataset)
2. Laptop inference and simulated edge loop (implemented)
3. Backend and dashboard (implemented)
4. Pi deployment and hardware (wiring guide ready; pending physical Pi testing)
5. Integration tests (test suite implemented; install deps to execute `pytest` & `ruff`)

# Used Car Price Classification

This project predicts a used vehicle's price band (`budget`, `mid_range`, or
`premium`) from its age, mileage, engine size, ownership, fuel, transmission,
and service history.

## Project layout

- `data/set1_used_car_price.csv`: training dataset
- `src/preprocessing.py`: dataset validation, splitting, and preprocessing
- `src/training.py`: model training and selection
- `src/evaluation.py`: macro-F1 validation and selected-model saving
- `tests/`: preprocessing, training, and API tests
- `app.py`: FastAPI prediction endpoint
- `.github/workflows/mlops.yml`: GitHub Actions validation and Docker smoke test

## Run locally

Use Python 3.11 or later. Install the dependencies, run the tests, evaluate the
models, and start the API:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.evaluation
python -m uvicorn app:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) to try the
`POST /predict` endpoint. Model evaluation saves `used_car_model.pkl`; that
generated file is intentionally ignored by Git.

The model evaluation gate requires macro-F1 of at least `0.60`. Override the
threshold with the `MIN_MACRO_F1` environment variable when needed.

## Build and run with Docker

The image installs dependencies and evaluates/saves the selected model during
the build:

```powershell
docker build -t used-car-mlops .
docker run --rm -p 8000:8000 --name car-api used-car-mlops
```

## GitHub Actions

Pushes and pull requests targeting `main` run Python syntax validation, tests,
the model-performance gate, and a Docker build/API smoke test.

# Freight rate prediction

Predicts the posted rate of a truck load from its lane, distance, equipment, weight and date.

Average error on six future months, one at a time: **1.67%** (a simple lane median: 4.0-7.2%).
The method, tests and December chart are in [report.pdf](report.pdf).

## Run it

You need Python 3.12 or newer. Copy Spotter's `train_test.csv` and `validation.csv` into `data/`; they are not in this repository.

```
python -m venv .venv
.venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run.py                 # validate, train, write the predictions
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_report.py         # charts and report.docx
python -m pytest
```

Each step takes a few seconds. `report.pdf` is `report.docx` saved as PDF.

## Files

| File | What it does |
| --- | --- |
| `freight_rate/data.py` | Loads and cleans the data, and averages the market index per day |
| `freight_rate/features.py` | Builds the model inputs. Explains why `quote_signal` is not one of them |
| `freight_rate/model.py` | Finds wrong labels, fits the ridge regression, handles cities not seen in training |
| `run.py` | Tests on future months, trains the final model, writes the predictions |
| `make_report.py` | Draws the data charts and writes the report |
| `score.py` | Spotter's checker, unchanged |
| `validation_predictions.csv` | The 12,000 final predictions |
| `data/december_chart_inputs.csv` | The 31 December predictions |
| `results/metrics.json` | All validation scores and the model's weights |

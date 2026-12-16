# Freight rate prediction

Estimate a positive total price in US dollars for each load. This CPU-only Python project evaluates four approaches on earlier months, fits the chosen model on all labeled rows and produces both CSV files for the supplied scorer.

## Use a saved model

All four models in [models/](models/) were fitted on the 48,000 labeled loads from January through October 2025. Each file contains a fitted predictor and its required lookups or feature transforms. The default, **robust ridge**, produced the submitted prices. The other three allow comparisons. No training CSV is needed for prediction.

| Value for `--model` | Saved file | What it learns |
| --- | --- | --- |
| `robust_ridge` | [robust_ridge.pkl](models/robust_ridge.pkl) | Five ridge fits with less weight on unusually large errors |
| `ordinary_ridge` | [ordinary_ridge.pkl](models/ordinary_ridge.pkl) | A single ridge fit with equal weights |
| `boosted_trees` | [boosted_trees.pkl](models/boosted_trees.pkl) | Histogram gradient boosting with absolute loss |
| `equipment_median` | [equipment_median.pkl](models/equipment_median.pkl) | Median price per mile for each equipment type and a fallback for new types |

Use Python 3.12 in an active virtual environment. Run these commands in the repository root so Python can import `model.py`. Only load pickles from a source you trust. The SHA-256 checks in [manifest.json](models/manifest.json) detect damaged files.

```bash
python -m pip install -r requirements.txt
python predict.py --input data/validation.csv --output output/validation_predictions.csv
python predict.py --input data/december-chart-inputs.csv --output output/december_chart_inputs.csv
python predict.py --model boosted_trees --input data/validation.csv
```

For load files, the output keeps the input IDs in order. Without `--output`, each model writes to its own `output/<model>_predictions.csv`. For the December file, the supplied columns are preserved and the price is filled in. Use the matching underscore filename if your copy has one.

To try one prediction without any assessment files, use this example in Python from the project root.

```python
import pandas as pd
from predict import load_model, predict_frame

load = pd.DataFrame([{
    "load_id": "example", "pickup": "Lexington", "delivery": "Fort Wayne",
    "equipment": "Dry Van", "distance": 360, "weight": 32000, "date": "2025-12-01"
}])
print(predict_frame(load_model(), load))  # predicted_rate = 837.77
```

To rebuild all four pickles from the labeled file alone, run `python train.py --data data`. This replaces the four files and their manifest in `models/`. Use `--output rebuilt_models` to keep the originals. Load a separate trusted build with `load_model("robust_ridge", Path("rebuilt_models"))` after importing `Path` from `pathlib`.

## Reproduce the full evaluation from a fresh checkout

Use Python 3.12. The project was tested with Python 3.12.16. Extract the original assessment ZIP into a local `data` folder in the project root. The four CSVs and the original `score.py` should be directly inside that folder. Both the supplied hyphenated names and the underscore names in the brief work. Keep only one copy of each input.

| Required local file | Purpose |
| --- | --- |
| `data/train-test.csv` | Labeled development loads |
| `data/validation.csv` | Unlabeled loads for final prediction |
| `data/validation-predictions-template.csv` | Required IDs and column order |
| `data/december-chart-inputs.csv` | Fixed daily scenario |
| `data/score.py` | Original file validator and chart generator |

The data, original scorer, CSV outputs and charts stay local. Use the project requirements file, which includes the scorer's dependencies.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe data\score.py --predictions output\validation_predictions.csv --december-predictions output\december_chart_inputs.csv --output-dir output\scorer_results
```

### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python run.py
.venv/bin/python data/score.py --predictions output/validation_predictions.csv --december-predictions output/december_chart_inputs.csv --output-dir output/scorer_results
```

Use `run.py --data path/to/extracted/files --output output` for other locations. Point the scoring command at the original scorer in the same input folder. To regenerate only the predictions and audit, add `--skip-evaluation`. Use a separate output directory to keep the source templates intact.

## Results and outputs

| File under `output/` | Contents |
| --- | --- |
| `validation_predictions.csv` | 12,000 rows in template order with one row per ID, rounded to cents |
| `december_chart_inputs.csv` | Original six inputs and one price for each December date |
| `scorer_results/candidate_december.png` | Chart created by the supplied scoring command |
| `backtests.csv` | Splits, row counts and model metrics |
| `subgroups.csv` | Latest test by month, equipment, input issue, price range and geographic coverage |
| `data_quality.csv`, `quote_diagnostic.csv` | Input checks and monthly rank correlations |

The scorer checks the output structure and creates the chart. Spotter evaluates the final prices separately. All error figures below come from the labeled development data.

## Validation design

Each model trains from January 1 through the end of the stated month and predicts the next two full calendar months. This mirrors the November–December prediction horizon. Every row from a given date stays together. The first two windows informed model choices and the last window checks the chosen approach. Each fit rebuilds all medians, city lookups, category mappings and spline knots from the training window.

Mean absolute error (MAE) is the average absolute difference from the posted total in dollars. It is the main selection metric because a dollar error is easy to interpret. The other metrics are median absolute error, root mean squared error, sum of absolute errors divided by total actual value (WAPE), and the share of predictions within 5% of the posted rate. All rows count.

| Test months, 2025 | Train / test rows | Equipment baseline | Boosted trees | Ordinary ridge | Robust ridge |
| --- | ---: | ---: | ---: | ---: | ---: |
| May–Jun | 19,110 / 9,696 | $206.18 | $105.94 | $115.50 | **$89.34** |
| Jul–Aug | 28,806 / 9,671 | $222.73 | $101.99 | $124.17 | **$81.91** |
| Sep–Oct | 38,477 / 9,523 | $229.10 | $101.60 | $114.15 | **$88.53** |

The baseline multiplies the equipment-specific median dollars per mile by distance. Histogram gradient boosting uses absolute loss on log dollars per mile, continuous load and calendar features, coordinates and equipment. Ordinary and robust ridge use identical features. The latter reduces the influence of large residuals.

In September–October, 143 actual rates fell outside $1–$4 per mile. They account for 63.9% of total absolute error. This range is a diagnostic only. The main figures include all 9,523 rows. The outcome of the final two months is unknown.

The geographic stress test withholds every eighth city alphabetically from both ends of every training route. This removes eight cities from the January–August fit. On the 2,288 September–October loads touching those cities, MAE was $87.58 and median absolute error was $25.94. This subset has a different mix of loads from the full time test.

## Model and assumptions

- **Target.** Fit `log(posted_rate / distance)`. Convert back with `distance * exp(prediction)`. This preserves positive prices and lets the model learn relative effects. It estimates a typical price, which can miss rare surcharges.
- **Cleaning.** A negative weight is treated as a sign error because its magnitude is plausible. Missing or zero weights use the training median of nonzero magnitudes. Missing market values use the matching weekday median from the last 28 training days, with the full training median as backup. The model assumes the supplied market index is available at quote time.
- **Feature selection.** The ID is only a join key. The monthly Spearman correlation between quote signal and dollars per mile moves from +0.97 in March to −0.96 in April and −0.02 in August. The model excludes this unstable signal.
- **Features.** Cubic splines with ten knots capture the curved distance and weight effects. Equipment, weekday, pickup, delivery and directed lane are one-hot encoded. Scaled coordinate polynomials capture regional effects even when a city is new. The time features include a restrained trend and progress through the final month of each quarter by equipment. With less than a year available, December holiday effects remain uncertain.
- **Fit.** Ridge uses an L2 penalty of 0.2 on a sparse matrix. Smaller input scales shrink noisy terms more strongly. Five fits start with equal weights, then use `min(1, 0.025 / abs(log residual))` for nonzero residuals. Small errors keep unit weight. This is an iterative approximation to Huber loss. The threshold is about 2.5% on the price scale.
- **Final inference.** Refit on all 48,000 labeled loads. The December template lacks coordinates and market values. Resolve its two cities from the training data and apply the same weekday fallback. Only the date varies in the input. No final-set averages or labels are used.

## Code map

- `train.py` fits all four models, tests the saved objects on a sample and writes their version and checksum information.
- `predict.py` loads a saved model, checks its checksum and generates new predictions without training.
- `run.py` validates the inputs, prints the data audit, runs the evaluation, fits the final model and joins prices to the ID template.
- `model.py` contains the training-only feature preparation and robust estimator.
- `evaluate.py` defines the time splits, benchmarks, metrics and city stress test.
- `test_saved_models.py` checks all four saved predictors, the export workflow and checksum verification.
- `test_solution.py` checks the split boundaries, ID mapping, invalid predictions, feature handling, unseen cities and error metrics using generated examples.

## Method references

- Hyndman and Athanasopoulos, [Time series cross-validation](https://otexts.com/fpp3/tscv.html).
- Scikit-learn, [Avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) and [Huber regression](https://scikit-learn.org/stable/modules/linear_model.html#huber-regression).

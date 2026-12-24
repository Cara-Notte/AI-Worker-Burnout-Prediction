# AI Worker Burnout Prediction

**How well can workplace and AI-use data predict a worker's burnout score, and which factors matter?**

In this dataset, three of 18 inputs carry almost all of the signal: how much of the job AI replaces, job satisfaction, and daily hours of AI assistance. A linear model using only those three explains about 61% of the variation in burnout scores in cross-validation, slightly more than the model using all 18.

**[Try the live demo](https://ai-worker-burnout-prediction-svon6nok6d9ykcuj8uekqf.streamlit.app/)**

![Linear Regression by feature set](reports/figures/feature_sets.png)

> The dataset's origin is unverified and it may be synthetic. These results describe this dataset. They are not evidence that AI causes burnout.

## Key findings

- **Simple beats complex.** Linear Regression had a lower cross-validated error than Random Forest and Decision Tree.
- **Fifteen inputs add nothing measurable.** Feature selection was repeated inside every cross-validation fold and chose the same three inputs each time.
- **Job satisfaction does a lot of the work.** Without it, R² falls from 0.585 to 0.459. It may partly measure burnout itself, so the lower figure is the more cautious one.

| Model (all 18 inputs) | CV RMSE | CV R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 7.361 | 0.585 | 6.665 | 0.655 |
| Random Forest | 7.463 | 0.573 | 6.968 | 0.623 |
| Decision Tree | 9.231 | 0.347 | 9.170 | 0.347 |
| Mean baseline | 11.458 | -0.004 | 11.352 | -0.000 |

RMSE is in burnout-score points, and lower is better. Models were compared with five-fold cross-validation on 1,200 training records, then scored on 300 held-out records. See the [methodology](docs/methodology.md) for details.

## Run it

Use Python 3.12. Create and activate a virtual environment first.

Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
```

macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Then install the packages and pick what to run:

```bash
pip install -r requirements.txt

streamlit run app.py                      # interactive demo
python burnout.py                         # full experiment, about 30 seconds
python -m unittest discover -s tests -v   # tests
```

For the notebook, run `pip install -r requirements-notebook.txt`, then `jupyter lab notebook.ipynb`.

## Project structure

| Path | Purpose |
|---|---|
| `burnout.py` | Cleaning, preprocessing, model and feature-set comparison, figures |
| `app.py` | Streamlit demo of the three-feature model |
| `notebook.ipynb` | Walkthrough of the experiment |
| `tests/` | Tests for the pipeline, feature selection, and demo |
| `reports/` | Published metrics and figures |
| `docs/methodology.md` | Evaluation method, full results, and changes from the first version |
| `data/README.md` | Dataset source and reuse notes |

## Dataset

1,500 records and 21 columns, from the *AI Worker Burnout and Attrition Risk Dataset*, attributed to Nudrat Abbas on Kaggle. The original listing was unavailable when checked on October 14, 2026, and the license is unverified. See the [dataset notes](data/README.md) before reusing it.

## Limitations and next steps

- **Unverified dataset provenance and license:** recover the original dataset card or creator confirmation. Real-world versus synthetic status, scoring definitions, data generation, publication date, and reuse terms remain unresolved.
- **Concurrent predictors:** `job_satisfaction_1_5` and `productivity_score` are measured in the same record as burnout, and their timing and possible dependence on it are unknown. The feature-set comparison above shows how much the results rely on them. Confirm their definitions before claiming prospective prediction.
- **One dataset and one random holdout:** the test split was previously explored in the original project, so the revised results are not an untouched external validation. Confirm performance on independent data before deployment claims.
- **No temporal, employer-group, or external validation:** employee IDs are unique, but the dataset does not establish independent sampling or provide a suitable employer/time grouping scheme.
- **Fixed model configurations:** no exhaustive search, uncertainty intervals, or subgroup robustness assessment is included.
- **No causal interpretation:** predictive associations and feature importance do not show that AI use causes burnout. Burnout-scale clinical validity is unverified.

## Author

Dylan Wilson  
Informatics undergraduate, Universitas Multimedia Nusantara

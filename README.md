# Daily Activities and Their Impact on Daily Wellbeing: How did I live my past 2 months?

Self-tracking study of 62 daily observations (Oct 5 – Dec 5) rating ten
daily features and an overall wellbeing score, analyzed with Spearman
correlations and OLS regression.

Author: Aaron Buscemi Climent — Universitat Pompeu Fabra (UPF)
Course: Massive Data Mining

## What this repo contains
- `data/Pet_Project.csv` — raw dataset (11 columns, 62 rows, `;`-separated)
- `main.py` — full analysis pipeline (descriptives → correlations → regression → trend)
- `requirements.txt` — pinned dependencies
- `outputs/` — generated tables and figures used in the report
  - `fig1_heatmap.png` (Figure 1: Spearman correlation matrix)
  - `fig2_trend.png` (Figure 2: overall score over time)
  - `table1_regression.csv` (Table 1: OLS coefficients)
  - `descriptives.csv`, `correlations_with_overall.csv`, `good_vs_bad_days.csv`
  - `regression_summary.txt`


## How to reproduce
```bash
py -m pip install -r requirements.txt
py main.py

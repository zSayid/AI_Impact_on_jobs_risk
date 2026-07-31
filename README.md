# AI Job‑Market Impact (2023‑2030) 

This repository provides a **Python starter project** for exploring the dataset you have (CSV in the project root) about how AI, automation, and machine learning may reshape the global workforce by 2030.

## Features

- Load the data with simple validation (`src/load_data.py`).
- Perform a quick **exploratory data analysis** (summary tables, missing‑value report, basic visualisations) (`src/eda.py`).
- Generate **interactive visualisations** with Plotly (`src/visualize.py`).
- Train a **baseline predictive model** (random‑forest regression) to forecast job counts or share for 2030 (`src/model.py`).
- A single entry‑point script (`src/main.py`) that lets you run any of the above steps via command‑line flags.

## Quick‑start

```bash
# 1. Create a Python environment (conda or venv)
python -m venv .venv
source .venv/bin/activate  # on Windows use `.venv\Scripts\activate`

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place your CSV file in the repository root, e.g. `jobs_impact_2030.csv`
#    (or rename it to `data.csv`).

# 4. Run the project
python src/main.py --file data.csv --eda          # run EDA only
python src/main.py --file data.csv --visualize    # generate plots
python src/main.py --file data.csv --model       # train and evaluate model
```

You can combine flags, e.g. `--eda --visualize` to run both steps.

## Project structure

```
Ai_impact/
├─ requirements.txt          # Python dependencies
├─ README.md                 # This file
├─ data.csv                  # <‑‑ your dataset (any name, specify via --file)
└─ src/
   ├─ __init__.py           # makes `src` a package
   ├─ load_data.py          # CSV loading utilities
   ├─ eda.py                # exploratory analysis helpers
   ├─ visualize.py           # Plotly visualisation helpers
   ├─ model.py              # baseline predictive model
   └─ main.py               # CLI entry point
```

Feel free to extend the modules, add more sophisticated models, or integrate with a Jupyter notebook for a richer exploratory workflow.


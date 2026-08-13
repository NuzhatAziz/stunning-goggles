# Gold Price Predictor (basic)

Repository: stunning-goggles — MCA PROJECTS

Simple example project that trains a basic model to predict gold prices from date using a linear regression. This is a minimal starting point for experimentation.

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\\Scripts\\activate on Windows
pip install -r requirements.txt
```

Run training and predict next-day price:

```bash
python src/train_predict.py --predict-days 1
```

Files created:
- `data/gold_prices.json` sample data
- `src/train_predict.py` training/prediction script

Repository
----------

This project is published at: https://github.com/NuzhatAziz/stunning-goggles


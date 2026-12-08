# Cash or Click? Payment readiness decision platform

A Streamlit app for the BUS922 capstone. It reads the saved outputs of the two Colab notebooks and never needs the raw Findex data (World Bank terms: share code and outputs only).

## Folder layout

Put `app.py`, `requirements.txt` and the `.streamlit` folder in the folder that already holds the two output folders:

```
BUS922 Capstone/
├── app.py
├── requirements.txt
├── .streamlit/config.toml   (colour theme)
├── BUS922_outputs/          (from BUS922_Findex_Analysis.ipynb, including models/)
└── india_mena_outputs/      (from BUS922_India_vs_MENA.ipynb)
```

The `.streamlit` folder starts with a dot, so it may be hidden in Finder or File Explorer. The app still runs without it, just with Streamlit's default colours.

## Run it

```
cd "BUS922 Capstone"
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. Use the sidebar to move between pages.

## The eight pages

| Page | What it shows | Decision it supports |
|---|---|---|
| Executive overview | Headline sizes, an opportunity matrix (readiness against access gap), markets grouped by lever, automatic insights and the readiness ranking | Where to focus first, and with which lever |
| Market deep dive | One market against the MENA pooled average or any other market: lever, scorecards with gaps, payment funnel, radar profile, shopper types, prepaid value, downloadable brief | Building the case for one market |
| Compare markets | Up to six markets: scorecard heatmap, market sizes, cash habit against access gap, CSV download | Ranking candidate markets |
| India and MENA | The people-or-market decomposition, people and attitudes compared, odds ratios side by side, business answers | Why the same lever will not work in both |
| Customer segments | The four shopper types, how each pays, types by market, and an estimator for your own customer mix | Which customers to target, with which offer |
| Segment simulator | Chances for any profile, what would move the segment (one change at a time), the same profile in each market | How a segment behaves and what shifts it |
| Business case planner | Multi-market programme with editable volumes, prepaid and wallet levers, tornado sensitivity, Monte Carlo risk range (P10/P50/P90) | Whether a programme is worth its cost, and how sure we are |
| Model insights and governance | Accuracy with confidence intervals, tests on unseen markets, SHAP and odds ratios, fairness, hypotheses, rules for use and the model card | Whether and how to trust the results |

## If the Segment simulator says the models could not be loaded

The models were saved in Colab. They load only with the same scikit-learn and XGBoost versions. In Colab, run:

```
import sklearn, xgboost; print(sklearn.__version__, xgboost.__version__)
```

Then install those exact versions on your computer, for example:

```
pip install scikit-learn==1.6.1 xgboost==3.0.2
```

(Use the numbers Colab prints, not these examples.) Every other page works without the models.

## Notes

- Lever rule (notebook Step B7): connected-unbanked at least 30% of adults → wallets; else cash-only at least 30% of shoppers → break the habit; else prepaid.
- Profile chances are corrected for class weights and for each market's observed level (models/market_offsets.json), exactly as in the notebook. Shopper types use the saved MCA and k-means results (models/segments.json).
- Business case defaults match the notebook (15% switch, AED 3 incentive, AED 6 handling, 10% refusals × AED 20), so Saudi Arabia shows AED 15,202 and Jordan AED 54,830 per 100,000 orders a month. Wallet onboarding and the Monte Carlo ranges are planning assumptions added in the app, not survey results.
- Results describe groups of adults, not individuals. Cash on delivery stays available in every scenario.

# Cash or Click? Payment readiness decision tool

A Streamlit app for the BUS922 capstone. It reads the saved outputs of the two Colab notebooks and never needs the raw Findex data.

## Folder layout

Put `app.py` and `requirements.txt` in the folder that already holds the two output folders:

```
BUS922 Capstone/
├── app.py
├── requirements.txt
├── BUS922_outputs/          (from BUS922_Findex_Analysis.ipynb, including models/)
└── india_mena_outputs/      (from BUS922_India_vs_MENA.ipynb)
```

## Run it

```
cd "BUS922 Capstone"
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501.

## The six tabs

| Tab | What it shows | Decision it supports |
|---|---|---|
| 1 · Market scorecard | Readiness index, account, internet, cash-only and unbanked shares, market sizes and the suggested lever for MENA markets and India | Which market to enter first, and with which payment lever |
| 2 · India and MENA | Business answers side by side, people and attitudes compared, the people-or-market test, same profile in each market | How the two markets' cash problems differ |
| 3 · Shopper types | The four shopper types and how each pays (all economies, MENA or India), plus an estimator for your own customer mix | Which customers to target, with which offer |
| 4 · Shopper profile | Chance of shopping online, paying only cash and having no account for any profile, with its shopper type | How a specific segment is likely to behave |
| 5 · What-if simulator | Net value of a prepaid incentive at the firm's own costs, with a switch-rate chart | Whether an offer is worth its cost |
| 6 · Responsible use | Model accuracy, tests on unseen markets, fairness gaps, hypotheses, rules for use and the model card | Whether and how to trust the results |

## If the Shopper profile tab says the models could not be loaded

The models were saved in Colab. They load only with the same scikit-learn and XGBoost versions. In Colab, run:

```
import sklearn, xgboost; print(sklearn.__version__, xgboost.__version__)
```

Then install those exact versions on your computer, for example:

```
pip install scikit-learn==1.6.1 xgboost==3.0.2
```

(Use the numbers Colab prints, not these examples.) Every other tab works without the models.

## Notes

- Lever rule (notebook Step B7): connected-unbanked at least 30% of adults → wallets; else cash-only at least 30% of shoppers → break the habit; else prepaid.
- Profile chances are corrected for class weights and for each market's observed level (models/market_offsets.json), exactly as in the notebook.
- Results describe groups of adults, not individuals. Cash on delivery stays available in every scenario.

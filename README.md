# NYC Airbnb Price Regression 

A notebook that cleans the NYC Airbnb Open Data (https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) and predicts listing prices using linear, Lasso, Ridge, and ElasticNet regression, plus polynomial extensions and spatial visualizations.

## Contents

- nyc_airbnb_price_regression.ipynb - full workflow from EDA to regularization, bias-variance analysis, and maps.
- requirements.txt - Python dependencies to run the notebook.
- AB_NYC_2019.csv - dataset (not included). Download the 2019 NYC Airbnb Open Data CSV and drop it in the repo root.

## Setup

1. Python 3.10+ recommended. Create and activate a virtualenv (optional but recommended):
   - Windows: python -m venv .venv && .\.venv\Scripts\activate
   - macOS/Linux: python -m venv .venv && source .venv/bin/activate
2. Install dependencies: pip install -r requirements.txt
3. Launch the notebook: jupyter notebook and open
   yc_airbnb_price_regression.ipynb.

## Workflow Highlights

- EDA: descriptive stats, IQR-based outlier removal (kept prices within about -82.5 to 321.5), histograms/boxplots/scatter, correlation heatmap.
- Data cleaning: drop missing reviews_per_month, fill last_review with Unknown, median/mode imputation elsewhere.
- Feature engineering: one-hot encode neighbourhood_group and room_type, derived price_per_accommodates, scale numeric features with StandardScaler.
- Models: baseline Linear Regression plus Lasso, Ridge, ElasticNet via grid search (alpha values 0.01-100, ElasticNet l1_ratio 0.1/0.5/0.9).
- Complexity study: polynomial features (degrees 1-4) with learning curves to discuss bias/variance.
- Visualization: geographic folium heatmap, predicted vs actual scatter for the best model.

## Results Snapshot

- Regularized models performed similarly; ElasticNet was best (test RMSE ~47.25, R2 ~0.465).
- Polynomial degree 2 offered the best tradeoff (test RMSE ~46.86, R2 ~0.474) before higher-degree overfitting.

## Reuse Notes

- Notebook expects AB_NYC_2019.csv in the project root; adjust the path in the first data-loading cell if you store it elsewhere.
- All splits use random_state=42 for reproducibility.

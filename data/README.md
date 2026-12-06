# Inputs and units

Training: March 28-June 25, 2024 (7,830 store-product-days). Planning/holdout: June 26-July 2 (609 store-product-days). Stores 18,145,235; 29 common products.

- recovered_demand.csv: observed sales and recovered historical demand; planning reference.
- point_forecast_609.csv: supplied pre-cutoff forecasts, field fc.
- scenarios_1827.csv: original planning demand and probabilities 0.3/0.4/0.3.
- eval_recovered_demand_609.csv: holdout sales and recovered demand.
- eval_recovered_demand_plus25_609.csv: sales + 1.25*(recovered demand-sales).
- mc_paths.csv: supplied corrected 2,000 paths; exclude 1-10 from scoring.
- mc_scenarios_1827.csv: supplied recalibrated common multipliers.
- product_value_weights.csv: explicitly hypothetical product-value cases, not prices. Uniform weights and six rotating-group cases (2:1 and 5:1), each normalized to mean one. Seed 21 assignments do not use evaluation demand.

Dataset card: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
sale_amount is globally normalized sales QUANTITY, not monetary revenue. discount is a rate, not a price. The global normalization coefficient and actual product prices/margins are not provided here.

Matched-total diagnostic demand is generated deterministically from mc_paths.csv and fc; it is a counterfactual evaluation, not additional observed data. No current-day demand is used to construct receiving decisions.

Original forecasting and MC-generation code, all eight cutoff snapshots, and raw-data recovery code are included under mc_simulation/ and demand_recovery/. Run python reproduce_project.py from the repository root to rebuild and check the complete data/scoring chain. Public raw data are downloaded from the pinned Hugging Face revision.

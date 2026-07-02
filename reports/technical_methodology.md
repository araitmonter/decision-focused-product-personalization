# Technical Methodology

## Data Processing

The pipeline loads Retailrocket events, item properties, and category hierarchy files. If the Kaggle files are missing, it generates deterministic sample data with matching event structure and simulated business fields. Timestamps are converted from milliseconds, events are sorted chronologically, and interaction strength is encoded as `view = 1`, `addtocart = 3`, and `transaction = 5`.

## Feature Engineering

The feature layer creates user, item, and user-item features:

- User behavior counts by event type
- Customer recency and interaction diversity
- Favorite category by cumulative interaction strength
- Item popularity, conversion proxy, and add-to-cart proxy
- Category affinity and category match
- Historical item strength, seen item flag, and recency affinity
- Simulated price, margin, and inventory status

## Labels and Sampling

Training pairs are built from observed user-item interactions. Add-to-cart and transaction events are treated as positive labels. Views and sampled unobserved products are treated as non-purchase labels.

Negative sampling is performed per user and per time window:

- Start with all catalog items.
- Remove every item the user interacted with in that window.
- Sample from the remaining items with a fixed random seed.
- Cap negatives by `negatives_per_user * observed_unique_items`.

This prevents known user-item interactions from being mislabeled as sampled negatives. The same logic is used for validation and test scoring diagnostics, with separate seeds for reproducibility.

## Temporal Validation Protocol

Events are split chronologically into three windows:

- Train: earliest interactions used to fit the scoring model and build historical features.
- Validation: middle interactions used for model diagnostics such as validation AUC.
- Test: latest interactions used for final strategy comparison.

Candidate scoring for final evaluation uses train plus validation history, then measures recommendations against the held-out test window. This mirrors a production setting where the system recommends using past behavior and is evaluated on future actions.

## Modeling

The scorer predicts the likelihood that a customer-product pair will produce meaningful value. LightGBM is preferred when available. The fallback model is scikit-learn GradientBoostingClassifier, which keeps the project runnable in lean environments.

Prediction scores are converted into decision inputs:

```text
expected_revenue_i = predicted_score_i * price_i
expected_margin_i = predicted_score_i * margin_i
```

These values are estimates used for offline decision comparison. They are not realized revenue or margin.

## Decision Optimization

Candidates receive predicted score, expected revenue, expected margin, novelty, and repetition proxy values. The optimizer maximizes a weighted business objective under shelf, category, margin, and inventory constraints. OR-Tools is used when available. A greedy optimizer provides a deterministic fallback that respects hard constraints.

The optimizer is a post-processing decision layer. The current project does not claim differentiable optimization or end-to-end decision-focused training. The scoring model is trained first; the constrained optimizer then turns candidate scores into a shelf.

Decision flow:

```mermaid
flowchart LR
    A["Customer behavior"] --> B["Scoring model"]
    B --> C["Predicted product scores"]
    C --> D["Constrained optimizer"]
    D --> E["Personalized shelf"]
    E --> F["Business metrics"]
```

## Evaluation

Evaluation compares:

- Popularity baseline: recommends globally popular products from historical events.
- Model top-K: recommends the highest predicted customer-product scores.
- Optimized assortment: applies the business objective and constraints.
- No-margin ablation: sets the margin weight to zero.
- No-repetition ablation: sets the repetitiveness penalty to zero.

The reproducible script is:

```bash
python3 -m src.evaluation.evaluate --k 6 --max-users 20 --seed 42
```

It writes `reports/results_summary.csv`.

## Metric Definitions

- Precision@K: selected relevant items divided by K.
- Recall@K: selected relevant items divided by all relevant held-out items for the customer.
- NDCG@K: discounted ranking gain normalized by the ideal ordering for relevant held-out items.
- Expected revenue@K: sum of predicted score multiplied by product price across the shelf.
- Expected margin@K: sum of predicted score multiplied by product margin across the shelf.
- Business objective value: shelf-level value from expected revenue, expected margin, novelty, category diversity, and repetitiveness penalty using the configured optimizer weights.
- Decision regret proxy: difference between a strategy's business objective value and the best feasible objective value observed among the evaluated strategies for the same customer. If no evaluated shelf is feasible, the best observed shelf is used. This is an offline proxy, not a proof of global optimality.
- Category diversity@K: number of unique categories divided by selected shelf size.
- Repetitiveness score: weighted combination of duplicate category concentration and customer repetition proxy; lower is better.
- Catalog coverage: unique recommended products across evaluated customers divided by catalog size.
- Optimizer diagnostics: selected count, max category count, constraint satisfaction rate, and optimizer objective value where available.
- Validation AUC: classifier discrimination measured on the temporal validation window.
- Test AUC: classifier discrimination measured on the temporal test window.

The metrics are intended for offline comparison and development feedback. Production validation should include online experimentation with realized business outcomes.

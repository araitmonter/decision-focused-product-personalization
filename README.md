# Decision-Focused Product Personalization

A serious AI product prototype for e-commerce assortment personalization. The system scores customer-product affinity, translates those scores into expected revenue and margin, then selects a constrained recommendation shelf that reflects commercial priorities and customer experience constraints. It is designed to evaluate the quality of the final decision, not just the ranking model.

The project runs on the Retailrocket eCommerce Dataset when available and includes a deterministic sample-data fallback so the full pipeline, tests, evaluation, and Streamlit app work out of the box.


<img width="921" height="601" alt="image" src="https://github.com/user-attachments/assets/5c98ee07-dd4f-4ace-a2b8-c5c45a48336a" />


## Business Value

Most recommendation systems optimize ranking quality and leave the final product decision to downstream rules. In a real merchandising surface, shelf space is scarce and every slot has trade-offs: expected revenue, margin, category repetition, novelty, inventory, and customer fatigue.

This prototype treats personalization as a constrained decision problem:

- Select a limited shelf of `K` products per customer.
- Balance revenue, margin, novelty, category diversity, and repetition control.
- Compare simple baselines against a business-aware optimizer.
- Report decision metrics such as objective value, regret proxy, constraint satisfaction, expected revenue, and expected margin.

The result is a recommendation workflow that is easier to inspect, tune, and discuss with commercial stakeholders.
<img width="921" height="498" alt="image" src="https://github.com/user-attachments/assets/2e0bbe2d-8455-40d8-8b28-60635ac9b447" />


## Decision-Focused Framing

The scoring model predicts customer-product affinity. The constrained optimizer then uses those predictions to choose the final shelf. The optimizer is implemented as a post-processing decision layer, not as a differentiable training objective.

Predicted scores feed the decision layer through expected value estimates:

```text
expected_revenue_i = predicted_score_i * price_i
expected_margin_i = predicted_score_i * margin_i
```

The optimizer combines those estimates with novelty, diversity, and repetition signals:

```text
maximize over selected products S:
Σ_i∈S [α revenue_i + β margin_i + γ novelty_i - λ repetition_i]
```

Subject to:

```text
|S| ≤ K
category_count_c ≤ max_per_category
margin_i ≥ min_margin
predicted_score_i ≥ min_score
expected_revenue_i ≥ min_expected_revenue
inventory_i = available
```
<img width="921" height="640" alt="image" src="https://github.com/user-attachments/assets/6d57d941-3a72-40a1-b964-a65ec7ce22e4" />

Decision quality is evaluated with ranking metrics and downstream business metrics, including business objective value, decision regret proxy, optimizer diagnostics, expected revenue, expected margin, diversity, and repetitiveness. Score and expected revenue thresholds prevent the optimizer from filling shelves with near-zero-value items; they are relaxed only when no strict-eligible products remain.

## Technical Architecture

```mermaid
flowchart LR
    A["Customer behavior"] --> B["Feature engineering"]
    B --> C["Scoring model"]
    C --> D["Predicted product scores"]
    D --> E["Constrained optimizer"]
    E --> F["Personalized shelf"]
    F --> G["Business metrics"]
```

Core modules:

- `src/data`: Retailrocket loading, sample fallback, preprocessing, feature engineering
- `src/models`: model training, scoring, baseline recommenders
- `src/optimization`: constrained assortment optimizer and greedy fallback
- `src/evaluation`: ranking metrics, decision metrics, reproducible evaluation script
- `app`: Streamlit product prototype
- `reports`: executive and technical methodology notes, reproducible result table

## Product Demo

The Streamlit app presents the system as an interactive product surface:

- Executive overview with data, customer, product, and model indicators
- Decision Logic section showing how model scores feed the constrained optimizer
- Compact customer profile with recent behavior and category intent
- Strategy controls for revenue, margin, repetition, diversity, novelty, shelf size, and constraints
- Polished product cards with predicted score, expected value, margin, and explanations
- Side-by-side comparison of popularity, model top-K, and optimized assortment
- Technical diagnostics for optimizer status, constraints, feature importance, and evaluation context

Run it with:

```bash
make app
```

or:

```bash
streamlit run app/streamlit_app.py
```

## Demo

![Decision-Focused Product Personalization demo](assets/demo.gif)

The demo runs with sample fallback data. Full evaluation is designed for the Retailrocket dataset.

To generate or replace the GIF locally, start the Streamlit app in one terminal:

```bash
make app
```

Install the optional capture tools in another terminal:

```bash
python3 -m pip install playwright pillow
python3 -m playwright install chromium
```

Record the demo:

```bash
make demo-gif
```

The script opens `http://127.0.0.1:8501/`, captures a 900-1200px wide app-only flow, adjusts Strategy Controls, scrolls through the personalized shelf, and ends on the decision comparison. It writes:

```text
assets/demo.gif
assets/overview.png
assets/personalized_shelf.png
assets/decision_comparison.png
```

For a smaller GIF, install `ffmpeg` and run:

```bash
python3 scripts/create_demo_gif.py --ffmpeg
```

## Screenshots

Place app screenshots here after running locally:

- `assets/overview.png`
- `assets/personalized_shelf.png`
- `assets/decision_comparison.png`

## Dataset

Use the Retailrocket eCommerce Dataset from Kaggle. Place the files at:

```text
data/raw/events.csv
data/raw/item_properties_part1.csv
data/raw/item_properties_part2.csv
data/raw/category_tree.csv
```

Retailrocket does not include product prices, margins, names, or inventory status. The project simulates those business fields in a deterministic way for modeling, optimization, and demonstration.

If the Kaggle files are absent, the project automatically uses synthetic sample data with Retailrocket-like schemas.

## Run Locally

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

Run tests:

```bash
make test
```

Train the model:

```bash
make train
```

Run the reproducible evaluation:

```bash
make evaluate
```

Generate sample CSV files:

```bash
make sample
```

Launch the app:

```bash
make app
```

## Methodology

Event signals are encoded by strength:

- `view = 1`
- `addtocart = 3`
- `transaction = 5`

The pipeline uses a chronological train, validation, and test split. Training uses the earliest interactions, validation provides model diagnostics, and test is reserved for final strategy comparison.

Negative sampling is performed per user and per time window. Products the user interacted with are removed from the candidate negative pool, then unobserved products are sampled with a fixed seed. This avoids labeling known user-item interactions as negatives.

Feature groups:

- User features: event counts, recency, favorite category, interaction diversity
- Item features: popularity, conversion proxy, add-to-cart proxy, category, simulated price, margin, inventory
- User-item features: seen-item flag, category affinity, category match, recency affinity, historical strength

Modeling uses LightGBM when available. If LightGBM is unavailable, the project falls back to scikit-learn GradientBoostingClassifier.

Optimization uses OR-Tools when available. If OR-Tools is unavailable, a deterministic greedy optimizer enforces the same core constraints.

## Evaluation

The evaluation script compares:

- Popularity baseline
- Model top-K baseline
- Optimized assortment
- No-margin ablation
- No-repetition ablation

Run:

```bash
python3 -m src.evaluation.evaluate --k 6 --max-users 20 --seed 42
```

The script writes:

```text
reports/results_summary.csv
```

Reported metrics include:

- Precision@K, Recall@K, NDCG@K
- Expected revenue@K and expected margin@K
- Business objective value
- Decision regret proxy
- Category diversity@K
- Repetitiveness score
- Catalog coverage
- Constraint satisfaction
- Optimizer objective value
- Validation AUC and test AUC

Sample fallback results are useful for validating the pipeline and comparing strategy behavior. They should not be interpreted as production performance.

## Project Structure

```text
decision-focused-product-personalization/
  README.md
  requirements.txt
  Makefile
  assets/
    demo.gif
    overview.png
    personalized_shelf.png
    decision_comparison.png
  data/
    raw/
    processed/
    sample/
  app/
    streamlit_app.py
  src/
    config.py
    data/
    models/
    optimization/
    evaluation/
    explainability/
    visualization/
    utils/
  notebooks/
  reports/
    executive_summary.md
    technical_methodology.md
    results_summary.csv
  scripts/
    create_demo_gif.py
  tests/
```

## Limitations

- Retailrocket lacks commercial product attributes, so price, margin, inventory, and product names are simulated.
- Repetition and similarity are category-level proxies rather than embedding-based semantic similarity.
- The optimizer is a post-processing layer; the model is not trained end-to-end against the constrained objective.
- Offline decision metrics are proxies. Production validation would require online experiments and realized business outcomes.
- The sample-data fallback supports development and demonstration, not model-performance claims.

## Future Work

- Add product embeddings from co-occurrence, text metadata, or catalog attributes.
- Calibrate prediction scores by customer segment and product category.
- Connect real inventory, price, margin, and promotion feeds.
- Add counterfactual or uplift-aware evaluation for merchandising interventions.
- Track experiments with MLflow or a warehouse-backed model registry.
- Extend the optimizer with fairness, supplier, or inventory-depth constraints.

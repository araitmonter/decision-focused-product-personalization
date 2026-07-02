# Executive Summary

Decision-Focused Product Personalization helps an e-commerce team choose which products to show in a limited recommendation shelf. It combines customer intent prediction with business-aware constraints, producing a shelf that balances expected revenue, expected margin, novelty, category diversity, and repetition control.

The system supports three decision strategies: a popularity baseline, a model top-K baseline, and a constrained optimized assortment. The optimized strategy is designed for practical merchandising trade-offs, including shelf size, category concentration, minimum margin, inventory availability, and avoidance of repetitive recommendations.

The Streamlit demo is built for business review and technical inspection. It shows customer context, adjustable strategy priorities, selected product cards, decision explanations, and comparison metrics. When the Retailrocket Kaggle files are unavailable, deterministic sample data keeps the workflow runnable for demos and development.

Primary business value:

- More commercially aligned recommendation shelves
- Clearer trade-offs between revenue, margin, and customer experience
- Explainable selection logic for cross-functional review
- A modular foundation for production personalization experiments


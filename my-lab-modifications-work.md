## My Personal Modifications

- Replaced `RandomForest` → `GradientBoostingClassifier`
- Added **Gaussian noise injection** (0.08) during training
- Used `stratify=y` for balanced splits
- Added **F1 score** + full classification report
- Save rich metrics JSON to `metrics/metrics_vX.json`
- Model filename includes "gradientboost" for clarity
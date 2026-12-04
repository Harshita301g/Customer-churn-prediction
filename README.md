## Results

Trained on the Kaggle Telco Customer Churn dataset (7,043 customers, 26.5% churn).
The model was evaluated once on a held-out test set of 1,409 customers it never saw.

| Metric | Value |
|---|---|
| Best model | Logistic Regression (chosen by cross-validated ROC-AUC) |
| ROC-AUC | 0.841 |
| PR-AUC | 0.627 |
| Recall (churners caught) | 71.4% |
| Precision | 53.9% |
| F1 | 0.614 |
| Accuracy | 76.2% |
| Decision threshold | 0.59 (chosen on training data) |

Accuracy alone is misleading here: a model that always predicts "stay" would score about
73.5% and catch no churners. That is why the project is judged on ROC-AUC, PR-AUC and recall.

**Business view** (assumptions in `src/config.py`: offer costs 50, a lost customer costs 500,
30% of churners accept the offer): on the 1,409 test customers, targeting the customers the
model flags gains about **15,300**, while contacting everyone loses about **14,350** and
doing nothing gains 0.

![ROC and PR curves](docs/roc_pr.png)
![What drives churn](docs/feature_importance.png)
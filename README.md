# Income Prediction on U.S. Census Data with Gradient Boosting

Predicting whether a person earns **over $50K a year** from U.S. Census attributes (UCI Adult dataset, 48,842 people). This is an **imbalanced classification** problem where accuracy alone is misleading.

📓 [Notebook](adult_income_classifier.ipynb)

## Approach
- Checked the class imbalance first (most people earn under $50K), so **F1 and balanced accuracy** are the metrics, not raw accuracy
- Feature engineering, plus a scikit-learn **pipeline** feeding a `HistGradientBoostingClassifier`
- Cross-validated baseline (F1 0.712 ± 0.004), then randomized hyperparameter search over learning rate, leaf count, depth, minimum leaf size, and L2 regularization

## Held-out test results (9,769 people)
| Metric | Score |
|---|---|
| **Balanced accuracy** | **0.848** |
| Recall on high earners | 0.87 |
| Macro F1 | 0.80 |
| Accuracy | 0.84 |

The model was tuned to catch high earners (87% recall), trading some precision on that class (0.61). That's a deliberate choice for an imbalanced problem, where accuracy alone would reward ignoring the minority class.

**Skills:** imbalanced classification · metric selection · scikit-learn pipelines · gradient boosting · hyperparameter search

<sub>Built for Machine Learning Fundamentals (DX603), M.S. in Data Science and Artificial Intelligence, Boston University, Spring 2026.</sub>

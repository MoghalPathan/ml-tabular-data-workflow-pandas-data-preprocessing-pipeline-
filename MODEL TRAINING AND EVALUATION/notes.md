# Model Training & Evaluation (`MODEL TRAINING AND EVALUATION`)

In this final ML step, we trained a **Random Forest Classifier** on our 120 preprocessed training rows and evaluated its performance on the 30 unseen test rows.

---

## 1. What We Did (Code Breakdown)

| Step | Tool Used | What It Did | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Model Setup** | `RandomForestClassifier(n_estimators=100, random_state=42)` | Built an ensemble of 100 decision trees that vote on the most likely subscription plan. | Handles non-linear combinations of scaled numbers and One-Hot encoded cities without assuming straight-line relationships. |
| **Training** | `model.fit(X_train_processed, y_train_encoded)` | Trained the 100 decision trees using only the 120 training rows. | Keeps the 30 test rows completely unseen so evaluation remains honest. |
| **Prediction** | `model.predict(X_test_processed)` | Generated integer class predictions (`0, 1, 2, 3`) for the 30 test users. | Tests how well the model generalizes to new customers. |
| **Evaluation** | `accuracy_score()` & `classification_report()` | Measured overall accuracy (`26.67%`) plus per-class `precision`, `recall`, and `f1-score`. | Reveals which specific plans the model predicts well (`team`: 55% recall) vs. where it struggles (`free`: 0%). |
| **Decoding** | `label_encoder.inverse_transform()` | Converted numeric predictions (`[2, 2, 1, 3, 3]`) back into readable plan names (`['pro', 'pro', 'free', 'team', 'team']`). | Makes model outputs human-readable for reports, APIs, and end users. |

---

## 2. Terminal Output Breakdown

### Overall Accuracy (`26.67%`)
* Out of **30 test users**, the model correctly predicted **8 users** (`8 / 30 = 26.67%`).
* **Why is it ~27%?** With 4 classes, random guessing achieves `25%`. Because our EDA proved that `age`, `income`, and `score` in this synthetic dataset have zero real correlation (`~0.00`) with `plan`, no algorithm can find strong predictive rules where none exist—confirming the pipeline behaves realistically rather than overfitting.

### Classification Report Metrics
* **Precision:** When the model predicts a plan, how often is it right? *(e.g., when it guessed `team`, it was right `35%` of the time).*
* **Recall:** Out of all actual users in that plan, how many did the model catch? *(e.g., it caught `55%` of actual `team` users, since `team` was the most common class in training).*
* **F1-Score:** The balanced average of Precision and Recall (`0.00` to `1.00`).
* **Support:** How many actual test rows belonged to each plan (`5 + 7 + 7 + 11 = 30`).

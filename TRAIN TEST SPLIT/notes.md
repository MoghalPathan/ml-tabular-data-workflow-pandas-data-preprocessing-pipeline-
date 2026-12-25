
## What we did in `ttt.py`

• `X` and `y` separation: `X` holds the 7 clue columns (`age, income, city, score, joined_year, joined_month, tenure_days`), while `y` holds the answer (`plan`).
• `test_size=0.20` & `random_state=42`: Reserves 20% (30 rows) as a locked-away final exam and fixes the random shuffle so you get the exact same split every time you run the script.
• `stratify=y`: Guarantees that `team`, `pro`, `free`, and `enterprise` appear in the exact same proportions in both `y_train` and `y_test`.



# Separating Features (`X`) and Target (`y`)

```python
X = df.drop(columns=['plan'])
y = df['plan']
```

In supervised machine learning, we split our dataset vertically into **inputs (`X`)** and the **answer (`y`)** so the model knows what clues to study and what value to predict.

---

## Breakdown

| Variable | Code | Role in ML | Columns Included |
| :--- | :--- | :--- | :--- |
| **`X`** *(Features)* | `df.drop(columns=['plan'])` | The **clues / inputs** the model learns from (all columns *except* the answer). | `age`, `income`, `city`, `score`, `joined_year`, `joined_month`, `tenure_days` |
| **`y`** *(Target)* | `df['plan']` | The **answer / label** we want the model to predict. | `plan` (`free`, `pro`, `team`, `enterprise`) |

---

## Why `X` is Capitalized and `y` is Lowercase
* **`X` (2D Matrix):** Capitalized by math convention because it holds a multi-column table (rows × columns).
* **`y` (1D Vector):** Lowercase because it is a single column (a 1D list of answers).




# `train_test_split()` Explained

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
```

This line divides your dataset into a **training set** (to teach the model) and a **testing set** (to grade the model fairly on unseen data).

---

## Output Variables Created (4 Parts)

| Variable | What It Holds | Size (Out of 150 Rows) |
| :--- | :--- | :--- |
| **`X_train`** | Input features used to **train** the model | 120 rows (80%) |
| **`y_train`** | Correct answers (`plan`) used to **train** the model | 120 rows (80%) |
| **`X_test`** | Unseen input features used to **test** the model | 30 rows (20%) |
| **`y_test`** | Hidden answers used to **grade** the model's predictions | 30 rows (20%) |

---

## Parameter Breakdown

| Parameter | Value | Why We Use It |
| :--- | :--- | :--- |
| **`test_size`** | `0.20` | Reserves **20%** of the data for testing and uses **80%** for training. |
| **`random_state`** | `42` | Locks the random shuffle seed so you get the exact same split every time you run the code. |
| **`stratify`** | `y` | Keeps the exact same percentage of each subscription plan (`team`, `pro`, `free`, `enterprise`) in both `y_train` and `y_test`. |



# `y_train.value_counts(normalize=True).round(2)` Explained

```python
y_train.value_counts(normalize=True).round(2)
```

This line checks the **percentage breakdown** of each subscription plan inside `y_train` so you can verify that `stratify=y` balanced your training and testing sets properly.

---

## Step-by-Step Breakdown

| Method / Parameter | What It Does | Example Output |
| :--- | :--- | :--- |
| **`y_train.value_counts()`** | Counts how many rows belong to each plan (`team`, `pro`, `free`, `enterprise`). | `team: 45`, `pro: 26`, `free: 26`, `enterprise: 23` |
| **`normalize=True`** | Converts raw counts into **proportions / percentages** (between `0.0` and `1.0`) instead of whole numbers. | `0.375`, `0.216667`, `0.216667`, `0.191667` |
| **`.round(2)`** | Rounds those proportions to **2 decimal places** for clean reading. | `0.38` (38%), `0.22` (22%), `0.22` (22%), `0.19` (19%) |

---

## Why We Compare `y_train` vs. `y_test` With This
* Because `y_train` has **120 rows** and `y_test` has **30 rows**, raw counts look different (`45` vs. `11`).
* Using `normalize=True` puts both sets on the exact same `0.00` to `1.00` percentage scale, proving that both sets have ~37% `team`, ~22% `pro`, ~22% `free`, and ~19% `enterprise`.




# Train-Test Split Output Explanation (`04_TRAIN_TEST_SPLIT`)

Your `train_test_split.py` script successfully divided the dataset into training and testing sets while preserving the exact subscription plan proportions.

---

## 1. Split Shapes Output
```text
X_train: (120, 7) | y_train: (120,)
X_test:  (30, 7)  | y_test:  (30,)
```

| Dataset Split | Rows | Columns | Purpose |
| :--- | :--- | :--- | :--- |
| **`X_train`** | `120` (80%) | `7` features | Input clues used to **train** the machine learning model. |
| **`y_train`** | `120` (80%) | `1` target (`plan`) | Correct answers used to **teach** the model during training. |
| **`X_test`** | `30` (20%) | `7` features | Unseen input clues held back for the **final exam**. |
| **`y_test`** | `30` (20%) | `1` target (`plan`) | True answers used to **score** the model's predictions. |

---

## 2. Plan Distribution (`y_train` vs. `y_test`)
```text
Train: team 0.38 | free 0.22 | pro 0.22 | enterprise 0.19
Test:  team 0.37 | pro 0.23  | free 0.23 | enterprise 0.17
```

* **What this proves:** Because we used `stratify=y`, both the training set and testing set contain almost identical percentages of each subscription plan (~37% `team`, ~22% `pro`, ~22% `free`, ~18% `enterprise`).
* **Why it matters:** Without `stratify=y`, a random 30-row test split could accidentally end up with zero `enterprise` users, making model evaluation unreliable.

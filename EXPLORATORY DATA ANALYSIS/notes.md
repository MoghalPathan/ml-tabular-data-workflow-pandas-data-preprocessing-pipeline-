# `parse_dates` in Pandas

## Why you need "`parse_dates`"

`parse_dates=["joined"]` tells pandas to read the `"joined"` column as real dates (`datetime64`) instead of plain text strings (`str`).

• CSV files forget data types. Even though you converted "joined" to a date before saving `cleaned-data.csv`, CSV files store everything as plain text.
• Unlocks date math. Without `parse_dates=["joined"]`, pandas treats "`2024-11-18`" like an ordinary word (like "`Lagos`"). With it, you can easily extract the year, month, or calculate how many days a user has been subscribed.



# `.round(2)` in Pandas

**`.round(2)` rounds all decimal numbers in your output to 2 decimal places** to make tables cleaner and easier to read.

## Why Use It
Without `.round(2)`, calculating averages (`.mean()`) produces long, messy decimals like `106068.94915254237`. Adding `.round(2)` formats it cleanly as `106068.95`.

## Example
```python
# Without .round(2) -> 46.2432001928374
# With .round(2)    -> 46.24
df.groupby('plan')[['age', 'income', 'score']].mean().round(2)
```

## Quick Parameter Reference
* `.round(0)` → Rounds to a whole number (`46.0`)
* `.round(2)` → Rounds to 2 decimal places (`46.24`)
* `.round(3)` → Rounds to 3 decimal places (`46.243`)



# `.corr()` in Pandas

**`.corr()` calculates the correlation matrix between numerical columns, returning values from `-1.0` to `+1.0` that show how strongly two columns move together.**

---

## How to Read `.corr()` Values

| Value | Relationship | What It Means | Example |
| :--- | :--- | :--- | :--- |
| **`+1.0`** | **Strong Positive** | When one column goes up, the other goes up in exact lockstep. *(A column compared to itself is always `1.000`.)* | `height` and `weight` |
| **`0.0`** | **No Relationship** | The two columns have zero linear connection and move randomly. | `age` and `score` |
| **`-1.0`** | **Strong Negative** | When one column goes up, the other goes down. | `speed` and `travel_time` |

---

## Example Usage
```python
# Calculate correlation between numeric columns rounded to 3 decimal places
print(df[['age', 'income', 'score']].corr().round(3))
```

---

## Why AI/ML Engineers Use `.corr()`
1. **Spotting strong predictors:** Features with a strong positive or negative correlation with your target column are usually valuable inputs for your model.
2. **Removing duplicate signals (Multicollinearity):** If two input features have a `0.95+` correlation, they carry almost identical information, so you can drop one to keep your model simpler and faster.



# Exploratory Data Analysis (EDA) Insights: `cleaned-data.csv`

Before engineering features or training a machine learning model, our EDA uncovered **three key findings** in the cleaned dataset:

---

## 1. Uneven Subscription Plan Counts (Class Imbalance)
* **What we found:** `team` has **56 users** (twice as many as `enterprise`, which has **28 users**), while `pro` and `free` each have **33 users**.
* **Why it happened:** During data cleaning, we filled the 21 missing `plan` entries using the most frequent plan (`team`), which boosted its count.
* **What it means for ML:** When we split our data into training and testing sets, we must use **stratified splitting** (`stratify=y`) so every plan appears in the exact same proportion in both sets.

---

## 2. Similar Averages Across Plans
* **What we found:** Average `age` (`42.3` to `44.8`) and `score` (`41.7` to `48.5`) stay nearly flat across all subscription tiers. Only `income` shows a slight difference, with `enterprise` users earning the highest average (`$110,128.54`) and `free` users earning the lowest (`$101,015.58`).
* **What it means for ML:** No single column alone separates `free` users from `enterprise` users—our model will need to combine multiple features together to find patterns.

---

## 3. Zero Linear Correlation Between Numbers
* **What we found:** The correlation values between `age`, `income`, and `score` sit between **`-0.049` and `0.003`** (practically `0.0`).
* **Why it matters:** A correlation near `0.0` means the numbers do not move together in a straight line (confirming this is a synthetic practice dataset) and there is zero redundant overlap between them.
* **What it means for ML:** Because there are no straight-line relationships, **tree-based models** (like **Random Forest**) are a much better fit than simple linear models.

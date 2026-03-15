import pandas as pd
import numpy as np
# 1.  LOAD DATASET  (Iris — embedded)
data = {
    "sepal_length": [5.1,4.9,4.7,4.6,5.0,5.4,4.6,5.0,4.4,4.9,
                     5.4,4.8,4.8,4.3,5.8,5.7,5.4,5.1,5.7,5.1,
                     6.4,6.9,5.5,6.5,5.7,6.3,4.9,6.6,5.2,5.0,
                     6.7,6.3,6.5,6.2,5.9,6.0,6.7,6.3,6.1,6.4],
    "sepal_width":  [3.5,3.0,3.2,3.1,3.6,3.9,3.4,3.4,2.9,3.1,
                     3.7,3.4,3.0,3.0,4.0,4.4,3.9,3.5,3.8,3.8,
                     3.2,3.1,2.3,2.8,2.8,3.3,2.4,2.9,2.7,2.0,
                     3.1,2.5,3.0,2.9,3.0,2.9,2.5,2.5,2.8,2.9],
    "petal_length": [1.4,1.4,1.3,1.5,1.4,1.7,1.4,1.5,1.4,1.5,
                     1.5,1.6,1.4,1.1,1.2,1.5,1.3,1.4,1.7,1.5,
                     4.5,4.9,4.0,4.6,3.5,4.7,3.3,4.6,3.9,3.5,
                     5.6,5.0,5.2,4.8,4.8,4.7,5.2,5.0,4.9,4.3],
    "petal_width":  [0.2,0.2,0.2,0.2,0.2,0.4,0.3,0.2,0.2,0.1,
                     0.2,0.2,0.1,0.1,0.2,0.4,0.4,0.3,0.3,0.3,
                     1.5,1.5,1.3,1.5,1.0,1.6,1.0,1.3,1.4,1.0,
                     2.4,1.7,2.3,1.8,1.8,1.3,2.3,1.9,2.0,1.3],
    "species":      ["setosa"]*20 + ["versicolor"]*10 + ["virginica"]*10
}
df = pd.DataFrame(data)
# Inject a few NaN values to demonstrate isnull()
df.loc[3,  "sepal_width"]  = np.nan
df.loc[11, "petal_length"] = np.nan
df.loc[27, "petal_width"]  = np.nan
numeric_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
print("=" * 60)
print("      TASK 4 — DESCRIPTIVE STATISTICS  (Iris Dataset)")
print("=" * 60)
print(f"\n  Rows : {df.shape[0]}   Columns : {df.shape[1]}")
print(f"  Cols : {list(df.columns)}\n")

# 2.  describe()
print("─" * 60)
print("  describe()  — full statistical summary")
print("─" * 60)
print(df[numeric_cols].describe().round(2).to_string())

# 3.  mean()
print("\n" + "─" * 60)
print("  mean()  — average value of each column")
print("─" * 60)
print(df[numeric_cols].mean().round(2).to_string())


# 4.  median()
print("\n" + "─" * 60)
print("  median()  — middle value (robust to outliers)")
print("─" * 60)
print(df[numeric_cols].median().round(2).to_string())
# 5.  std()
print("\n" + "─" * 60)
print("  std()  — standard deviation (spread of data)")
print("─" * 60)
print(df[numeric_cols].std().round(2).to_string())
# 6.  min()  &  max()
print("\n" + "─" * 60)
print("  min()  &  max()  — smallest and largest values")
print("─" * 60)
summary = pd.DataFrame({
    "min": df[numeric_cols].min(),
    "max": df[numeric_cols].max()
})
print(summary.to_string())
# 7.  isnull().sum()  — missing value check
print("\n" + "─" * 60)
print("  isnull().sum()  — count of missing values per column")
print("─" * 60)
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(1)
missing_df = pd.DataFrame({
    "Missing Count": missing,
    "Missing %":     missing_pct
})
print(missing_df.to_string())
print(f"\n  Total missing cells : {df.isnull().sum().sum()}")
print("\n" + "=" * 60)
print("  Analysis complete.")
print("=" * 60)
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
DATA_PATH   = Path("data/Pet_Project.csv")
OUTPUT_DIR  = Path("outputs")

OUTCOME     = "Overall"
FEATURES    = [
    "Family", "Gaming", "Health", "Personal Time", "Productivity",
    "Recreational Time", "Social Life", "Sport", "Stress", "Study",
]

df = pd.read_csv(DATA_PATH, sep=";")

# ----------------------------------------------------------------------
# §3.1 Descriptive overview
# ----------------------------------------------------------------------
desc = df.describe().T[["mean", "std", "min", "max"]]
desc["n_unique"] = df.nunique()
desc.round(2).to_csv(OUTPUT_DIR / "descriptives.csv")
print("=== Descriptives ===")
print(desc.round(2), "\n")


# ----------------------------------------------------------------------
# §3.2 Bivariate associations
# ----------------------------------------------------------------------
# Per-feature correlation with the outcome (Pearson + Spearman)
rows = []
for f in FEATURES:
    pear = stats.pearsonr(df[f], df[OUTCOME])
    spear = stats.spearmanr(df[f], df[OUTCOME])
    rows.append({
        "feature":    f,
        "pearson_r":  pear.statistic, "pearson_p": pear.pvalue,
        "spearman_r": spear.statistic, "spearman_p": spear.pvalue,
    })
corr_df = pd.DataFrame(rows).sort_values("spearman_r", ascending=False)
corr_df.round(3).to_csv(OUTPUT_DIR / "correlations_with_overall.csv",
                        index=False)
print("=== Correlations with Overall ===")
print(corr_df.round(3).to_string(index=False), "\n")

# Full Spearman matrix -> Figure 1 (heatmap)
corr_matrix = df.corr(method="spearman")
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .8})
plt.title("Spearman correlation matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig1_heatmap.png", dpi=300)
plt.close()


# ----------------------------------------------------------------------
# §3.3 Joint model (OLS)
# ----------------------------------------------------------------------
X = sm.add_constant(df[FEATURES])
model = sm.OLS(df[OUTCOME], X).fit()

# Save the summary as text for reproducibility
(OUTPUT_DIR / "regression_summary.txt").write_text(model.summary().as_text())

# Save coefficients as a table (matches Table 1 in the paper)
table1 = pd.DataFrame({
    "feature": ["(Intercept)"] + FEATURES,
    "beta":    model.params.values,
    "se":      model.bse.values,
    "t":       model.tvalues.values,
    "p":       model.pvalues.values,
})
table1.round(4).to_csv(OUTPUT_DIR / "table1_regression.csv", index=False)

print("=== OLS regression (Table 1) ===")
print(f"R^2 = {model.rsquared:.3f} | Adj. R^2 = {model.rsquared_adj:.3f} | "
      f"F = {model.fvalue:.2f} | p = {model.f_pvalue:.2e}")
print(table1.round(4).to_string(index=False), "\n")


# ----------------------------------------------------------------------
# §3.4 Good vs. bad days (discussed in prose, not shown as exhibit)
# ----------------------------------------------------------------------
good = df[df[OUTCOME] >= 7][FEATURES].mean()
bad  = df[df[OUTCOME] <= 5][FEATURES].mean()
compare = pd.DataFrame({
    "good_days_mean": good,
    "bad_days_mean":  bad,
})
compare["diff"] = compare["good_days_mean"] - compare["bad_days_mean"]
compare = compare.sort_values("diff", ascending=False)
compare.round(2).to_csv(OUTPUT_DIR / "good_vs_bad_days.csv")
print("=== Good vs. bad days (prose in §3.4) ===")
print(compare.round(2), "\n")


# ----------------------------------------------------------------------
# §3.5 Temporal trend (Figure 2)
# ----------------------------------------------------------------------
df["day_index"] = np.arange(1, len(df) + 1)
slope, intercept, r, p, se = stats.linregress(df["day_index"], df[OUTCOME])

plt.figure(figsize=(8, 3.5))
plt.plot(df["day_index"], df[OUTCOME], "o-", alpha=.6, label="Overall")
plt.plot(df["day_index"], intercept + slope * df["day_index"], "r--",
         label=f"trend (slope={slope:.3f}, p={p:.3f})")
plt.xlabel("Day index")
plt.ylabel("Overall score")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2_trend.png", dpi=300)
plt.close()

print("=== Temporal trend (Figure 2) ===")
print(f"slope = {slope:.4f} points/day | r = {r:.3f} | p = {p:.4f} | "
      f"predicted change over {len(df)} days = {slope * (len(df)-1):.2f} points")
print(f"\nAll outputs written to: {OUTPUT_DIR.resolve()}/")
"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Alissa Namazbayeva
Date: December 6, 2026

Business Questions:
    1. How does the default rate change as credit scores fall?
    2. Which industries make the bank money, and which lose it?
    3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: I used ChatGPT for project setup guidance
and Python syntax assistance.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ─────────────────────────────────────

DATA_FILE = "data/capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head().to_string())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe().to_string())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nColumn names:")
print(df.columns.tolist())


# Data Quality Observations:
#
# 1. The original dataset contains 5,000 rows and 11 columns.
#
# 2. Column names contain spaces and capital letters.
#
# 3. Application Date has 30 missing values and contains
#    inconsistent date formats and invalid entries such
#    as "TBD", "unknown", and "pending".
#
# 4. Region has 128 missing values.
#
# 5. Credit Score has 91 missing values.
#
# 6. Loan Amount and Profit are stored as text with
#    dollar signs and commas instead of numeric values.
#
# 7. Industry contains inconsistent capitalization,
#    extra spaces, and misspellings such as
#    "Resturants" and "Constrction".
#
# 8. The dataset contains 40 exact duplicate rows.
#
# 9. The Employees column contains three unusual
#    entries of 9,999 employees.
#
# 10. Negative profit values indicate financial losses
#     on individual loans.

# ── 2. CLEAN ────────────────────────────────────

print("\nIndustry categories:")
print(df["Industry"].value_counts())

print("\nStandardized industry categories:")
print(df["Industry"].str.strip().str.title().value_counts())

print("\nRegions:")
print(df["Region"].value_counts())

print("\nLoan statuses:")
print(df["Loan Status"].value_counts())

print("\nUnusual date formats:")

dates = pd.to_datetime(
    df["Application Date"],
    format="mixed",
    errors="coerce"
)

print(df.loc[dates.isna(), "Application Date"].value_counts(dropna=False))

print("\nLargest employee counts:")
print(df["Employees"].nlargest(10))

print("\nSmallest employee counts:")
print(df["Employees"].nsmallest(10))

print("\nSample loan amounts:")
print(df["Loan Amount"].head(10))

print("\nSample profit values:")
print(df["Profit"].head(10))

print("\nNegative profit count:")
print(df["Profit"].str.startswith("-").sum())

# Standardize column names to make them easier to reference.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates to avoid counting loans twice.
df = df.drop_duplicates().copy()

print("Shape after removing duplicates:", df.shape)

# Convert different date formats into a consistent format.
# Invalid dates become NaT so they can be identified.
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

print("Missing or invalid dates:")
print(df["application_date"].isna().sum())

# Remove dollar signs and commas so loan amounts
# can be used in mathematical calculations.
df["loan_amount"] = df["loan_amount"].str.replace(
    "$", "", regex=False
)
df["loan_amount"] = df["loan_amount"].str.replace(
    ",", "", regex=False
).astype(float)

# Convert profit into numeric values while preserving
# negative amounts because they represent default losses.
df["profit"] = df["profit"].str.replace(
    "$", "", regex=False
)
df["profit"] = df["profit"].str.replace(
    ",", "", regex=False
).astype(float)

# Standardize capitalization and remove extra spaces
# so the same industry is grouped together.
df["industry"] = df["industry"].str.strip().str.title()

# Correct spelling errors to prevent duplicate categories.
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print(df["industry"].value_counts())

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nEmployee counts:")
print(df["employees"].nlargest(10))

print("\nUpdated descriptive statistics:")
print(df.describe().to_string())

print("\nCurrent shape:")
print(df.shape)

# Keep missing application dates because these loans
# can still be used for non-date-related calculations.

# Replace missing regions with Unknown to avoid
# losing financial information or guessing locations.
df["region"] = df["region"].fillna("Unknown")

# Leave missing credit scores blank to avoid
# introducing estimated credit scores into the analysis.

# Replace impossible employee counts with missing
# values to prevent inaccurate employee statistics.
df.loc[df["employees"] == 9999, "employees"] = float("nan")

# Verify the cleaning process.
print("\nFinal missing values:")
print(df.isnull().sum())

print("\nRemaining duplicates:")
print(df.duplicated().sum())

print("\nNumber of industries:")
print(df["industry"].nunique())

print("\nMaximum employee count:")
print(df["employees"].max())

print("\nFinal clean shape:")
print(df.shape)

# ── 3. DERIVED COLUMNS ──────────────────────────

# Identify defaulted loans.
df["defaulted"] = (df["loan_status"] == "Default").astype(int)

# Group borrowers by credit score.
df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=[0, 599, 649, 699, 749, 850],
    labels=["Below 600", "600-649", "650-699",
            "700-749", "750+"]
)

# ── 4. DESCRIPTIVE SUMMARY ──────────────────────

print("\nDescriptive statistics (clean):")
print(df.describe().to_string())

print("\nLoan status counts:")
print(df["loan_status"].value_counts())

print("\nCredit score groups:")
print(df["credit_group"].value_counts())

# ── 5. BUSINESS QUESTION 1 ──────────────────────

# How does the default rate change as credit scores fall?

default_rates = df.groupby(
    "credit_group", observed=True
)["defaulted"].mean() * 100

print("\nDefault rate by credit score (%):")
print(default_rates.round(2))

print(f"Below 600: {default_rates.loc['Below 600']:.2f}%")
print(f"750 and above: {default_rates.loc['750+']:.2f}%")

plt.figure(figsize=(9, 5))

default_rates.plot(
    kind="bar",
    color="steelblue",
    edgecolor="black"
)

plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("charts/default_rates.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# Finding: Borrowers with credit scores below 600 had a
# default rate of 27.34%, compared to 3.30% for borrowers
# with credit scores of 750 or higher, indicating the first group (below 600) had more difficulty repaying its loans because 27.34% defaulted, compared to only 3.30% of the second group.

# ── 6. BUSINESS QUESTION 2 ──────────────────────

industry_profit = df.groupby("industry")["profit"].sum()

print("\nTotal profit by industry:")
print(industry_profit.sort_values(ascending=False).round(2))

# Which industries make the bank money, and which lose it?
result = df.groupby("industry")["profit"].sum()

print(result.sort_values(ascending=False).round(2))

plt.figure(figsize=(10, 6))

industry_profit.sort_values().div(1000000).plot(
    kind="barh",
    color="teal",
    edgecolor="black"
)

plt.title("Total Loan Profit by Industry")
plt.xlabel("Total Profit (Millions of Dollars)")
plt.ylabel("Industry")
plt.axvline(0, color="black", linewidth=1)
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("charts/industry_profit.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(10, 6))

industry_profit.sort_values().div(1000000).plot(
    kind="barh",
    color="teal",
    edgecolor="black"
)

plt.title("Total Loan Profit by Industry")
plt.xlabel("Total Profit (Millions of Dollars)")
plt.ylabel("Industry")
plt.axvline(0, color="black", linewidth=1)
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("charts/industry_profit.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# Finding: The tech industry generated the highest profit
# of $1,965,365.72, while the restuarant industry experienced the
# largest loss of $4,605,903.11

# ── 7. BUSINESS QUESTION 3 ──────────────────────


# Do riskier borrowers pay enough extra interest to cover the losses?

risk_summary = df.groupby("credit_group", observed=True).agg(
    average_rate=("interest_rate", "mean"),
    total_profit=("profit", "sum"),
    total_amount=("loan_amount", "sum")
)

print("\nInterest rates and profitability by credit score:")
print(risk_summary.round(2))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

risk_summary["average_rate"].plot(
    kind="bar",
    ax=axes[0],
    color="steelblue",
    edgecolor="black"
)

axes[0].set_title("Average Interest Rate by Credit Score")
axes[0].set_xlabel("Credit Score Range")
axes[0].set_ylabel("Average Interest Rate (%)")
axes[0].tick_params(axis="x", rotation=30)
axes[0].grid(axis="y", alpha=0.3)

risk_summary["total_profit"].div(1000000).plot(
    kind="bar",
    ax=axes[1],
    color="teal",
    edgecolor="black"
)

axes[1].set_title("Total Profit by Credit Score")
axes[1].set_xlabel("Credit Score Range")
axes[1].set_ylabel("Total Profit (Millions of Dollars)")
axes[1].tick_params(axis="x", rotation=30)
axes[1].axhline(0, color="black", linewidth=1)
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("charts/risk_summary.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()


# Finding: Borrowers with credit scores below 600 had an
# average interest rate of 14.38% and generated a loss
# of $1,480,853.75, indicating that Despite the higher average interest rate of 14.38%, the bank still experienced a net loss of $1,480,853.75 on those loans so far.

# ── 8. SAVE CLEAN DATA ──────────────────────────

# Save the cleaned dataset without the index column.
df.to_csv("data/clean_data.csv", index=False)

print("\nClean data saved to data/clean_data.csv")
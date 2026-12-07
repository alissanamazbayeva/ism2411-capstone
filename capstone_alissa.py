"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Alissa Namazbayeva
Date: December 6, 2026

Business Questions:
  1.
  2.
  3.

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


# ── 4. DESCRIPTIVE SUMMARY ──────────────────────


# ── 5. BUSINESS QUESTION 1 ──────────────────────


# ── 6. BUSINESS QUESTION 2 ──────────────────────


# ── 7. BUSINESS QUESTION 3 ──────────────────────


# ── 8. SAVE CLEAN DATA ──────────────────────────

# Save the cleaned dataset without the index column.
df.to_csv("data/clean_data.csv", index=False)

print("\nClean data saved to data/clean_data.csv")
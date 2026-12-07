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

# ── 3. DERIVED COLUMNS ──────────────────────────


# ── 4. DESCRIPTIVE SUMMARY ──────────────────────


# ── 5. BUSINESS QUESTION 1 ──────────────────────


# ── 6. BUSINESS QUESTION 2 ──────────────────────


# ── 7. BUSINESS QUESTION 3 ──────────────────────


# ── 8. SAVE CLEAN DATA ──────────────────────────
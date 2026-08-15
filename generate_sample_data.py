"""
Generates a SYNTHETIC dataset shaped exactly like the real Kaggle
'Credit Card Fraud Detection' dataset (Time, V1-V28, Amount, Class),
so the training pipeline can be demoed/tested without the real file.

For your actual internship submission, download the real dataset from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and place it as data/creditcard.csv — train_model.py will use it
automatically if present, and fall back to this synthetic data otherwise.
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_NORMAL = 20000
N_FRAUD = 100  # keeps it realistically imbalanced (~0.5%)

def make_rows(n, fraud=False):
    data = {}
    data["Time"] = np.random.randint(0, 172792, n)
    # V1-V28: PCA components. Fraud rows get shifted means/variances
    # so a model can actually learn a separating pattern.
    for i in range(1, 29):
        if fraud:
            mean = np.random.uniform(-3, 3)
            std = np.random.uniform(1, 3)
        else:
            mean = 0
            std = 1
        data[f"V{i}"] = np.random.normal(mean, std, n)
    if fraud:
        data["Amount"] = np.round(np.random.exponential(250, n), 2)
    else:
        data["Amount"] = np.round(np.random.exponential(60, n), 2)
    data["Class"] = 1 if fraud else 0
    return pd.DataFrame(data)

df = pd.concat([make_rows(N_NORMAL, fraud=False), make_rows(N_FRAUD, fraud=True)], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

os.makedirs("data", exist_ok=True)
df.to_csv("data/creditcard_synthetic.csv", index=False)
print(f"Synthetic dataset created: {len(df)} rows, {df['Class'].sum()} fraud ({df['Class'].mean()*100:.2f}%)")

""" RFM feature engineering as a SageMaker processing job """

import os
import joblib
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

IN_DIR = "/opt/ml/processing/input"
OUT_DIR = "/opt/ml/processing/output"

def clean_transactions(retail):
    """ Dropping null CustomerID, cancellations, non-positive qty/price. """

    # NULL values handle

    print(retail.isnull().sum())
    print((retail.isnull().mean() * 100).round(2))

    # Cleaning, recording each step

    audit = [("raw", len(retail))]

    clean = retail.dropna(subset = ["CustomerID"])
    audit.append(("after removing null Customer ID", len(clean)))

    ## Removing cancellations by working identifying the InvoiceNo that starts with "C".

    mask = (clean["InvoiceNo"].astype(str)).str.startswith("C")
    clean = clean[~mask]
    audit.append(("after removing cancellations", len(clean)))

    ## Removing non-positive quantity and prices.

    clean = clean[(clean["Quantity"] > 0) & (clean["UnitPrice"] > 0)]
    audit.append(("after removing non-positive qty/price", len(clean)))

    clean = clean.reset_index(drop=True).copy()
    clean["CustomerID"] = clean["CustomerID"].astype(int)
    # 4. Audit trail

    start = audit[0][1]

    for step, n in audit:
        print(f"{step:45s} {n:>7,d} ({n / start * 100:5.1f}%)")
    
    return clean

def build_rfm(clean):
    """ Recency / Frequency / Monetary per customer. """
    clean["Amount"] = clean["Quantity"] * clean["UnitPrice"]

    monetary = clean.groupby("CustomerID")["Amount"].sum().reset_index()
    monetary.columns = ["CustomerID", "Monetary"]

    # Two candidate definition of "frequency"

    freq_lines = clean.groupby("CustomerID")["InvoiceNo"].count()      # count of rows
    freq_orders = clean.groupby("CustomerID")["InvoiceNo"].nunique()   # count of distinct rows

    compare = pd.DataFrame({"lines": freq_lines,  "orders": freq_orders})
    compare["items_per_order"] = compare["lines"] / compare["orders"]

    # print(compare.head(10))
    # print("\nMean items per order: ", compare["items_per_order"].mean().round(2))

    frequency = freq_orders.reset_index()
    frequency.columns = ["CustomerID", "Frequency"]

    main_df = monetary.merge(frequency, on="CustomerID", how="inner")

    print(main_df.shape)
    print(main_df.head())

    reference_date = clean["InvoiceDate"].max() + pd.Timedelta(days=1)
    print("reference date: ", reference_date)

    last_purchase = clean.groupby("CustomerID")["InvoiceDate"].max()
    recency = (reference_date - last_purchase).dt.days

    recency = recency.reset_index()
    recency.columns = ["CustomerID", "Recency"]

    rfm = main_df.merge(recency, on="CustomerID", how="inner")
    rfm = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]]
    print(rfm.shape)
    print(rfm.head())

    return rfm

def scale_features(rfm):
    """ 
    Logarithmin progression first and then standardizing.
    Returns the scaled X and learned scaler object for storing. 
    """

    # 1. Measuring the skewness before
    for col in ["Recency", "Frequency", "Monetary"]:
        print(f"{col:10s} skew before: {rfm[col].skew():7.2f}")

    # 2. log-transform the skewed columns
    rfm_log = rfm.copy()
    for col in ["Recency", "Frequency", "Monetary"]:
        rfm_log[col] = np.log1p(rfm[col])

    for col in ["Recency", "Frequency", "Monetary"]:
        print(f"{col:10s} skew after: {rfm_log[col].skew():7.2f}")
        
    # 3. Standardize
    from sklearn.preprocessing import StandardScaler

    features = rfm_log[["Recency", "Frequency", "Monetary"]]
    scaler = StandardScaler()
    X_rfm = scaler.fit_transform(features)

    print("shape:", X_rfm.shape)
    print("mean :", X_rfm.mean(axis=0).round(6))
    print("std  :", X_rfm.std(axis=0).round(6))

    return X_rfm, scaler

def main():
    # Not hardcoding the file name, due to the case senstive file name error that I encountered
    print("input dir contains: ", os.listdir(IN_DIR))
    csv_path = glob.glob(os.path.join(IN_DIR, "*.csv"))[0]
    print("reading: ", csv_path)
    retail = pd.read_csv(
            csv_path,
            encoding="ISO-8859-1"
        )

    retail["InvoiceDate"] = pd.to_datetime(
        retail["InvoiceDate"], format="%d-%m-%Y %H:%M"
    )
    print(f"read {len(retail):,} rows")

    clean = clean_transactions(retail)
    print(f"cleaned to {len(clean):,} rows")

    rfm = build_rfm(clean)
    print(f"built RFM for {len(rfm):,} customers")

    X, scaler = scale_features(rfm)
    print(f"scaled features: {X.shape}")

    rfm.to_csv(os.path.join(OUT_DIR, "rfm.csv"), index=False)
    np.savetxt(os.path.join(OUT_DIR, "rfm_scaled.csv"), X, delimiter=",")
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))
    print("wrote outputs")

if __name__ == "__main__":
    main()



import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Paths
# ----------------------------
ORDERS_PATH = "data/olist_orders_dataset.csv"
CUSTOMERS_PATH = "data/olist_customers_dataset.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------
# Load data
# ----------------------------
orders = pd.read_csv(
    ORDERS_PATH,
    parse_dates=[
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
    ]
)

customers = pd.read_csv(CUSTOMERS_PATH)

# Merge customer_unique_id for cohort retention
df = orders.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left")

# Keep only orders with purchase timestamp
df = df.dropna(subset=["order_purchase_timestamp", "customer_unique_id"]).copy()

# ----------------------------
# Funnel Analysis (SQL-style)
# Stages:
# 1) Purchased: order_purchase_timestamp not null
# 2) Approved: order_approved_at not null
# 3) Shipped: order_delivered_carrier_date not null
# 4) Delivered: order_delivered_customer_date not null
# ----------------------------
stages = [
    ("Purchased", df["order_purchase_timestamp"].notna()),
    ("Approved", df["order_approved_at"].notna()),
    ("Shipped", df["order_delivered_carrier_date"].notna()),
    ("Delivered", df["order_delivered_customer_date"].notna()),
]

stage_counts = []
for name, mask in stages:
    stage_counts.append((name, int(mask.sum())))

funnel = pd.DataFrame(stage_counts, columns=["stage", "orders"])
funnel["conversion_from_previous"] = funnel["orders"] / funnel["orders"].shift(1)
funnel.loc[0, "conversion_from_previous"] = 1.0
funnel["conversion_from_start"] = funnel["orders"] / funnel.loc[0, "orders"]

# Drop-off between stages
funnel["drop_off"] = funnel["orders"].shift(1) - funnel["orders"]
funnel.loc[0, "drop_off"] = 0

# Save funnel table
funnel.to_csv(os.path.join(OUT_DIR, "funnel_table.csv"), index=False)

# Plot funnel (bar + conversion labels)
plt.figure(figsize=(9, 4.5))
plt.bar(funnel["stage"], funnel["orders"])
plt.title("Olist Order Funnel (Counts)")
plt.ylabel("Orders")

for i, row in funnel.iterrows():
    plt.text(i, row["orders"], f"{row['orders']:,}\n({row['conversion_from_start']*100:.1f}%)",
             ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "funnel_plot.png"))
plt.close()

# ----------------------------
# Cohort Retention (monthly)
# Cohort = month of first purchase per customer_unique_id
# Retention = active customers in month k / cohort size
# ----------------------------
df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()

# First purchase month per customer
first_purchase = df.groupby("customer_unique_id")["purchase_month"].min().rename("cohort_month")
df = df.join(first_purchase, on="customer_unique_id")

# Cohort index = months since cohort start
def month_diff(a, b):
    return (a.dt.year - b.dt.year) * 12 + (a.dt.month - b.dt.month)

df["cohort_index"] = month_diff(df["purchase_month"], df["cohort_month"]) + 1

# Keep first 12 months for a clean heatmap
df = df[df["cohort_index"].between(1, 12)].copy()

cohort_counts = (
    df.groupby(["cohort_month", "cohort_index"])["customer_unique_id"]
      .nunique()
      .reset_index(name="active_customers")
)

cohort_sizes = (
    df.groupby("cohort_month")["customer_unique_id"]
      .nunique()
      .rename("cohort_size")
      .reset_index()
)

cohort = cohort_counts.merge(cohort_sizes, on="cohort_month", how="left")
cohort["retention"] = cohort["active_customers"] / cohort["cohort_size"]

# Pivot to matrix (rows=cohort_month, cols=cohort_index)
retention_matrix = cohort.pivot(index="cohort_month", columns="cohort_index", values="retention").fillna(0)

# Save retention table
retention_matrix.to_csv(os.path.join(OUT_DIR, "retention_matrix.csv"))

# Plot heatmap with matplotlib (no seaborn)
plt.figure(figsize=(10, 5))
plt.imshow(retention_matrix.values, aspect="auto")
plt.title("Cohort Retention Heatmap (Monthly)")
plt.xlabel("Cohort Month Index")
plt.ylabel("Cohort Month")

# Axis labels
plt.xticks(
    ticks=np.arange(retention_matrix.shape[1]),
    labels=[str(c) for c in retention_matrix.columns]
)
plt.yticks(
    ticks=np.arange(retention_matrix.shape[0]),
    labels=[pd.to_datetime(d).strftime("%Y-%m") for d in retention_matrix.index]
)

# Add values (percent) on cells (keep readable: only show first 6 columns)
max_cols_to_annotate = min(6, retention_matrix.shape[1])
for i in range(retention_matrix.shape[0]):
    for j in range(max_cols_to_annotate):
        val = retention_matrix.values[i, j]
        plt.text(j, i, f"{val*100:.0f}%", ha="center", va="center", fontsize=8)

plt.colorbar(label="Retention Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "retention_heatmap.png"))
plt.close()

# ----------------------------
# Print a clean summary
# ----------------------------
print("✅ Project 3 Completed")
print(f"Saved: {OUT_DIR}/funnel_table.csv")
print(f"Saved: {OUT_DIR}/funnel_plot.png")
print(f"Saved: {OUT_DIR}/retention_matrix.csv")
print(f"Saved: {OUT_DIR}/retention_heatmap.png")

print("\nTop Funnel Summary:")
print(funnel.to_string(index=False))

# Helpful “talk track” stats
overall_delivery_rate = funnel.loc[funnel["stage"] == "Delivered", "conversion_from_start"].iloc[0]
print(f"\nOverall Purchase → Delivered conversion: {overall_delivery_rate*100:.2f}%")

# Biggest drop-off stage
drop_row = funnel.iloc[1:].sort_values("drop_off", ascending=False).head(1)
if not drop_row.empty:
    stage = drop_row["stage"].iloc[0]
    drop = int(drop_row["drop_off"].iloc[0])
    print(f"Biggest drop-off occurs before '{stage}': {drop:,} orders")
    
    

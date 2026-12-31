# Data notes

Reference for the base table built by `src/data_prep.py`. Paths are relative to the repository root.

## Analytical base table

`data/processed/olist_orders_abt.csv` has **one row per order** (99,441 rows, 34 columns). Items, payments and reviews are aggregated to order level before joining, because joining them directly repeats rows and overstates revenue. The script stops if the row count, item count, or price, freight and payment totals differ from the raw files.

CSV does not store data types, so load it like this:

```python
import pandas as pd

orders = pd.read_csv(
    "data/processed/olist_orders_abt.csv",  # from a notebook: "../data/processed/..."
    dtype={"customer_zip_code_prefix": str, "is_late": "boolean", "has_review_comment": "boolean"},
    parse_dates=[
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date", "review_creation_date",
    ],
)
```

### Key definitions

| Column | Definition |
|---|---|
| `customer_unique_id` | The person. Use this for customer counts; `customer_id` is new for every order. |
| `customer_order_number`, `customer_total_orders` | Position and total of the person's orders, any status |
| `items_value`, `freight_value`, `order_value` | Item prices, freight, and their sum (BRL) |
| `payment_value` | Total paid; can differ slightly from `order_value` |
| `main_category`, `main_payment_type` | Category or payment type with the highest value in the order |
| `review_score` | Score of the most recently answered review |
| `delivery_days` | Days from purchase to delivery |
| `days_vs_estimate`, `is_late` | Calendar days after (+) or before (-) the estimate; late means after the estimated date |
| `has_date_anomaly` | Shipped before purchase or approval, or delivered before shipped |

## Data quality notes

| Issue | Size | Handling |
|---|---|---|
| Partial months at both ends | 329 orders in 2016 (none in November), 20 after August 2018 | Kept; use January 2017 to August 2018 for trends |
| Daily orders fall sharply in the last days of August 2018 | 256 on 20 Aug, 14 on 29 Aug | Kept; treat the end of August with caution |
| Orders without items | 775, nearly all unavailable or canceled | Kept; item values null |
| Orders without payment / review | 1 / 768 | Kept; values null |
| Orders with several reviews | 547 | Latest review kept |
| Dates out of sequence | 1,382 orders | Flagged in `has_date_anomaly` |
| Delivered orders with no delivery date | 8 | Kept; delivery metrics null |
| Payment differs from item + freight total | 303 orders, 249 by more than R$1 | Both values kept |
| Products without a category | 610 | Labeled `unknown` |
| Categories without an English translation | 2 (13 products) | Translated in the script |
| Exact duplicate geolocation rows | 261,831 of 1,000,163 | Table not joined; it has many rows per zip prefix |

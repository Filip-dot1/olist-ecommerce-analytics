"""Inspect the raw Olist CSVs and build an order-level analytical base table.

Usage (from anywhere):
    python src/data_prep.py                  # inspect + build
    python src/data_prep.py --inspect-only   # print the data quality report only

Output: data/processed/olist_orders_abt.csv, one row per order_id.

Why order level? Items, payments and reviews can each have several rows per
order. Joining them directly multiplies rows and inflates revenue, so each is
aggregated to one row per order before the join.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_FILE = ROOT / "data" / "processed" / "olist_orders_abt.csv"

FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

# Expected unique key of each table (geolocation has none).
KEYS = {
    "customers": ["customer_id"],
    "items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "reviews": ["review_id", "order_id"],
    "orders": ["order_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "translation": ["product_category_name"],
}

DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"],
}

# Zip prefixes are identifiers: reading them as numbers drops leading zeros.
ZIP_COLUMNS = {
    "customer_zip_code_prefix": str,
    "seller_zip_code_prefix": str,
    "geolocation_zip_code_prefix": str,
}

# Two categories are missing from the translation file; these are our own.
EXTRA_TRANSLATIONS = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_food_preparers",
}


def load_raw():
    """Read every raw CSV into a dict of DataFrames."""
    missing = [name for name in FILES.values() if not (RAW_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing from {RAW_DIR}: {', '.join(missing)}")
    return {
        # utf-8-sig strips the byte-order mark at the start of the translation file
        name: pd.read_csv(
            RAW_DIR / filename,
            dtype=ZIP_COLUMNS,
            parse_dates=DATE_COLUMNS.get(name, []),
            encoding="utf-8-sig",
        )
        for name, filename in FILES.items()
    }


def inspect(raw):
    """Print shape, nulls, duplicates, date range and cross-table checks."""
    print("=" * 70 + "\nRAW TABLES\n" + "=" * 70)
    for name, df in raw.items():
        print(f"\n{name}: {len(df):,} rows x {df.shape[1]} columns")
        print(f"  fully duplicated rows: {df.duplicated().sum():,}")
        if name in KEYS:
            print(f"  duplicate keys {KEYS[name]}: {df.duplicated(KEYS[name]).sum():,}")
        nulls = df.isna().sum()
        for column, count in nulls[nulls > 0].items():
            print(f"  nulls in {column}: {count:,} ({count / len(df):.1%})")

    orders, items = raw["orders"], raw["items"]
    payments, reviews = raw["payments"], raw["reviews"]
    purchased = orders["order_purchase_timestamp"]
    approved = orders["order_approved_at"]
    shipped = orders["order_delivered_carrier_date"]
    delivered = orders["order_delivered_customer_date"]
    is_delivered = orders["order_status"] == "delivered"
    customers_per_person = raw["customers"].groupby("customer_unique_id").size()

    print("\n" + "=" * 70 + "\nCROSS-TABLE CHECKS\n" + "=" * 70)
    print(f"\nPurchase dates: {purchased.min()} to {purchased.max()}")
    print("\nOrders per month:")
    print(purchased.dt.strftime("%Y-%m").value_counts().sort_index().to_string())
    print("\nOrder status:")
    print(orders["order_status"].value_counts().to_string())

    checks = {
        "unique people (customer_unique_id)": len(customers_per_person),
        "people with more than one order": (customers_per_person > 1).sum(),
        "orders without items": (~orders["order_id"].isin(items["order_id"])).sum(),
        "orders without payment": (~orders["order_id"].isin(payments["order_id"])).sum(),
        "orders without review": (~orders["order_id"].isin(reviews["order_id"])).sum(),
        "orders with several items": (items.groupby("order_id").size() > 1).sum(),
        "orders with several payments": (payments.groupby("order_id").size() > 1).sum(),
        "orders with several reviews": (reviews.groupby("order_id").size() > 1).sum(),
        "review_ids shared by several orders": (reviews.groupby("review_id").size() > 1).sum(),
        "delivered orders without delivery date": (is_delivered & delivered.isna()).sum(),
        "undelivered status with delivery date": (~is_delivered & delivered.notna()).sum(),
        "shipped before purchase": (shipped < purchased).sum(),
        "shipped before approval": (shipped < approved).sum(),
        "delivered before shipped": (delivered < shipped).sum(),
    }
    print("\nIntegrity:")
    for label, value in checks.items():
        print(f"  {label}: {value:,}")


def aggregate_items(items, products, translation):
    """Collapse order items to one row per order."""
    english = translation.set_index("product_category_name")[
        "product_category_name_english"
    ].to_dict()
    english.update(EXTRA_TRANSLATIONS)

    products = products[["product_id", "product_category_name"]].copy()
    products["category"] = (
        products["product_category_name"]
        .map(english)
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    items = items.merge(
        products[["product_id", "category"]],
        on="product_id", how="left", validate="many_to_one",
    )

    totals = items.groupby("order_id").agg(
        item_count=("order_item_id", "size"),
        distinct_products=("product_id", "nunique"),
        distinct_sellers=("seller_id", "nunique"),
        distinct_categories=("category", "nunique"),
        items_value=("price", "sum"),
        freight_value=("freight_value", "sum"),
    )
    totals = totals.round({"items_value": 2, "freight_value": 2})
    totals["order_value"] = (totals["items_value"] + totals["freight_value"]).round(2)

    # "Main" = the category with the highest item value in the order.
    main_category = _largest_group(items, "category", "price", "main_category")
    return totals.join(main_category).reset_index()


def aggregate_payments(payments):
    """Collapse payments to one row per order."""
    totals = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        payment_type_count=("payment_type", "nunique"),
        max_installments=("payment_installments", "max"),
    )
    totals["payment_value"] = totals["payment_value"].round(2)
    main_type = _largest_group(
        payments, "payment_type", "payment_value", "main_payment_type"
    )
    return totals.join(main_type).reset_index()


def aggregate_reviews(reviews):
    """Keep the most recently answered review of each order."""
    reviews = reviews.sort_values(
        ["order_id", "review_answer_timestamp", "review_creation_date", "review_id"]
    )
    latest = reviews.drop_duplicates("order_id", keep="last")[
        ["order_id", "review_score", "review_creation_date", "review_comment_message"]
    ].copy()
    latest["has_review_comment"] = latest.pop("review_comment_message").notna()
    return latest


def _largest_group(df, group, value, name):
    """Per order, the `group` label with the largest summed `value` (ties: A-Z)."""
    sums = df.groupby(["order_id", group], as_index=False)[value].sum()
    sums = sums.sort_values(["order_id", value, group], ascending=[True, False, True])
    return sums.drop_duplicates("order_id").set_index("order_id")[group].rename(name)


def add_features(df):
    """Add delivery, data quality and customer-level columns."""
    purchased = df["order_purchase_timestamp"]
    shipped = df["order_delivered_carrier_date"]
    delivered = df["order_delivered_customer_date"]
    estimated = df["order_estimated_delivery_date"]

    df["purchase_month"] = purchased.dt.strftime("%Y-%m")
    df["delivery_days"] = ((delivered - purchased).dt.total_seconds() / 86400).round(2)
    # Estimates are stored as midnight, so compare calendar dates: an order that
    # arrives on the estimated day is on time. Positive = late, negative = early.
    df["days_vs_estimate"] = (delivered.dt.normalize() - estimated.dt.normalize()).dt.days
    df["is_late"] = (df["days_vs_estimate"] > 0).astype("boolean")
    df.loc[delivered.isna(), "is_late"] = pd.NA

    df["has_date_anomaly"] = (
        (shipped < purchased)
        | (shipped < df["order_approved_at"])
        | (delivered < shipped)
    )

    # customer_id is new for every order; customer_unique_id identifies the person.
    # Both columns count orders of any status, including canceled ones.
    df = df.sort_values(["customer_unique_id", "order_purchase_timestamp", "order_id"])
    by_person = df.groupby("customer_unique_id")
    df["customer_order_number"] = by_person.cumcount() + 1
    df["customer_total_orders"] = by_person["order_id"].transform("size")
    return df


def build_abt(raw):
    """Join everything onto orders, keeping exactly one row per order."""
    df = raw["orders"].merge(
        raw["customers"], on="customer_id", how="left", validate="one_to_one"
    )
    for part in (
        aggregate_items(raw["items"], raw["products"], raw["translation"]),
        aggregate_payments(raw["payments"]),
        aggregate_reviews(raw["reviews"]),
    ):
        df = df.merge(part, on="order_id", how="left", validate="one_to_one")

    # No matching items is a true zero for the count; values stay null.
    df["item_count"] = df["item_count"].fillna(0).astype(int)
    for column in ("distinct_products", "distinct_sellers", "distinct_categories",
                   "payment_type_count", "max_installments", "review_score"):
        df[column] = df[column].astype("Int64")
    df["has_review_comment"] = df["has_review_comment"].astype("boolean")

    df = add_features(df)
    df = df.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)
    first = ["order_id", "customer_unique_id", "customer_id"]
    return df[first + [c for c in df.columns if c not in first]]


def validate_abt(abt, raw):
    """Stop if the joins lost or duplicated orders or money."""
    def check(condition, message):
        if not condition:
            raise ValueError(f"Validation failed: {message}")

    items, payments = raw["items"], raw["payments"]
    check(len(abt) == len(raw["orders"]), "row count differs from orders")
    check(abt["order_id"].is_unique, "order_id is not unique")
    check(abt["customer_unique_id"].notna().all(), "orders without a customer")
    check(abt["item_count"].sum() == len(items), "item count changed")
    for column, expected in {
        "items_value": items["price"].sum(),
        "freight_value": items["freight_value"].sum(),
        "payment_value": payments["payment_value"].sum(),
    }.items():
        check(abs(abt[column].sum() - expected) < 0.01, f"{column} total changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inspect-only", action="store_true",
                        help="print the data quality report without building the table")
    args = parser.parse_args()

    raw = load_raw()
    inspect(raw)
    if args.inspect_only:
        return

    abt = build_abt(raw)
    validate_abt(abt, raw)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    # One explicit format, so every date column reads back as a date.
    abt.to_csv(OUTPUT_FILE, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"\nSaved {len(abt):,} rows x {abt.shape[1]} columns to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

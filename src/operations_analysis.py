"""Delivery delay vs. review score, and a Pareto audit of categories and sellers.

Usage (run src/data_prep.py first):
    python src/operations_analysis.py

Outputs:
    reports/figures/delivery_vs_reviews.png
    reports/figures/pareto_categories.png
    reports/category_audit.csv
    reports/seller_audit.csv

Only delivered orders are analyzed. Revenue is item price plus freight. The
Pareto audit reads the raw item file because the base table is order level and
does not say which seller or category each item belongs to.
"""

import matplotlib

matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_prep import EXTRA_TRANSLATIONS, FILES, OUTPUT_FILE, RAW_DIR, ROOT

FIGURES_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"

# Upper edges in days vs. estimate (negative = early), with display labels.
DELAY_BINS = [-np.inf, -21, -14, -7, -1, 0, 3, 7, 14, np.inf]
DELAY_LABELS = ["21+", "14-20", "7-13", "1-6", "0", "1-3", "4-7", "8-14", "15+"]
FIRST_LATE_BIN = 5

PARETO_SHARE = 80
# Below this many reviewed orders, a 1-star rate is too noisy to rank.
MIN_REVIEWS = 100

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def load_orders():
    """Return delivered orders from the base table."""
    if not OUTPUT_FILE.exists():
        raise FileNotFoundError(f"{OUTPUT_FILE} not found. Run src/data_prep.py first.")
    orders = pd.read_csv(
        OUTPUT_FILE,
        usecols=["order_id", "order_status", "order_delivered_customer_date",
                 "days_vs_estimate", "review_score", "review_creation_date", "order_value"],
        parse_dates=["order_delivered_customer_date", "review_creation_date"],
    )
    return orders[orders["order_status"] == "delivered"].copy()


# --- Delivery delay vs. reviews ----------------------------------------------

def reviewed_deliveries(orders):
    """Delivered orders that have both a delivery date and a review."""
    df = orders.dropna(subset=["days_vs_estimate", "review_score"]).copy()
    df["one_star"] = df["review_score"] == 1
    df["late"] = df["days_vs_estimate"] > 0
    df["delay_group"] = pd.cut(df["days_vs_estimate"], DELAY_BINS, labels=DELAY_LABELS)
    df["reviewed_before_arrival"] = (
        df["review_creation_date"] < df["order_delivered_customer_date"].dt.normalize()
    )
    return df


def review_stats(df, by):
    return df.groupby(by, observed=False).agg(
        orders=("one_star", "size"),
        avg_score=("review_score", "mean"),
        one_star_pct=("one_star", lambda s: s.mean() * 100),
        reviewed_before_arrival_pct=("reviewed_before_arrival", lambda s: s.mean() * 100),
    )


def style_axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=INK)
    ax.set_axisbelow(True)


def plot_delivery(groups, by_late, path):
    x = np.arange(len(groups))
    colors = [ORANGE if i >= FIRST_LATE_BIN else BLUE for i in x]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    top.plot(x, groups["avg_score"], color=MUTED, linewidth=2, zorder=2)
    top.scatter(x, groups["avg_score"], color=colors, s=90, edgecolor="white",
                linewidth=2, zorder=3)
    for position, value in zip(x, groups["avg_score"]):
        top.text(position, value + 0.22, f"{value:.2f}", ha="center", fontsize=10, color=INK)
    top.set_ylim(1, 5)
    top.set_yticks(range(1, 6))
    top.set_title("Average review score (1-5)", loc="left", fontsize=12, color=INK)

    bottom.bar(x, groups["one_star_pct"], color=colors, width=0.7)
    for position, value in zip(x, groups["one_star_pct"]):
        bottom.text(position, value + 1.2, f"{value:.1f}%", ha="center", fontsize=10, color=INK)
    bottom.set_ylim(0, groups["one_star_pct"].max() * 1.15)
    bottom.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    bottom.set_title("Share of 1-star reviews", loc="left", fontsize=12, color=INK)
    bottom.set_xticks(x, [f"{label}\nn={count:,}" for label, count in
                          zip(groups.index, groups["orders"])])
    bottom.set_xlabel("Days early  |  0 = on the estimated day  |  Days late",
                      fontsize=11, color=MUTED, labelpad=8)

    for ax in (top, bottom):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.axvline(FIRST_LATE_BIN - 0.5, color=MUTED, linewidth=0.8, linestyle=(0, (4, 4)))
        style_axis(ax)
    top.text(FIRST_LATE_BIN - 0.58, 1.15, "Early or on time", ha="right", color=MUTED, fontsize=10)
    top.text(FIRST_LATE_BIN - 0.42, 1.15, "Late", ha="left", color=MUTED, fontsize=10)

    on_time, late = by_late.loc[False], by_late.loc[True]
    fig.suptitle(
        f"Late orders get 1-star reviews {late['one_star_pct'] / on_time['one_star_pct']:.0f} "
        "times as often as on-time orders",
        x=0.015, ha="left", fontsize=16, fontweight="bold", color=INK,
    )
    fig.text(0.015, 0.925, f"{late['one_star_pct']:.1f}% vs {on_time['one_star_pct']:.1f}%. "
             f"{groups['orders'].sum():,.0f} delivered orders with a review, grouped by actual "
             "vs. estimated delivery date.", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=2)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# --- Pareto audit ------------------------------------------------------------

def load_items(orders):
    """Delivered items with revenue, English category and the order's review."""
    items = pd.read_csv(RAW_DIR / FILES["items"],
                        usecols=["order_id", "product_id", "seller_id", "price", "freight_value"])
    products = pd.read_csv(RAW_DIR / FILES["products"],
                           usecols=["product_id", "product_category_name"])
    translation = pd.read_csv(RAW_DIR / FILES["translation"], encoding="utf-8-sig")
    english = dict(zip(translation["product_category_name"],
                       translation["product_category_name_english"])) | EXTRA_TRANSLATIONS

    items = items.merge(products, on="product_id", how="left", validate="many_to_one")
    portuguese = items.pop("product_category_name")
    items["category"] = portuguese.map(english).fillna(portuguese).fillna("unknown")
    items["revenue"] = items["price"] + items["freight_value"]
    items = items.merge(orders[["order_id", "review_score", "days_vs_estimate"]],
                        on="order_id", how="inner", validate="many_to_one")
    if abs(items["revenue"].sum() - orders["order_value"].sum()) > 0.01:
        raise ValueError("Item revenue does not match the base table")
    return items


def audit(items, key):
    """Revenue and 1-star reviews per category or seller, highest revenue first.

    Reviews belong to orders, not items, so a review counts once for every
    category or seller in its order.
    """
    per_order = items.drop_duplicates(["order_id", key]).dropna(subset=["review_score"])
    per_order = per_order.assign(
        one_star=per_order["review_score"] == 1, late=per_order["days_vs_estimate"] > 0
    )
    reviews = per_order.groupby(key).agg(
        reviewed_orders=("one_star", "size"),
        one_star_reviews=("one_star", "sum"),
        avg_score=("review_score", "mean"),
        late_pct=("late", lambda s: s.mean() * 100),
    )
    on_time = per_order[~per_order["late"]].groupby(key)["one_star"].mean() * 100

    table = items.groupby(key).agg(revenue_brl=("revenue", "sum")).join(reviews)
    counts = ["reviewed_orders", "one_star_reviews"]
    table[counts] = table[counts].fillna(0).astype(int)
    table["one_star_pct"] = table["one_star_reviews"] / table["reviewed_orders"] * 100
    table["one_star_pct_on_time"] = on_time
    # 1-star reviews beyond what this volume would get at the overall rate.
    overall = table["one_star_reviews"].sum() / table["reviewed_orders"].sum()
    table["excess_one_stars"] = table["one_star_reviews"] - table["reviewed_orders"] * overall

    for value, name in (("one_star_reviews", "one_star"), ("revenue_brl", "revenue")):
        table = table.sort_values(value, ascending=False, kind="stable")
        table[f"{name}_share"] = table[value] / table[value].sum() * 100
        table[f"{name}_cum_share"] = table[f"{name}_share"].cumsum()
        # In the vital few if the entities ranked above it do not yet reach 80%.
        before = table[f"{name}_cum_share"] - table[f"{name}_share"]
        table[f"in_{name}_80"] = before < PARETO_SHARE
    return table


def plot_pareto(categories, sellers, path):
    shown = categories[categories["in_revenue_80"]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 10), width_ratios=[1.45, 1])

    y = np.arange(len(shown))
    for offset, column, color, label in (
        (-0.2, "revenue_share", BLUE, "Revenue"),
        (0.2, "one_star_share", ORANGE, "1-star reviews"),
    ):
        left.barh(y + offset, shown[column], 0.36, color=color, label=label)
    top = shown[["revenue_share", "one_star_share"]].to_numpy().max()
    columns = ((top * 1.13, "Cumulative\nrevenue", "revenue_cum_share", "{:.0f}%"),
               (top * 1.31, "1-star\nrate", "one_star_pct", "{:.1f}%"))
    for x, title, column, fmt in columns:
        left.text(x, -0.75, title, ha="center", va="bottom", fontsize=10, color=MUTED)
        for position, value in zip(y, shown[column]):
            left.text(x, position, fmt.format(value), ha="center", va="center",
                      fontsize=10, color=INK)
    left.set_yticks(y, [name.replace("_", " ") for name in shown.index])
    left.set_ylim(len(shown) - 0.4, -0.6)
    left.set_xlim(0, top * 1.4)
    left.set_xticks(np.arange(0, top + 0.1, 2))
    left.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    left.grid(axis="x", color=GRID, linewidth=0.8)
    left.set_title(f"The {len(shown)} categories behind {PARETO_SHARE}% of revenue: share of total",
                   loc="left", fontsize=12, color=INK, pad=42)

    for value, color, label, label_y in (("revenue_brl", BLUE, "Revenue", 56),
                                         ("one_star_reviews", ORANGE, "1-star reviews", 50)):
        ranked = sellers[value].sort_values(ascending=False)
        curve = np.append(0, ranked.cumsum() / ranked.sum() * 100)
        share = np.linspace(0, 100, len(curve))
        count = int(np.argmax(curve >= PARETO_SHARE))
        right.plot(share, curve, color=color, linewidth=2)
        right.scatter(share[count], curve[count], color=color, s=80,
                      edgecolor="white", linewidth=2, zorder=3)
        right.scatter(34, label_y, color=color, s=80, zorder=3)
        right.text(37, label_y, f"{label}: {count:,} sellers ({share[count]:.0f}%) "
                   f"make {PARETO_SHARE}%", fontsize=11, color=INK, va="center")
    right.set_xlim(0, 100)
    right.set_ylim(0, 102)
    for axis in (right.xaxis, right.yaxis):
        axis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    right.grid(color=GRID, linewidth=0.8)
    right.set_xlabel("% of sellers, each curve ranked from highest to lowest",
                     fontsize=11, color=MUTED, labelpad=8)
    right.set_title("Sellers: cumulative share of total", loc="left", fontsize=12,
                    color=INK, pad=42)

    for ax in (left, right):
        style_axis(ax)
    fig.suptitle(
        f"The categories that make {PARETO_SHARE}% of revenue also draw "
        f"{shown['one_star_share'].sum():.0f}% of 1-star reviews",
        x=0.012, ha="left", fontsize=17, fontweight="bold", color=INK,
    )
    fig.text(0.012, 0.93, "Mostly a volume effect: compare 1-star rates to find real problems. "
             "Delivered orders; revenue includes freight.", fontsize=11, color=MUTED)
    fig.legend(*left.get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.005, 0.922), ncols=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=3)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# --- Report ------------------------------------------------------------------

def show(table):
    print(table.to_string(float_format=lambda value: f"{value:,.2f}"))


def report_delivery(df, groups, by_late):
    on_time, late = by_late.loc[False], by_late.loc[True]
    one_stars = df["one_star"].sum()
    late_one_stars = df.loc[df["late"], "one_star"].sum()
    excess = late_one_stars - late["orders"] * on_time["one_star_pct"] / 100

    print("DELIVERY DELAY VS. REVIEWS")
    print(f"  Reviewed deliveries: {len(df):,}   Median: "
          f"{-df['days_vs_estimate'].median():.0f} days early")
    show(groups)
    print(f"\n  On time or early: {on_time['orders']:,.0f} orders, average "
          f"{on_time['avg_score']:.2f}, 1-star {on_time['one_star_pct']:.2f}%")
    print(f"  Late: {late['orders']:,.0f} orders ({late['orders'] / len(df):.1%}), average "
          f"{late['avg_score']:.2f}, 1-star {late['one_star_pct']:.2f}%")
    print(f"  Difference: {late['avg_score'] - on_time['avg_score']:+.2f} stars, "
          f"{late['one_star_pct'] - on_time['one_star_pct']:+.1f} points in 1-star rate")
    print(f"  Late orders give {late_one_stars:,} of {one_stars:,} 1-star reviews "
          f"({late_one_stars / one_stars:.1%}); {excess:,.0f} more than at the on-time rate")
    print("\n  Late orders by when the review was requested:")
    show(review_stats(df[df["late"]], "reviewed_before_arrival")
         .drop(columns="reviewed_before_arrival_pct"))


def report_pareto(table, name):
    revenue_80, stars_80 = table["in_revenue_80"], table["in_one_star_80"]
    overall = table["one_star_reviews"].sum() / table["reviewed_orders"].sum() * 100
    top_fifth = table["revenue_share"].head(round(len(table) * 0.2)).sum()
    columns = ["revenue_brl", "revenue_share", "one_star_reviews", "one_star_share",
               "reviewed_orders", "one_star_pct", "late_pct", "one_star_pct_on_time",
               "excess_one_stars"]
    ranked = table[table["reviewed_orders"] >= MIN_REVIEWS]

    print(f"\n\nPARETO: {name.upper()} ({len(table):,} total)")
    print(f"  {PARETO_SHARE}% of revenue: {revenue_80.sum():,} ({revenue_80.mean():.1%})")
    print(f"  {PARETO_SHARE}% of 1-star reviews: {stars_80.sum():,} ({stars_80.mean():.1%})")
    print(f"  In both groups: {(revenue_80 & stars_80).sum():,}")
    print(f"  Top 20% by revenue make {top_fifth:.1f}% of revenue")
    print(f"  The {PARETO_SHARE}%-of-revenue group draws "
          f"{table.loc[revenue_80, 'one_star_share'].sum():.1f}% of 1-star reviews")
    print(f"  Overall 1-star rate: {overall:.2f}%")
    print("\n  Top 10 by revenue:")
    show(table[columns].head(10))
    print("\n  Top 10 by 1-star reviews:")
    show(table.sort_values("one_star_reviews", ascending=False)[columns].head(10))
    print(f"\n  Highest 1-star rate ({len(ranked)} with {MIN_REVIEWS}+ reviewed orders):")
    show(ranked.sort_values("one_star_pct", ascending=False)[columns].head(10))
    print("\n  Most 1-star reviews beyond the overall rate:")
    show(table.sort_values("excess_one_stars", ascending=False)[columns].head(10))


def main():
    orders = load_orders()
    deliveries = reviewed_deliveries(orders)
    groups = review_stats(deliveries, "delay_group")
    by_late = review_stats(deliveries, "late")

    items = load_items(orders)
    categories, sellers = audit(items, "category"), audit(items, "seller_id")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_delivery(groups, by_late, FIGURES_DIR / "delivery_vs_reviews.png")
    plot_pareto(categories, sellers, FIGURES_DIR / "pareto_categories.png")
    categories.round(2).to_csv(REPORTS_DIR / "category_audit.csv")
    sellers.round(2).to_csv(REPORTS_DIR / "seller_audit.csv")

    report_delivery(deliveries, groups, by_late)
    report_pareto(categories, "categories")
    report_pareto(sellers, "sellers")
    print(f"\nSaved 2 figures to {FIGURES_DIR} and 2 audit tables to {REPORTS_DIR}")


if __name__ == "__main__":
    main()

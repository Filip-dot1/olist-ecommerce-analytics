"""Cohort retention and RFM segmentation from the order-level base table.

Usage (run src/data_prep.py first):
    python src/customer_analysis.py

Outputs:
    reports/figures/cohort_retention.png
    reports/figures/rfm_segments.png
    reports/rfm_segment_summary.csv

Only delivered orders count as purchases. Revenue is item price plus freight.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "olist_orders_abt.csv"
FIGURES_DIR = ROOT / "reports" / "figures"
SUMMARY_FILE = ROOT / "reports" / "rfm_segment_summary.csv"

# 2016 has too few orders to form usable cohorts.
FIRST_COHORT = pd.Period("2017-01", "M")
REPEAT_WINDOW_DAYS = 90

# Display order: repeat customers first, then one-time customers.
SEGMENTS = {
    "Champions": "Repeat, recent, high spend",
    "Loyal": "Repeat, active",
    "At-Risk": "Repeat, not seen lately",
    "New High-Value": "One-time, recent, high spend",
    "New": "One-time, recent",
    "Needs Attention": "One-time, mid recency",
    "Lapsed High-Value": "One-time, old, high spend",
    "Hibernating": "One-time, old, low spend",
}

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]


def load_purchases():
    """Return delivered orders with a monthly period and a calendar date."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run src/data_prep.py first.")
    orders = pd.read_csv(
        INPUT_FILE,
        usecols=["order_id", "customer_unique_id", "order_status",
                 "order_purchase_timestamp", "order_value"],
        parse_dates=["order_purchase_timestamp"],
    )
    orders = orders[orders["order_status"] == "delivered"].copy()
    orders["month"] = orders["order_purchase_timestamp"].dt.to_period("M")
    orders["day"] = orders["order_purchase_timestamp"].dt.normalize()
    return orders


# --- Cohort retention --------------------------------------------------------

def build_cohorts(orders):
    """Return cohort sizes and active-customer counts by months since first purchase."""
    first_month = orders.groupby("customer_unique_id")["month"].transform("min")
    last_month = orders["month"].max()
    active = orders.assign(
        cohort=first_month,
        months_since=(orders["month"].dt.year - first_month.dt.year) * 12
        + (orders["month"].dt.month - first_month.dt.month),
    )
    active = active[active["cohort"] >= FIRST_COHORT]
    counts = active.pivot_table(
        index="cohort", columns="months_since",
        values="customer_unique_id", aggfunc="nunique",
    )
    cohorts = pd.period_range(FIRST_COHORT, last_month, freq="M")
    counts = counts.reindex(index=cohorts, columns=range(len(cohorts))).fillna(0)

    # Months that have not happened yet are unknown, not zero.
    observed = np.add.outer(np.arange(len(cohorts)), np.arange(len(cohorts))) < len(cohorts)
    counts = counts.where(observed)
    return counts[0].astype(int), counts


def average_retention(sizes, counts):
    """Retention by month, pooled over the cohorts old enough to be observed."""
    eligible = counts.notna().mul(sizes, axis=0).sum()
    return counts.sum() / eligible * 100


def plot_cohorts(sizes, counts, path):
    retention = counts.div(sizes, axis=0).mul(100).iloc[:-1, 1:]
    average = average_retention(sizes, counts).iloc[1:]
    grid = np.vstack([average.to_numpy(), retention.to_numpy()])
    labels = ["All cohorts"] + [
        f"{cohort.strftime('%b %Y')}  ({sizes[cohort]:,})" for cohort in retention.index
    ]

    fig, ax = plt.subplots(figsize=(14, 9.2))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    top = np.nanmax(grid)
    mesh = ax.pcolormesh(
        np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=top,
        edgecolors="white", linewidth=2,
    )
    for (row, column), value in np.ndenumerate(grid):
        if not np.isnan(value):
            ax.text(column + 0.5, row + 0.5, f"{value:.1f}", ha="center", va="center",
                    fontsize=9, color="white" if value > top * 0.62 else INK,
                    fontweight="bold" if row == 0 else "normal")
    ax.axhline(1, color=INK, linewidth=1)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(grid.shape[1]) + 0.5, average.index)
    ax.set_yticks(np.arange(grid.shape[0]) + 0.5, labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(length=0, colors=INK, labelsize=10)
    ax.set_xlabel("Months since first purchase", color=MUTED, fontsize=11, labelpad=8)
    ax.set_ylabel("First purchase month (customers)", color=MUTED, fontsize=11, labelpad=8)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, shrink=0.5, pad=0.015, aspect=25)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, colors=MUTED)
    bar.set_label("% of cohort buying in that month", color=MUTED)

    # Next 0.1 above the highest cell, so the title stays true after rounding.
    ceiling = (np.floor(np.nanmax(retention) * 10) + 1) / 10

    fig.suptitle(
        f"In every cohort, fewer than {ceiling:.1f}% of customers come back in any given month",
        x=0.015, ha="left", fontsize=16, fontweight="bold", color=INK,
    )
    fig.text(0.015, 0.925, "Monthly retention, %. Month 0 is 100% by definition and is not shown. "
             "Blank cells have not happened yet.", color=MUTED, fontsize=11)
    ax.margins(0)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def repeat_within_window(orders):
    """Customers back on a later day within the window, among those observed that long."""
    first = orders.groupby("customer_unique_id")["day"].min()
    cutoff = orders["day"].max() - pd.Timedelta(days=REPEAT_WINDOW_DAYS)
    first = first[first <= cutoff]
    later = orders[["customer_unique_id", "day"]].join(
        first.rename("first_day"), on="customer_unique_id", how="inner"
    )
    gap = (later["day"] - later["first_day"]).dt.days
    returned = later.loc[gap.between(1, REPEAT_WINDOW_DAYS), "customer_unique_id"].nunique()
    return returned, len(first)


# --- RFM segmentation --------------------------------------------------------

def build_rfm(orders):
    """One row per customer with RFM values, scores and segment."""
    rfm = orders.groupby("customer_unique_id").agg(
        last_day=("day", "max"),
        orders=("order_id", "size"),
        # Purchase days, not orders: carts split into several orders on the same
        # day are one visit, not a returning customer.
        frequency=("day", "nunique"),
        monetary=("order_value", "sum"),
    )
    snapshot = orders["day"].max() + pd.Timedelta(days=1)
    rfm["recency_days"] = (snapshot - rfm.pop("last_day")).dt.days

    # Quintiles, 5 = best. Frequency is not scored in quintiles because almost
    # everyone has the same value (1), so repeat vs one-time is used instead.
    rfm["r_score"] = pd.qcut(rfm["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)

    repeat = rfm["frequency"] >= 2
    recent, old = rfm["r_score"] >= 4, rfm["r_score"] <= 2
    high = rfm["m_score"] >= 4
    # Checked in order: the first rule that matches wins.
    rfm["segment"] = np.select(
        [
            repeat & recent & high,
            repeat & ~old,
            repeat,
            recent & high,
            recent,
            ~old,
            high,
        ],
        ["Champions", "Loyal", "At-Risk", "New High-Value", "New",
         "Needs Attention", "Lapsed High-Value"],
        default="Hibernating",
    )
    return rfm


def summarize_segments(rfm):
    summary = rfm.groupby("segment").agg(
        customers=("monetary", "size"),
        revenue_brl=("monetary", "sum"),
        avg_revenue_per_customer=("monetary", "mean"),
        median_recency_days=("recency_days", "median"),
    ).reindex(list(SEGMENTS))
    summary.insert(0, "definition", pd.Series(SEGMENTS))
    summary.insert(2, "pct_customers", summary["customers"] / len(rfm) * 100)
    summary.insert(4, "pct_revenue", summary["revenue_brl"] / rfm["monetary"].sum() * 100)
    return summary


def plot_segments(summary, path):
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(summary))
    height = 0.36
    for offset, column, color, label in (
        (-0.2, "pct_customers", BLUE, "% of customers"),
        (0.2, "pct_revenue", ORANGE, "% of revenue"),
    ):
        ax.barh(y + offset, summary[column], height, color=color, label=label)
        for position, value in zip(y + offset, summary[column]):
            ax.text(value + 0.4, position, f"{value:.1f}%", va="center", fontsize=10, color=INK)

    ax.set_yticks(y, [f"{name}\n{SEGMENTS[name]}" for name in summary.index])
    ax.axhline(2.5, color=MUTED, linewidth=0.8, linestyle=(0, (4, 4)))
    right = summary[["pct_customers", "pct_revenue"]].to_numpy().max() * 1.15
    ax.text(right, 2.42, "Repeat customers", ha="right", va="bottom", color=MUTED, fontsize=10)
    ax.text(right, 2.58, "One-time customers", ha="right", va="top", color=MUTED, fontsize=10)
    ax.set_xlim(0, right)
    ax.set_ylim(len(summary) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=INK)

    high = summary.loc[["New High-Value", "Lapsed High-Value"]].sum(numeric_only=True)
    fig.suptitle(
        f"One-time big spenders are {high['pct_customers']:.0f}% of customers "
        f"but {high['pct_revenue']:.0f}% of revenue",
        x=0.015, ha="left", fontsize=16, fontweight="bold", color=INK,
    )
    fig.text(0.015, 0.915, "New High-Value and Lapsed High-Value combined. RFM segments, delivered "
             "orders; high spend = top 40% of customers.", color=MUTED, fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.008, 0.905),
               ncols=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# --- Report ------------------------------------------------------------------

def print_report(orders, sizes, counts, rfm, summary):
    average = average_retention(sizes, counts)
    returned, eligible = repeat_within_window(orders)
    several_orders = (rfm["orders"] >= 2).sum()
    repeat = rfm["frequency"] >= 2
    revenue = rfm["monetary"].sum()
    one_time_high = summary.loc[["New High-Value", "Lapsed High-Value"]].sum(numeric_only=True)

    print("BASE")
    print(f"  Delivered orders: {len(orders):,}, {orders['day'].min():%Y-%m-%d} "
          f"to {orders['day'].max():%Y-%m-%d}")
    print(f"  Customers: {len(rfm):,}   Revenue: R${revenue:,.0f}")

    print("\nCOHORT RETENTION (all cohorts pooled)")
    for month in (1, 2, 3, 6, 12):
        print(f"  Month {month:>2}: {average[month]:.2f}%")
    print(f"  Back on a later day within {REPEAT_WINDOW_DAYS} days: "
          f"{returned:,} of {eligible:,} ({returned / eligible:.2%})")

    print("\nRFM SEGMENTS")
    print(summary.drop(columns="definition").to_string(float_format=lambda v: f"{v:,.2f}"))

    print("\nTAKEAWAYS")
    print(f"  - {several_orders:,} customers have 2+ orders, but {several_orders - repeat.sum():,} "
          "of them placed all orders on one day.")
    print(f"    True repeat customers: {repeat.sum():,} ({repeat.mean():.1%} of customers, "
          f"{rfm.loc[repeat, 'monetary'].sum() / revenue:.1%} of revenue).")
    print(f"  - Average revenue per customer: R${rfm.loc[repeat, 'monetary'].mean():,.0f} repeat, "
          f"R${rfm.loc[~repeat, 'monetary'].mean():,.0f} one-time.")
    print(f"  - One-time high spenders: {one_time_high['pct_customers']:.1f}% of customers, "
          f"{one_time_high['pct_revenue']:.1f}% of revenue.")
    print(f"\nSaved figures to {FIGURES_DIR} and the segment table to {SUMMARY_FILE}")


def main():
    orders = load_purchases()
    sizes, counts = build_cohorts(orders)
    rfm = build_rfm(orders)
    summary = summarize_segments(rfm)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_cohorts(sizes, counts, FIGURES_DIR / "cohort_retention.png")
    plot_segments(summary, FIGURES_DIR / "rfm_segments.png")
    summary.round(2).to_csv(SUMMARY_FILE, index_label="segment")
    print_report(orders, sizes, counts, rfm, summary)


if __name__ == "__main__":
    main()

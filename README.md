# Olist E-Commerce: Customer Retention & Operations Analysis

**Filip Gjorgjevski** | [LinkedIn](https://linkedin.com/in/filip-gjorgjevski-2936b6392) | [filipgjorgjevski04@gmail.com](mailto:filipgjorgjevski04@gmail.com)

> **Where does a Brazilian marketplace lose customers and goodwill, and what should it fix first?**  
> An end-to-end exploratory and business analysis of ~100,000 orders (2016–2018) across 9 relational tables using Python (`pandas`, `matplotlib`).

Where does a Brazilian marketplace lose customers and goodwill, and what should it fix first? An end-to-end analysis of about 100,000 orders in Python (pandas, matplotlib).

## 1. Executive Summary

- **Customers rarely come back.** Only **2.2%** of 93,358 customers bought on more than one day, and just **0.48%** buy again in the month after their first purchase.
- **Late delivery goes with bad reviews.** Late orders average **2.27 stars vs. 4.29** on time, and **53.8% vs. 6.6%** get 1 star. They are 6.7% of deliveries but **36.7% of 1-star reviews**.
- **Most revenue comes from one-time big spenders.** One-time customers in the top 40% by spend are 31% of customers and **57% of revenue**.
- **Revenue is concentrated.** **18 of 74 categories** and **551 of 2,970 sellers** (18.6%) each generate 80% of the R$15.4M in delivered revenue.

## 2. Business Problem & Dataset Overview

Olist connects small sellers to large online marketplaces in Brazil. Growth that depends on constantly finding new buyers is expensive, so this project asks:

1. Do customers return, and which ones are worth winning back?
2. How closely is delivery performance tied to customer satisfaction?
3. Which categories and sellers drive revenue, and which drive complaints?

**Data:** the public [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), nine relational tables with 99,441 orders placed from September 2016 to October 2018.

| Table | Rows | Role in the analysis |
|---|---|---|
| Orders | 99,441 | Status and delivery dates |
| Customers | 99,441 | Links each order to a person |
| Order items | 112,650 | Price, freight, product and seller |
| Payments | 103,886 | Payment type and value |
| Reviews | 99,224 | Scores from 1 to 5 |
| Products | 32,951 | Category |
| Category translation | 71 | Portuguese to English names |
| Sellers | 3,095 | Quality checks only |
| Geolocation | 1,000,163 | Quality checks only |

**Two decisions that protect the numbers:**

- **`customer_unique_id`, not `customer_id`.** Olist creates a new `customer_id` for every order, so using it would make every buyer look new and retention would be 0%. `customer_unique_id` identifies the actual person.
- **Aggregate before joining.** Joining items directly to payments overstates payments by 27% (R$20.3M instead of R$16.0M). Each table is reduced to one row per order first, and the script stops if totals no longer match the raw files.

The findings below use delivered orders only. Revenue is item price plus freight.

## 3. Key Findings

### Retention is close to zero in every cohort

![Heatmap of monthly retention by first-purchase cohort](reports/figures/cohort_retention.png)

No monthly cohort sees even 0.8% of its customers return in any later month. Among customers with at least 90 days of history, 1.3% came back within 90 days.

### High-value customers buy once and leave

![Share of customers and revenue by RFM segment](reports/figures/rfm_segments.png)

Repeat customers bring in only 4.2% of revenue. The largest opportunity is **New High-Value**: 14,614 recent one-time buyers who spent R$302 each on average.

*Standard RFM scores frequency in quintiles, which fails when almost everyone has bought once. I split repeat from one-time customers instead, and counted purchase days rather than orders: 786 of the 2,801 customers with several orders placed them all on one day.*

### Satisfaction collapses once an order is late

![Average review score and 1-star rate by days early or late](reports/figures/delivery_vs_reviews.png)

The 1-star rate is 8.5% on the estimated day, 25.1% at 1–3 days late and 58.6% at 4–7 days late. Arriving more than a week early adds almost nothing. **74% of late orders were sent their review request before the parcel arrived.**

### The biggest categories draw the most complaints, but not always the highest rates

![Revenue and 1-star review share by category, and seller concentration](reports/figures/pareto_categories.png)

The categories behind 80% of revenue also draw 82.5% of 1-star reviews, mostly because they sell more. Rates show the real outliers: `office_furniture` has a 17.2% 1-star rate against 9.95% overall. It is still 14.2% when delivered on time, which points beyond delivery.

## 4. Actionable Business Recommendations

| Priority | Action | Why | Measure |
|---|---|---|---|
| **1. Step in before day 4 of a delay** | Flag orders at risk of missing their estimate. Contact the customer and escalate to the carrier by day 1. | The 1-star rate more than doubles between 1–3 and 4–7 days late. | Share of orders 4+ days late (now 4.7%) |
| **2. Fix review timing** | Trigger the review request on confirmed delivery. For late orders it usually goes out 1–3 days after the estimated date, delivered or not. Collect delay complaints separately. | 74% of late orders are asked too early. Those get 65.8% 1-star, vs. 18.7% when asked after arrival. | 1-star rate on late orders, A/B tested |
| **3. Win the second purchase** | Test a follow-up offer for New High-Value customers within 30 days of delivery. | Each 1% who reorder (146 customers) is worth about R$23,000 at the average order of R$160. | 90-day repeat rate (now 1.3%) |
| **4. Audit six sellers first** | Review product quality, listings and dispatch for the six sellers with the most excess 1-star reviews. | They bring 3.9% of revenue but 7.2% of 1-star reviews. | Seller 1-star rate (now 19.2% combined) |
| **5. Investigate office furniture** | Read its 1-star comments for damage, assembly and description issues. | Its 1-star rate stays at 14.2% even on time, about twice the 6.6% average. | On-time 1-star rate |

**What this analysis can't prove:** these are associations, not causes. Late orders may also differ in distance, product or seller, so actions 1–3 should be tested before a full rollout. Undelivered orders, which hold another 2,011 1-star reviews, are outside the seller and category audit.

## 5. Project Structure & How to Reproduce

```
├── data/
│   ├── raw/                      Original CSVs (never modified)
│   ├── processed/                Order-level base table
│   └── README.md                 Column definitions and data quality notes
├── notebooks/                    Reserved for exploratory notebooks
├── reports/
│   ├── figures/                  The four charts above
│   ├── rfm_segment_summary.csv   Segment sizes and revenue
│   ├── category_audit.csv        Revenue and reviews by category
│   └── seller_audit.csv          Revenue and reviews by seller
├── src/
│   ├── data_prep.py              Quality checks, joins and validation
│   ├── customer_analysis.py      Cohort retention and RFM segments
│   └── operations_analysis.py    Delivery vs. reviews and Pareto audit
└── README.md
```

1. Download the nine CSVs from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`.
2. Run the scripts in order from the repository root:

```bash
pip install pandas matplotlib
python src/data_prep.py
python src/customer_analysis.py
python src/operations_analysis.py
```

Each script prints its key metrics, and the charts and tables are saved to `reports/`.

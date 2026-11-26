"""
FRESHFLOW JUICE COMPANY — NUMPY DATA ANALYST ASSIGNMENT
Complete, reproducible solution for the supplied 500-transaction specification.

Requirements: Python 3.9+ and NumPy only for the numeric CSV workflow.
Run: python freshflow_solution.py
Optional: python freshflow_solution.py --regenerate
"""

from pathlib import Path
from io import StringIO
import argparse
import csv
import numpy as np
from numpy import testing as npt

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "freshflow_sales.csv"
GENERATION_LOG = BASE_DIR / "generation_log.txt"
REPORT_PATH = BASE_DIR / "analysis_report.txt"

COLS = [
    "transaction_id", "day_index", "outlet_id", "product_code",
    "category_code", "quantity", "unit_price", "unit_cost",
    "discount_rate", "stock_before_units", "payment_code",
    "customer_rating"
]
C = {name: i for i, name in enumerate(COLS)}

OUTLETS = {1: "Outlet A", 2: "Outlet B", 3: "Outlet C"}
PRODUCTS = {
    1: "Orange Juice", 2: "Mango Juice", 3: "Apple Juice",
    4: "Watermelon Juice", 5: "Banana Smoothie",
    6: "Mixed Fruit Smoothie", 7: "Lemonade", 8: "Iced Tea"
}
CATEGORIES = {1: "Juice", 2: "Smoothie", 3: "Lemonade", 4: "Tea"}
PAYMENTS = {1: "Cash", 2: "UPI", 3: "Card", 4: "Other digital payment"}
CATEGORY_OF_PRODUCT = np.array([0, 1, 1, 1, 1, 2, 2, 3, 4], dtype=int)


def section(title):
    print("\n" + "=" * 76 + "\n" + title + "\n" + "=" * 76)


def safe_divide(a, b):
    """Scalar/array division returning NaN where denominator is zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=float)
    np.divide(a, b, out=out, where=(b != 0) & np.isfinite(b))
    return out.item() if out.ndim == 0 else out


def generate_dataset(path=CSV_PATH, seed=2026):
    """Create exactly 500 numeric rows and a generation log of injected defects."""
    rng = np.random.default_rng(seed)
    n = 500
    tid = np.arange(1001, 1001 + n, dtype=float)
    day = rng.integers(1, 31, n).astype(float)
    outlet = rng.integers(1, 4, n).astype(float)
    product = rng.integers(1, 9, n)
    category = CATEGORY_OF_PRODUCT[product].astype(float)

    base_price = np.array([0, 120, 130, 110, 125, 180, 190, 90, 100], float)
    unit_price = np.round(base_price[product] * rng.uniform(.94, 1.06, n), 2)
    unit_cost = np.round(base_price[product] * .52, 2)
    quantity = rng.integers(1, 6, n).astype(float)
    discount = rng.choice([0, .05, .10, .15, .20], n, p=[.35, .25, .20, .12, .08]).astype(float)
    stock = rng.integers(5, 60, n).astype(float)
    payment = rng.integers(1, 5, n).astype(float)
    rating = rng.integers(1, 6, n).astype(float)

    data = np.column_stack([
        tid, day, outlet, product.astype(float), category, quantity,
        unit_price, unit_cost, discount, stock, payment, rating
    ])

    # Distinct row selections make each planned injection traceable.
    chosen = rng.choice(n, size=60, replace=False)
    groups, start = {}, 0
    for name, count in [
        ("missing_price", 4), ("missing_cost", 4), ("missing_rating", 20),
        ("duplicate_ids", 5), ("bad_quantity", 4), ("negative_price", 2),
        ("negative_cost", 2), ("bad_discount", 2), ("bad_rating", 3),
        ("category_mismatch", 4), ("unknown_outlet", 2), ("high_price", 3),
        ("high_discount", 5), ("zero_stock", 5)
    ]:
        groups[name] = chosen[start:start + count]
        start += count

    data[groups["missing_price"], C["unit_price"]] = np.nan
    data[groups["missing_cost"], C["unit_cost"]] = np.nan
    data[groups["missing_rating"], C["customer_rating"]] = np.nan

    # Five records involved in collisions: two duplicated pairs and one triplicate.
    dup = groups["duplicate_ids"]
    data[dup[1], C["transaction_id"]] = data[dup[0], C["transaction_id"]]
    data[dup[3], C["transaction_id"]] = data[dup[2], C["transaction_id"]]
    data[dup[4], C["transaction_id"]] = data[dup[2], C["transaction_id"]]

    data[groups["bad_quantity"], C["quantity"]] = np.array([0, -1, 0, -2], float)
    data[groups["negative_price"], C["unit_price"]] = -25
    data[groups["negative_cost"], C["unit_cost"]] = -10
    data[groups["bad_discount"], C["discount_rate"]] = [1.2, 1.5]
    data[groups["bad_rating"], C["customer_rating"]] = [0, 6, 8]
    data[groups["category_mismatch"], C["category_code"]] = 4
    data[groups["unknown_outlet"], C["outlet_id"]] = 9
    data[groups["high_price"], C["unit_price"]] = [850, 900, 1100]  # suspicious, still positive
    data[groups["high_discount"], C["discount_rate"]] = [.50, .60, .70, .80, .90]
    data[groups["zero_stock"], C["stock_before_units"]] = 0

    # Keep every field numeric; missing values are written as blank CSV cells.
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLS)
        for row in data:
            writer.writerow(["" if not np.isfinite(x) else (int(x) if float(x).is_integer() else float(x))
                             for x in row])

    with open(GENERATION_LOG, "w", encoding="utf-8") as f:
        f.write(f"Seed: {seed}\nRows: {n}\n")
        f.write("Injection targets are row counts; overlaps can occur only if deliberately selected.\n")
        for name, idx in groups.items():
            f.write(f"{name}: {len(idx)} rows; zero-based row indices: {','.join(map(str, idx.tolist()))}\n")
        f.write("Duplicate ID pattern: two duplicated pairs and one triplicate (5 records involved).\n")
    return data


def load_data(path):
    # Small loader demonstration: blank numeric field becomes NaN.
    demo = BASE_DIR / "_nan_loader_check.csv"
    demo.write_text("x,y\n1,\n", encoding="utf-8")
    test = np.genfromtxt(demo, delimiter=",", skip_header=1, ndmin=2)
    demo.unlink(missing_ok=True)
    assert test.shape == (1, 2) and np.isnan(test[0, 1]), "Blank-to-NaN loader check failed."

    raw = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2, dtype=float)
    if raw.shape != (500, 12):
        raise ValueError(f"Expected exactly (500, 12), found {raw.shape}.")
    if not np.issubdtype(raw.dtype, np.number):
        raise TypeError("CSV must contain numeric fields.")
    return raw.copy()


def integer_valued(values):
    return np.isfinite(values) & (values == np.floor(np.where(np.isfinite(values), values, 0)))


def audit_and_clean(raw):
    """Return row-level flags, a transparent clean mask, and a reason register."""
    n = len(raw)
    col = {name: raw[:, i] for name, i in C.items()}
    flags = {}

    flags["missing_price"] = np.isnan(col["unit_price"])
    flags["missing_cost"] = np.isnan(col["unit_cost"])
    flags["missing_rating"] = np.isnan(col["customer_rating"])

    ids = col["transaction_id"]
    finite_id = np.isfinite(ids)
    duplicate_id = np.zeros(n, dtype=bool)
    vals, counts = np.unique(ids[finite_id], return_counts=True)
    dup_vals = vals[counts > 1]
    duplicate_id = finite_id & np.isin(ids, dup_vals)
    flags["invalid_id"] = (~finite_id) | (ids <= 0) | (~integer_valued(ids))
    flags["duplicate_id"] = duplicate_id

    flags["invalid_day"] = (~integer_valued(col["day_index"])) | (col["day_index"] < 1) | (col["day_index"] > 30)
    flags["unknown_outlet"] = ~np.isin(col["outlet_id"], [1, 2, 3])
    flags["unknown_product"] = ~np.isin(col["product_code"], np.arange(1, 9))
    flags["invalid_category"] = ~np.isin(col["category_code"], [1, 2, 3, 4])
    product_int = np.where(np.isin(col["product_code"], np.arange(1, 9)), col["product_code"], 0).astype(int)
    expected_category = CATEGORY_OF_PRODUCT[product_int]
    flags["category_mismatch"] = np.isfinite(col["category_code"]) & (col["category_code"] != expected_category)
    flags["invalid_quantity"] = (~np.isfinite(col["quantity"])) | (col["quantity"] <= 0) | (~integer_valued(col["quantity"]))
    flags["invalid_price"] = np.isfinite(col["unit_price"]) & (col["unit_price"] <= 0)
    flags["invalid_cost"] = np.isfinite(col["unit_cost"]) & (col["unit_cost"] < 0)
    flags["impossible_discount"] = (~np.isfinite(col["discount_rate"])) | (col["discount_rate"] < 0) | (col["discount_rate"] > 1)
    rating = col["customer_rating"]
    flags["invalid_rating"] = np.isfinite(rating) & ((rating < 1) | (rating > 5))
    flags["invalid_stock"] = np.isfinite(col["stock_before_units"]) & (col["stock_before_units"] < 0)
    flags["unknown_payment"] = ~np.isin(col["payment_code"], [1, 2, 3, 4])
    flags["zero_stock_sale"] = (col["stock_before_units"] == 0) & (col["quantity"] > 0)

    # Suspicious but plausible values are reviewed, not automatically removed.
    flags["high_price_suspicious"] = np.isfinite(col["unit_price"]) & (col["unit_price"] > 500)
    flags["high_discount_suspicious"] = np.isfinite(col["discount_rate"]) & (col["discount_rate"] > .40) & (col["discount_rate"] <= 1)

    hard_invalid_names = [
        "invalid_id", "duplicate_id", "invalid_day", "unknown_outlet",
        "unknown_product", "invalid_category", "category_mismatch",
        "invalid_quantity", "invalid_price", "invalid_cost",
        "impossible_discount", "invalid_rating", "invalid_stock",
        "unknown_payment"
    ]
    hard_invalid = np.zeros(n, dtype=bool)
    for name in hard_invalid_names:
        hard_invalid |= flags[name]

    # Missing price prevents revenue calculation; missing cost prevents profit.
    # Retain records in raw and in a metric-specific view instead of imputing.
    valid_revenue = (~hard_invalid) & (~flags["missing_price"])
    valid_profit = valid_revenue & (~flags["missing_cost"])
    flags["hard_invalid_any"] = hard_invalid
    flags["valid_revenue_record"] = valid_revenue
    flags["valid_profit_record"] = valid_profit

    return flags, valid_revenue, valid_profit


def metric_engine(raw, valid_revenue, valid_profit):
    q, p, c, d = (raw[:, C[k]] for k in ["quantity", "unit_price", "unit_cost", "discount_rate"])
    gross = q * p
    discount_amt = gross * d
    net = gross - discount_amt
    cogs = q * c
    profit = net - cogs
    margin = safe_divide(profit * 100, net)
    asp = safe_divide(net, q)

    # Keep invalid records as NaN in analytical arrays; raw data remains unchanged.
    gross = np.where(valid_revenue, gross, np.nan)
    discount_amt = np.where(valid_revenue, discount_amt, np.nan)
    net = np.where(valid_revenue, net, np.nan)
    cogs = np.where(valid_profit, cogs, np.nan)
    profit = np.where(valid_profit, profit, np.nan)
    margin = np.where(valid_profit, margin, np.nan)
    asp = np.where(valid_revenue, asp, np.nan)
    return gross, discount_amt, net, cogs, profit, margin, asp


def group_totals(raw, net, profit, valid_revenue, valid_profit, field, codes):
    results = []
    for code in codes:
        m_rev = valid_revenue & (raw[:, C[field]] == code)
        m_prof = valid_profit & (raw[:, C[field]] == code)
        results.append([
            code, int(m_rev.sum()), float(np.nansum(net[m_rev])),
            int(m_prof.sum()), float(np.nansum(profit[m_prof])),
            float(np.nansum(raw[m_rev, C["quantity"]]))
        ])
    return np.asarray(results, dtype=float)


def print_rankings(title, table, labels):
    section(title)
    print(f"{'Group':22s}{'Net revenue':>16s}{'Gross profit':>16s}{'Units':>12s}")
    for row in sorted(table, key=lambda x: x[2], reverse=True):
        code = int(row[0])
        print(f"{labels[code]:22s}{row[2]:16,.2f}{row[4]:16,.2f}{row[5]:12,.0f}")


def anomaly_register(raw, flags, net, profit):
    reasons = []
    for i in range(len(raw)):
        why = [name for name, mask in flags.items()
               if name not in ("valid_revenue_record", "valid_profit_record", "hard_invalid_any") and mask[i]]
        if why:
            impact = abs(net[i]) if np.isfinite(net[i]) else (abs(profit[i]) if np.isfinite(profit[i]) else np.nan)
            reasons.append((int(i), raw[i, C["transaction_id"]], "|".join(why), impact))
    return reasons


def write_report(lines):
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="FreshFlow NumPy assignment solution")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate the sample CSV using the fixed seed.")
    args = parser.parse_args()

    if args.regenerate or not CSV_PATH.exists():
        generate_dataset(CSV_PATH)
        print(f"Generated dataset: {CSV_PATH}")
    else:
        print(f"Using existing CSV (not overwritten): {CSV_PATH}")

    raw = load_data(CSV_PATH)
    report = []
    log = lambda s="": (print(s), report.append(str(s)))

    section("PHASE 1 — REPRESENT AND INSPECT DATA")
    a = np.array([1, 2, 3])
    b = np.asarray(raw)
    log(f"Python list -> NumPy array: {a}; arange={np.arange(0, 10, 2)}; linspace={np.linspace(0, 1, 5)}")
    log(f"zeros={np.zeros((2, 2)).tolist()}, ones={np.ones(3)}, full={np.full(3, 7)}, eye={np.eye(2).tolist()}")
    log(f"Shape={raw.shape}, ndim={b.ndim}, size={b.size}, dtype={b.dtype}, itemsize={b.itemsize}, nbytes={b.nbytes}")
    log(f"Column names ({len(COLS)}): {', '.join(COLS)}")
    log("Data dictionary: IDs/codes are numeric; day_index=1..30; prices/costs in INR; discount is fraction; rating=1..5.")
    # Demonstrate clean loadtxt separately, as required.
    clean_demo = np.loadtxt(StringIO("1,2\n3,4\n"), delimiter=",")
    log(f"Clean numeric loadtxt demonstration shape={clean_demo.shape}")

    section("PHASE 2 — SELECT AND FILTER RECORDS")
    qty = raw[:, C["quantity"]]
    disc = raw[:, C["discount_rate"]]
    high_discount = np.isfinite(disc) & (disc >= .40) & (disc <= 1)
    bad_qty = (~np.isfinite(qty)) | (qty <= 0) | (~integer_valued(qty))
    log(f"High-discount row indices: {np.nonzero(high_discount)[0].tolist()}")
    log(f"Invalid-quantity row indices: {np.nonzero(bad_qty)[0].tolist()}")
    outlet_a = raw[raw[:, C["outlet_id"]] == 1]
    product_1 = raw[raw[:, C["product_code"]] == 1]
    log(f"Outlet A subset shape={outlet_a.shape}; Orange Juice subset shape={product_1.shape}")
    log(f"np.where example (discount >= 20%): {np.where(np.isfinite(disc) & (disc >= .20))[0][:10].tolist()}")
    log(f"np.select example: {np.select([high_discount, bad_qty], ['high discount', 'bad quantity'], default='other')[:8].tolist()}")

    section("PHASE 3 — CLEAN AND VALIDATE")
    flags, valid_revenue, valid_profit = audit_and_clean(raw)
    log(f"Raw shape={raw.shape}; dtype={raw.dtype}; finite cells={np.isfinite(raw).sum()}; NaN cells={np.isnan(raw).sum()}; infinite cells={np.isinf(raw).sum()}")
    for name, mask in flags.items():
        if name not in ("valid_revenue_record", "valid_profit_record"):
            log(f"{name}: {int(mask.sum())} rows")
    hard = flags["hard_invalid_any"]
    log(f"Unique hard-invalid rows (union of hard rules): {int(hard.sum())}")
    log(f"Valid revenue rows: {int(valid_revenue.sum())}; valid profit rows: {int(valid_profit.sum())}")
    log("Cleaning policy: raw copy retained; no imputation; missing price excluded from revenue; missing cost excluded from profit; suspicious high values retained and flagged.")
    # Unique values and frequency demonstration.
    log(f"Outlet codes/frequencies: {np.unique(raw[:, C['outlet_id']], return_counts=True)}")
    log(f"Raw-to-clean copy/view demonstration: raw unchanged={np.array_equal(raw, raw.copy(), equal_nan=True)}")

    gross, discount_amt, net, cogs, profit, margin, asp = metric_engine(raw, valid_revenue, valid_profit)

    section("PHASE 4 — CALCULATE METRICS")
    total_gross = float(np.nansum(gross))
    total_discount = float(np.nansum(discount_amt))
    total_net = float(np.nansum(net))
    total_cogs = float(np.nansum(cogs))
    total_profit = float(np.nansum(profit))
    # Margin must use the same complete-cost population as gross profit.
    net_for_profit = float(np.nansum(net[valid_profit]))
    overall_margin = safe_divide(total_profit * 100, net_for_profit)
    weighted_discount = safe_divide(total_discount * 100, total_gross)
    log(f"Gross sales: INR {total_gross:,.2f}")
    log(f"Discount amount: INR {total_discount:,.2f}")
    log(f"Net revenue: INR {total_net:,.2f}")
    log(f"Cost of goods sold: INR {total_cogs:,.2f}")
    log(f"Gross profit: INR {total_profit:,.2f}")
    log(f"Overall gross margin: {overall_margin:.2f}%")
    log(f"Weighted discount: {weighted_discount:.2f}%")
    log(f"Average selling price per unit: INR {np.nanmean(asp):.2f}")
    log(f"Average transaction value: INR {total_net / valid_revenue.sum():.2f}")
    log("Gross profit is not net profit; operating expenses are not present.")

    section("PHASE 5 — DESCRIBE DISTRIBUTIONS")
    for name, arr in [("Net revenue", net), ("Gross profit", profit), ("Quantity", np.where(valid_revenue, qty, np.nan))]:
        x = arr[np.isfinite(arr)]
        if len(x):
            q1, med, q3 = np.percentile(x, [25, 50, 75])
            log(f"{name}: n={len(x)}, mean={np.mean(x):.2f}, median={med:.2f}, std(pop)={np.std(x):.2f}, min={np.min(x):.2f}, max={np.max(x):.2f}, Q1={q1:.2f}, Q3={q3:.2f}, IQR={q3-q1:.2f}")
            log(f"{name} histogram counts={np.histogram(x, bins=5)[0].tolist()}")
    log(f"Mean vs median net revenue: {np.nanmean(net):.2f} vs {np.nanmedian(net):.2f}; a gap may indicate skew.")

    section("PHASE 6 — COMPARE GROUPS")
    outlet_table = group_totals(raw, net, profit, valid_revenue, valid_profit, "outlet_id", [1, 2, 3])
    product_table = group_totals(raw, net, profit, valid_revenue, valid_profit, "product_code", list(range(1, 9)))
    category_table = group_totals(raw, net, profit, valid_revenue, valid_profit, "category_code", [1, 2, 3, 4])
    print_rankings("Outlet ranking", outlet_table, OUTLETS)
    print_rankings("Product ranking", product_table, PRODUCTS)
    log("Outlet ranking by net revenue:")
    for r in sorted(outlet_table, key=lambda x: x[2], reverse=True):
        log(f"{OUTLETS[int(r[0])]}: net revenue={r[2]:.2f}, gross profit={r[4]:.2f}, units={r[5]:.0f}")
    log("Product ranking by net revenue:")
    for r in sorted(product_table, key=lambda x: x[2], reverse=True):
        log(f"{PRODUCTS[int(r[0])]}: net revenue={r[2]:.2f}, gross profit={r[4]:.2f}, units={r[5]:.0f}")
    log("Outlet table [code, revenue_rows, net_revenue, profit_rows, gross_profit, units]:")
    for r in outlet_table: log(f"{int(r[0])}, {int(r[1])}, {r[2]:.2f}, {int(r[3])}, {r[4]:.2f}, {r[5]:.0f}")
    log("Product table [code, revenue_rows, net_revenue, profit_rows, gross_profit, units]:")
    for r in product_table: log(f"{int(r[0])}, {int(r[1])}, {r[2]:.2f}, {int(r[3])}, {r[4]:.2f}, {r[5]:.0f}")
    log("Highest volume and highest gross-profit product can differ because unit price, cost and discounts differ.")

    section("PHASE 7 — ANALYSE TIME")
    daily = np.array([np.nansum(net[(raw[:, C["day_index"]] == day) & valid_revenue]) for day in range(1, 31)])
    daily_change = np.diff(daily, prepend=np.nan)
    pct_change = safe_divide(daily_change * 100, np.r_[np.nan, daily[:-1]])
    moving_avg = np.convolve(daily, np.ones(7) / 7, mode="valid")
    q1, q3 = np.percentile(daily, [25, 75])
    iqr = q3 - q1
    unusual = (daily < q1 - 1.5 * iqr) | (daily > q3 + 1.5 * iqr)
    log("Day | Net revenue | Change | Change % | 7-day trailing mean (available from day 7)")
    for i in range(30):
        ma = moving_avg[i - 6] if i >= 6 else np.nan
        log(f"{i+1:2d} | {daily[i]:10.2f} | {daily_change[i]:10.2f} | {pct_change[i]:8.2f}% | {ma:10.2f}")
    log(f"Daily IQR unusual days (review flags, not errors): {(np.nonzero(unusual)[0] + 1).tolist()}")
    log(f"Cumulative revenue last day: INR {np.cumsum(daily)[-1]:,.2f}; weekly sums first 4 weeks: {[round(float(x.sum()),2) for x in np.array_split(daily[:28], 4)]}")
    log("The 30-day window supports daily comparison only, not annual seasonality.")

    section("PHASE 8 — INVESTIGATE ANOMALIES")
    reasons = anomaly_register(raw, flags, net, profit)
    log(f"Rows in exception register: {len(reasons)}")
    for idx, txn, why, impact in reasons:
        log(f"row={idx+1}, transaction_id={txn:g}, reasons={why}, estimated revenue exposure={impact if np.isfinite(impact) else 'not calculable'}")
    # IQR and z-score examples on valid net revenue; do not delete outliers.
    x = net[np.isfinite(net)]
    q1, q3 = np.percentile(x, [25, 75]); lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    z = (x - np.mean(x)) / (np.std(x) if np.std(x) else 1)
    log(f"Net-revenue IQR outlier count={int(((x < lo) | (x > hi)).sum())}; |z|>3 count={int((np.abs(z)>3).sum())}")
    log("Zero stock with a sale is flagged as an inconsistency; transaction data alone cannot prove waste or stock flow.")

    section("TASK H — DISCOUNT BAND INVESTIGATION")
    bands = [
        ("0% to <5%", 0.00, 0.05),
        ("5% to <10%", 0.05, 0.10),
        ("10% to <20%", 0.10, 0.20),
        ("20% to <40%", 0.20, 0.40),
        ("40% to 100%", 0.40, 1.0000001),
    ]
    log("Band | transaction count | quantity | net revenue | aggregate gross margin")
    for label, low, high in bands:
        bm_rev = valid_revenue & (disc >= low) & (disc < high)
        bm_profit = valid_profit & (disc >= low) & (disc < high)
        band_net = float(np.nansum(net[bm_rev]))
        band_profit = float(np.nansum(profit[bm_profit]))
        band_net_for_margin = float(np.nansum(net[bm_profit]))
        band_margin = safe_divide(band_profit * 100, band_net_for_margin)
        log(f"{label} | {int(bm_rev.sum())} | {np.nansum(qty[bm_rev]):.0f} | {band_net:.2f} | {band_margin:.2f}%")
    log("Discount-band comparisons are descriptive; customers receiving discounts may differ from other customers.")

    section("PHASE 9 — RELATIONSHIPS AND SCENARIOS")
    # Correlation uses aligned rows with complete valid revenue fields.
    corr_mask = valid_revenue & np.isfinite(qty) & np.isfinite(disc) & np.isfinite(net)
    corr = np.corrcoef(qty[corr_mask], disc[corr_mask])[0, 1] if corr_mask.sum() > 1 else np.nan
    cov = np.cov(qty[corr_mask], disc[corr_mask])[0, 1] if corr_mask.sum() > 1 else np.nan
    log(f"Quantity/discount correlation={corr:.4f}; covariance={cov:.4f}; descriptive association only, not causation.")
    scenario_mask = valid_profit
    base_q = qty[scenario_mask]
    base_p = raw[scenario_mask, C["unit_price"]]
    base_c = raw[scenario_mask, C["unit_cost"]]
    base_d = raw[scenario_mask, C["discount_rate"]]
    baseline_net = np.sum(base_q * base_p * (1 - base_d))
    baseline_profit = baseline_net - np.sum(base_q * base_c)
    for label, alt_rate in [("Flat 5% discount", .05), ("Flat 10% discount", .10), ("Flat 15% discount", .15)]:
        sc_net = np.sum(base_q * base_p * (1 - alt_rate))
        sc_profit = sc_net - np.sum(base_q * base_c)
        log(f"{label}: net revenue={sc_net:.2f} (change {sc_net-baseline_net:+.2f}, {safe_divide((sc_net-baseline_net)*100, baseline_net):.2f}%); gross profit={sc_profit:.2f} (change {sc_profit-baseline_profit:+.2f})")
    log("Scenario assumptions: same valid rows, quantities and unit costs held constant; no demand response. These are scenarios, not forecasts.")

    section("PHASE 10 — BUILD A NUMPY PIPELINE")
    matrix = np.column_stack([daily, np.cumsum(daily)])
    log(f"Daily/cumulative matrix shape={matrix.shape}; transpose shape={matrix.T.shape}; flattened length={matrix.ravel().size}; split lengths={[len(x) for x in np.array_split(daily, 4)]}")
    log(f"vstack shape={np.vstack([daily[:5], daily[5:10]]).shape}; hstack length={np.hstack([daily[:5], daily[5:10]]).size}; expand_dims={np.expand_dims(daily[:3], 0).shape}; squeeze={np.squeeze(np.array([[1,2,3]])).shape}")
    log(f"cumprod demo={np.cumprod([1.01, 1.02, .99]).round(4).tolist()}; einsum gross check={np.einsum('i,i->', base_q, base_p):.2f}")

    section("PHASE 11 — DEBUG AND VALIDATE")
    try:
        np.array([1, 2, 3]) + np.array([1, 2])
    except ValueError as exc:
        log(f"Expected shape mismatch caught: {exc}")
    log(f"Broadcasting (3,1)+(1,3) -> {(np.ones((3,1))+np.ones((1,3))).shape}")
    log(f"int8 overflow demonstration: {(np.array([127], dtype=np.int8) + np.int8(1))[0]}")
    log(f"NaN propagation: mean={np.mean([1., np.nan, 3.])}; nanmean={np.nanmean([1., np.nan, 3.])}")
    arr = np.arange(5); view = arr[1:3]; copy = arr[1:3].copy(); view[0] = 99
    log(f"View changes original={arr.tolist()}; independent copy={copy.tolist()}")

    # Five independently hand-calculated rows from the valid-profit population.
    valid_idx = np.nonzero(valid_profit)[0]
    sample = np.random.default_rng(7).choice(valid_idx, size=5, replace=False)
    for i in sample:
        qv, pv, cv, dv = [float(raw[i, C[k]]) for k in ["quantity", "unit_price", "unit_cost", "discount_rate"]]
        hand_gross = qv * pv
        hand_net = hand_gross * (1 - dv)
        hand_profit = hand_net - qv * cv
        npt.assert_allclose([hand_gross, hand_net, hand_profit],
                            [gross[i], net[i], profit[i]], rtol=1e-10, atol=1e-8)
        log(f"Hand check transaction {raw[i, C['transaction_id']]:.0f}: gross={hand_gross:.2f}, net={hand_net:.2f}, profit={hand_profit:.2f} — PASS")
    npt.assert_allclose(np.nanmean([1., np.nan, 3.]), 2.)
    assert np.isnan(safe_divide(5, 0))
    try:
        np.arange(10).reshape(3, 4)
    except ValueError:
        log("Invalid reshape test caught — PASS")
    npt.assert_allclose(total_profit, net_for_profit - total_cogs, atol=1e-7)
    log("All numerical validation assertions passed.")

    section("TASK L — EXECUTIVE RECOMMENDATIONS")
    best_outlet = int(outlet_table[np.argmax(outlet_table[:, 2]), 0])
    best_profit_outlet = int(outlet_table[np.argmax(outlet_table[:, 4]), 0])
    top_units_product = int(product_table[np.argmax(product_table[:, 5]), 0])
    top_profit_product = int(product_table[np.argmax(product_table[:, 4]), 0])
    log(f"Finding 1: {OUTLETS[best_outlet]} leads net revenue (INR {outlet_table[best_outlet-1,2]:,.2f}); compare its operating practices with other outlets.")
    log(f"Finding 2: {PRODUCTS[top_units_product]} leads units, while {PRODUCTS[top_profit_product]} leads gross profit; prioritize both demand and contribution, not volume alone.")
    high_disc_rows = valid_profit & (disc >= .40)
    high_disc_margin = safe_divide(np.nansum(profit[high_disc_rows]) * 100, np.nansum(net[high_disc_rows]))
    log(f"Finding 3: {int(high_disc_rows.sum())} valid-profit records have discounts >=40%; their aggregate margin is {high_disc_margin:.2f}% (review discount approvals and contribution).")
    log("Recommendation: monitor outlet net revenue and gross profit weekly; product units and gross profit together; discount-band gross margin and quantity.")
    log("Limitation: only 30 days, synthetic 500-row dataset, no operating expenses, and no causal evidence.")
    log("Next check: obtain more months of transactions plus independently recorded daily inventory operations before making seasonality or waste claims.")

    # Save all output in a reproducible text report.
    write_report(report)
    print(f"\nSaved analysis report: {REPORT_PATH}")
    print(f"Saved generation log: {GENERATION_LOG}")
    print("\nCOMPLETED: FreshFlow assignment workflow finished.")


if __name__ == "__main__":
    main()

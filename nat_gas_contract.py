import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
#  1.  PRICE ESTIMATOR  (reused from previous work)
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv('/mnt/user-data/uploads/Nat_Gas.csv')
df['Dates']  = pd.to_datetime(df['Dates'], format='%m/%d/%y')
df['Prices'] = df['Prices'].astype(float)
df = df.sort_values('Dates').reset_index(drop=True)

t0         = df['Dates'].iloc[0]
days_arr   = (df['Dates'] - t0).dt.days.values
prices_arr = df['Prices'].values

cs = CubicSpline(days_arr, prices_arr)

def _seasonal(t, a, b, A, phi):
    return a * t + b + A * np.sin(2 * np.pi * t / 365.25 + phi)

popt, _ = curve_fit(_seasonal, days_arr, prices_arr, p0=[0.001, 10, 0.5, 0])

def estimate_price(date_str: str) -> float:
    """Return estimated gas price ($/MMBtu) for any date string."""
    dt   = pd.to_datetime(date_str)
    d    = (dt - t0).days
    if days_arr[0] <= d <= days_arr[-1]:
        return float(cs(d))
    return float(_seasonal(d, *popt))


# ══════════════════════════════════════════════════════════════════════════════
#  2.  CONTRACT PRICING MODEL
# ══════════════════════════════════════════════════════════════════════════════
def price_storage_contract(
    injection_dates:    list,   # list of date strings for buying/injecting gas
    withdrawal_dates:   list,   # list of date strings for selling/withdrawing gas
    injection_prices:   list | None = None,   # $/MMBtu at each injection   (None = use model)
    withdrawal_prices:  list | None = None,   # $/MMBtu at each withdrawal  (None = use model)
    injection_rate:     float = 1_000_000,    # MMBtu per injection event
    withdrawal_rate:    float = 1_000_000,    # MMBtu per withdrawal event
    max_storage:        float = 10_000_000,   # MMBtu maximum capacity
    storage_cost_mth:   float = 100_000,      # $ per month of storage
    injection_cost:     float = 10_000,       # $ per injection event (per 1M MMBtu unit)
    withdrawal_cost:    float = 10_000,       # $ per withdrawal event (per 1M MMBtu unit)
    transport_cost:     float = 50_000,       # $ per transport leg (inject + withdraw each)
    verbose:            bool  = True,
) -> dict:
    """
    Price a natural gas storage contract.

    Parameters
    ----------
    injection_dates    : dates on which gas is purchased and injected
    withdrawal_dates   : dates on which gas is withdrawn and sold
    injection_prices   : override buy prices ($/MMBtu); uses price model if None
    withdrawal_prices  : override sell prices ($/MMBtu); uses price model if None
    injection_rate     : volume injected per event (MMBtu)
    withdrawal_rate    : volume withdrawn per event (MMBtu)
    max_storage        : hard capacity ceiling (MMBtu)
    storage_cost_mth   : fixed monthly storage fee ($)
    injection_cost     : variable cost per injection event ($)
    withdrawal_cost    : variable cost per withdrawal event ($)
    transport_cost     : cost per transport leg – charged once per inject and once per withdraw ($)

    Returns
    -------
    dict with full cash-flow breakdown and contract value
    """
    inj_dates  = [pd.Timestamp(d) for d in injection_dates]
    with_dates = [pd.Timestamp(d) for d in withdrawal_dates]

    # ── resolve prices ────────────────────────────────────────────────────────
    if injection_prices is None:
        injection_prices = [estimate_price(str(d.date())) for d in inj_dates]
    if withdrawal_prices is None:
        withdrawal_prices = [estimate_price(str(d.date())) for d in with_dates]

    # ── validate storage capacity ─────────────────────────────────────────────
    events = (
        [(d, 'inject',   injection_rate)   for d in inj_dates] +
        [(d, 'withdraw', withdrawal_rate)  for d in with_dates]
    )
    events.sort(key=lambda x: x[0])

    inventory = 0.0
    for dt, etype, vol in events:
        if etype == 'inject':
            inventory += vol
            if inventory > max_storage + 1e-6:
                raise ValueError(
                    f"Storage overflow on {dt.date()}: "
                    f"would hold {inventory:,.0f} MMBtu > max {max_storage:,.0f} MMBtu"
                )
        else:
            inventory -= vol
            if inventory < -1e-6:
                raise ValueError(
                    f"Withdrawal on {dt.date()} exceeds available inventory "
                    f"({inventory:,.0f} MMBtu)."
                )

    # ── cash flows ────────────────────────────────────────────────────────────
    # Revenue from selling gas
    revenue = sum(p * withdrawal_rate for p in withdrawal_prices)

    # Cost of buying gas
    purchase_cost = sum(p * injection_rate for p in injection_prices)

    # Storage cost: months between first injection and last withdrawal
    all_dates     = sorted(inj_dates + with_dates)
    storage_months = (
        (all_dates[-1] - all_dates[0]).days / 30.44
    )
    total_storage_cost = storage_cost_mth * storage_months

    # Variable injection / withdrawal costs (scaled per 1M MMBtu)
    scale = 1_000_000
    total_inj_cost  = injection_cost  * (injection_rate  / scale) * len(inj_dates)
    total_with_cost = withdrawal_cost * (withdrawal_rate / scale) * len(with_dates)

    # Transport cost: one leg in + one leg out per pair of events
    total_transport = transport_cost * (len(inj_dates) + len(with_dates))

    # ── contract value ────────────────────────────────────────────────────────
    total_costs = (purchase_cost + total_storage_cost +
                   total_inj_cost + total_with_cost + total_transport)
    contract_value = revenue - total_costs

    result = {
        "contract_value":       contract_value,
        "revenue":              revenue,
        "purchase_cost":        purchase_cost,
        "storage_cost":         total_storage_cost,
        "injection_cost":       total_inj_cost,
        "withdrawal_cost":      total_with_cost,
        "transport_cost":       total_transport,
        "total_costs":          total_costs,
        "storage_months":       storage_months,
        "injection_prices":     injection_prices,
        "withdrawal_prices":    withdrawal_prices,
        "net_volume_MMBtu":     withdrawal_rate * len(with_dates),
    }

    if verbose:
        _print_report(result, injection_dates, withdrawal_dates,
                      injection_rate, withdrawal_rate)
    return result


def _print_report(r, inj_dates, with_dates, inj_rate, with_rate):
    sep = "─" * 55
    print(f"\n{'═'*55}")
    print(f"  NATURAL GAS STORAGE CONTRACT — VALUATION REPORT")
    print(f"{'═'*55}")

    print(f"\n📅  Injection schedule  ({len(inj_dates)} event(s), {inj_rate:,.0f} MMBtu each):")
    for d, p in zip(inj_dates, r['injection_prices']):
        print(f"      {d}   buy  @ ${p:.4f}/MMBtu")

    print(f"\n📅  Withdrawal schedule  ({len(with_dates)} event(s), {with_rate:,.0f} MMBtu each):")
    for d, p in zip(with_dates, r['withdrawal_prices']):
        print(f"      {d}   sell @ ${p:.4f}/MMBtu")

    print(f"\n{sep}")
    print(f"  CASH FLOWS")
    print(sep)
    print(f"  {'Revenue (gas sales)':<35}  ${r['revenue']:>14,.2f}")
    print(f"  {'Purchase cost (gas bought)':<35} -${r['purchase_cost']:>13,.2f}")
    print(f"  {'Storage cost ({:.1f} months)':<35} -${r['storage_cost']:>13,.2f}".format(
          r['storage_months']))
    print(f"  {'Injection fees':<35} -${r['injection_cost']:>13,.2f}")
    print(f"  {'Withdrawal fees':<35} -${r['withdrawal_cost']:>13,.2f}")
    print(f"  {'Transport costs':<35} -${r['transport_cost']:>13,.2f}")
    print(sep)
    sign = "+" if r['contract_value'] >= 0 else ""
    print(f"  {'CONTRACT VALUE':<35}  {sign}${r['contract_value']:>13,.2f}")
    print(f"{'═'*55}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  3.  TEST CASES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "█"*55)
print("  TEST CASE 1 — Simple single buy/sell (no override)")
print("█"*55)
r1 = price_storage_contract(
    injection_dates   = ['2024-06-30'],
    withdrawal_dates  = ['2024-12-31'],
    injection_rate    = 1_000_000,
    withdrawal_rate   = 1_000_000,
    max_storage       = 5_000_000,
    storage_cost_mth  = 100_000,
    injection_cost    = 10_000,
    withdrawal_cost   = 10_000,
    transport_cost    = 50_000,
)

print("\n" + "█"*55)
print("  TEST CASE 2 — Known prices (textbook example)")
print("█"*55)
r2 = price_storage_contract(
    injection_dates   = ['2024-06-30'],
    withdrawal_dates  = ['2024-10-31'],
    injection_prices  = [2.0],
    withdrawal_prices = [3.0],
    injection_rate    = 1_000_000,
    withdrawal_rate   = 1_000_000,
    max_storage       = 5_000_000,
    storage_cost_mth  = 100_000,
    injection_cost    = 10_000,
    withdrawal_cost   = 10_000,
    transport_cost    = 50_000,
)

print("\n" + "█"*55)
print("  TEST CASE 3 — Multi-injection, multi-withdrawal")
print("█"*55)
r3 = price_storage_contract(
    injection_dates   = ['2024-04-30', '2024-05-31', '2024-06-30'],
    withdrawal_dates  = ['2024-11-30', '2024-12-31', '2025-01-31'],
    injection_rate    = 1_000_000,
    withdrawal_rate   = 1_000_000,
    max_storage       = 5_000_000,
    storage_cost_mth  = 100_000,
    injection_cost    = 10_000,
    withdrawal_cost   = 10_000,
    transport_cost    = 50_000,
)

print("\n" + "█"*55)
print("  TEST CASE 4 — Client's winter bet (high injection rate)")
print("█"*55)
r4 = price_storage_contract(
    injection_dates   = ['2024-07-31', '2024-08-31'],
    withdrawal_dates  = ['2025-01-31', '2025-02-28'],
    injection_rate    = 2_000_000,
    withdrawal_rate   = 2_000_000,
    max_storage       = 10_000_000,
    storage_cost_mth  = 150_000,
    injection_cost    = 10_000,
    withdrawal_cost   = 10_000,
    transport_cost    = 50_000,
)

# ══════════════════════════════════════════════════════════════════════════════
#  4.  VISUALISATION — sensitivity of contract value to withdrawal date
# ══════════════════════════════════════════════════════════════════════════════
withdrawal_test_dates = pd.date_range('2024-10-01', '2025-09-30', freq='MS')
values = []
for wd in withdrawal_test_dates:
    try:
        res = price_storage_contract(
            injection_dates  = ['2024-06-30'],
            withdrawal_dates = [str(wd.date())],
            injection_rate   = 1_000_000,
            withdrawal_rate  = 1_000_000,
            max_storage      = 5_000_000,
            storage_cost_mth = 100_000,
            injection_cost   = 10_000,
            withdrawal_cost  = 10_000,
            transport_cost   = 50_000,
            verbose          = False,
        )
        values.append(res['contract_value'])
    except Exception:
        values.append(np.nan)

fig, axes = plt.subplots(2, 1, figsize=(13, 9))
fig.patch.set_facecolor('#F7F9FC')
fig.suptitle('Natural Gas Storage Contract — Sensitivity Analysis',
             fontsize=13, fontweight='bold', y=0.98)

# Panel 1 — contract value vs withdrawal date
ax = axes[0]
ax.set_facecolor('#F7F9FC')
colors = ['#2CA02C' if v > 0 else '#D62728' for v in values]
ax.bar(withdrawal_test_dates, values, color=colors, width=20, edgecolor='white', zorder=3)
ax.axhline(0, color='black', lw=0.8)
ax.set_title('Contract Value vs Withdrawal Date  (inject: Jun 2024, 1M MMBtu)',
             fontsize=11, fontweight='bold')
ax.set_ylabel('Contract Value ($)', fontsize=10)
ax.set_xlabel('Withdrawal Date', fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e3:,.0f}K'))
ax.grid(True, alpha=0.25, linestyle='--')

# Panel 2 — gas price spread (sell - buy) over the same horizon
buy_price  = estimate_price('2024-06-30')
sell_prices = [estimate_price(str(d.date())) for d in withdrawal_test_dates]
spread      = [s - buy_price for s in sell_prices]

ax2 = axes[1]
ax2.set_facecolor('#F7F9FC')
s_colors = ['#2CA02C' if s > 0 else '#D62728' for s in spread]
ax2.bar(withdrawal_test_dates, spread, color=s_colors, width=20, edgecolor='white', zorder=3)
ax2.axhline(0, color='black', lw=0.8)
ax2.set_title(f'Price Spread (Sell − Buy)  |  Buy price: ${buy_price:.4f}/MMBtu',
              fontsize=11, fontweight='bold')
ax2.set_ylabel('Spread ($/MMBtu)', fontsize=10)
ax2.set_xlabel('Withdrawal Date', fontsize=10)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)
ax2.grid(True, alpha=0.25, linestyle='--')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/contract_pricing.png', dpi=150,
            bbox_inches='tight', facecolor='#F7F9FC')
plt.close()
print("Sensitivity chart saved.")

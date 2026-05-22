"""
=====================================================================
  VALUE AT RISK (VaR) BACKTESTING
  Author : Tanusree Saha
  Purpose: Quantitative Finance Portfolio Project
=====================================================================

WHAT THIS PROJECT DOES:
    1. Calculates VaR using THREE methods:
         - Historical Simulation  (non-parametric)
         - Parametric VaR         (variance-covariance, assumes normal)
         - Monte Carlo VaR        (simulated P&L distribution)
    2. Backtests each model against actual portfolio returns
    3. Applies the Basel III Traffic Light test to evaluate model quality
    4. Visualises the P&L distribution, VaR breaches, and model comparison

FINANCIAL CONCEPTS COVERED:
    - Value at Risk (VaR) definition and confidence levels
    - Three industry-standard VaR methodologies
    - Backtesting: counting exceptions (VaR breaches)
    - Basel III Traffic Light framework (Green / Amber / Red)
    - Kupiec POF Test (statistical test for model validity)
    - Conditional VaR (CVaR / Expected Shortfall)

WHY THIS MATTERS:
    VaR is the primary risk metric used by banks worldwide.
    Under Basel III, banks MUST backtest their internal VaR models
    against 250 trading days of actual losses. Too many exceptions
    and the regulator imposes a capital multiplier — directly
    affecting the bank's profitability.
=====================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


# ─────────────────────────────────────────────
#  1. GENERATE SYNTHETIC PORTFOLIO RETURNS
# ─────────────────────────────────────────────

def generate_portfolio_returns(n_days=750, mu=0.0003, sigma=0.012,
                                include_stress=True):
    """
    Simulate daily portfolio returns with realistic features:
      - Normal returns most of the time
      - Fat tails (occasional large moves)
      - Two stress periods (simulating market crises)

    Parameters
    ----------
    n_days        : int   – Number of trading days
    mu            : float – Daily mean return
    sigma         : float – Daily volatility
    include_stress: bool  – Whether to include stress periods

    Returns
    -------
    returns : pd.Series – Daily P&L returns with date index
    """
    # Base returns from normal distribution
    returns = np.random.normal(mu, sigma, n_days)

    # Add fat tails: occasional large shocks (t-distribution draws)
    fat_tail_days = np.random.choice(n_days, size=int(n_days * 0.03), replace=False)
    returns[fat_tail_days] += np.random.standard_t(df=3, size=len(fat_tail_days)) * sigma

    if include_stress:
        # Stress period 1: 15-day drawdown (e.g. credit event)
        stress1 = np.random.randint(150, 300)
        returns[stress1:stress1+15] += np.random.normal(-0.025, 0.015, 15)

        # Stress period 2: 10-day volatility spike (e.g. rates shock)
        stress2 = np.random.randint(500, 620)
        returns[stress2:stress2+10] += np.random.normal(-0.018, 0.020, 10)

    # Create date index (business days)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    return pd.Series(returns, index=dates, name='Portfolio Return')


# ─────────────────────────────────────────────
#  2. VaR METHODS
# ─────────────────────────────────────────────

def var_historical(returns, confidence=0.99, window=250):
    """
    Historical Simulation VaR.

    Method: Sort the last `window` days of actual returns.
            VaR = the loss at the (1-confidence) percentile.

    Pros: No distributional assumptions, captures fat tails.
    Cons: Entirely dependent on history; slow to adapt.

    Returns: Series of daily VaR estimates (positive = loss amount)
    """
    var_series = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(returns)):
        window_returns = returns.iloc[i-window:i]
        var_series.iloc[i] = -np.percentile(window_returns, (1 - confidence) * 100)
    return var_series.dropna()


def var_parametric(returns, confidence=0.99, window=250):
    """
    Parametric (Variance-Covariance) VaR.

    Method: Assumes returns are normally distributed.
            VaR = mu - z * sigma
            where z = inverse normal CDF at confidence level.

    Pros: Simple, fast, analytically tractable.
    Cons: Underestimates risk when returns have fat tails.

    z-scores: 90% → 1.282, 95% → 1.645, 99% → 2.326, 99.9% → 3.090
    """
    z = stats.norm.ppf(confidence)
    var_series = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(returns)):
        window_returns = returns.iloc[i-window:i]
        mu_w    = window_returns.mean()
        sigma_w = window_returns.std()
        var_series.iloc[i] = -(mu_w - z * sigma_w)
    return var_series.dropna()


def var_monte_carlo(returns, confidence=0.99, window=250,
                    n_simulations=10_000):
    """
    Monte Carlo VaR.

    Method: Fit a normal distribution to recent returns,
            simulate n_simulations future returns,
            take the loss at the (1-confidence) percentile.

    Pros: Flexible — can extend to non-normal distributions,
          correlated multi-asset portfolios, non-linear positions.
    Cons: Computationally intensive; model risk in assumptions.
    """
    var_series = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(returns)):
        window_returns = returns.iloc[i-window:i]
        mu_w    = window_returns.mean()
        sigma_w = window_returns.std()
        simulated = np.random.normal(mu_w, sigma_w, n_simulations)
        var_series.iloc[i] = -np.percentile(simulated, (1 - confidence) * 100)
    return var_series.dropna()


# ─────────────────────────────────────────────
#  3. CONDITIONAL VaR (Expected Shortfall)
# ─────────────────────────────────────────────

def cvar_historical(returns, confidence=0.99, window=250):
    """
    Conditional VaR (CVaR) / Expected Shortfall (ES).

    CVaR = average loss GIVEN that the loss exceeds VaR.
    It answers: "When things go badly, how bad on average?"

    CVaR is more risk-sensitive than VaR and is the basis
    for Basel IV's FRTB (Fundamental Review of the Trading Book).
    """
    cvar_series = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(returns)):
        window_returns = returns.iloc[i-window:i]
        var_threshold = np.percentile(window_returns, (1 - confidence) * 100)
        tail_losses = window_returns[window_returns <= var_threshold]
        cvar_series.iloc[i] = -tail_losses.mean() if len(tail_losses) > 0 else np.nan
    return cvar_series.dropna()


# ─────────────────────────────────────────────
#  4. BACKTESTING
# ─────────────────────────────────────────────

def backtest_var(returns, var_series, confidence=0.99):
    """
    Backtest a VaR model.

    An 'exception' (breach) occurs when the actual daily loss
    exceeds the VaR estimate.

    At 99% confidence over 250 days, we EXPECT ~2.5 exceptions.
    Too many → model underestimates risk.
    Too few  → model is overly conservative (wastes capital).

    Returns
    -------
    dict with: exceptions, exception_rate, breach dates, aligned series
    """
    # Align: only days where both actual returns and VaR exist
    aligned_returns = returns.loc[var_series.index]
    exceptions = aligned_returns < -var_series

    n_exceptions    = exceptions.sum()
    n_days          = len(exceptions)
    exception_rate  = n_exceptions / n_days
    expected_rate   = 1 - confidence
    expected_n      = expected_rate * n_days

    return {
        'n_exceptions'   : int(n_exceptions),
        'n_days'         : n_days,
        'exception_rate' : exception_rate,
        'expected_rate'  : expected_rate,
        'expected_n'     : expected_n,
        'exceptions_mask': exceptions,
        'returns_aligned': aligned_returns,
        'var_series'     : var_series,
    }


# ─────────────────────────────────────────────
#  5. BASEL III TRAFFIC LIGHT TEST
# ─────────────────────────────────────────────

def basel_traffic_light(n_exceptions, n_days=250):
    """
    Basel III Traffic Light Framework.

    Based on 250 trading days (1 year), regulators classify:
      Green  (0-4 exceptions)  : Model acceptable
      Amber  (5-9 exceptions)  : Scrutiny + possible capital add-on
      Red    (10+ exceptions)  : Model rejected, mandatory capital penalty

    Capital multiplier:
      Green  → multiplier = 3.00 (minimum)
      Amber  → multiplier = 3.40 – 3.85
      Red    → multiplier = 4.00

    Higher multiplier = more regulatory capital required = lower ROE.
    """
    if n_exceptions <= 4:
        zone       = 'GREEN'
        multiplier = 3.00
        action     = 'Model acceptable. No action required.'
    elif n_exceptions <= 9:
        zone       = 'AMBER'
        multiplier = 3.00 + (n_exceptions - 4) * 0.20
        action     = 'Investigate model. Capital add-on may apply.'
    else:
        zone       = 'RED'
        multiplier = 4.00
        action     = 'Model rejected. Mandatory capital penalty.'

    return {
        'zone'              : zone,
        'n_exceptions'      : n_exceptions,
        'capital_multiplier': round(multiplier, 2),
        'action'            : action,
    }


# ─────────────────────────────────────────────
#  6. KUPIEC POF TEST
# ─────────────────────────────────────────────

def kupiec_pof_test(n_exceptions, n_days, confidence=0.99):
    """
    Kupiec Proportion of Failures (POF) Test.

    A formal statistical test of whether the observed exception
    rate is consistent with the model's stated confidence level.

    H0: True exception rate = (1 - confidence)
    H1: True exception rate ≠ (1 - confidence)

    Uses a Likelihood Ratio test statistic ~ Chi-squared(1).
    Reject H0 if LR > 3.841 (5% significance level).
    """
    p = 1 - confidence          # Expected failure rate
    x = n_exceptions            # Observed failures
    T = n_days

    if x == 0:
        lr_stat = -2 * (T * np.log(1 - p))
    else:
        p_hat = x / T           # Observed failure rate
        lr_stat = -2 * (
            x * np.log(p / p_hat) + (T - x) * np.log((1 - p) / (1 - p_hat))
        )

    p_value  = 1 - stats.chi2.cdf(lr_stat, df=1)
    critical = stats.chi2.ppf(0.95, df=1)   # 3.841

    return {
        'LR Statistic' : round(lr_stat, 4),
        'Critical Value (5%)': round(critical, 4),
        'p-value'      : round(p_value, 4),
        'Reject H0'    : lr_stat > critical,
        'Conclusion'   : 'Model REJECTED (too many/few exceptions)'
                         if lr_stat > critical
                         else 'Model ACCEPTED (exceptions consistent with confidence level)'
    }


# ─────────────────────────────────────────────
#  7. VISUALISATION
# ─────────────────────────────────────────────

def plot_backtest_results(returns, bt_hist, bt_param, bt_mc, cvar_s):
    fig = plt.figure(figsize=(18, 13))
    fig.patch.set_facecolor('#0D1117')
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

    BG       = '#0D1117'
    PANEL    = '#161B22'
    GRID_C   = '#2A2A3A'
    TEXT_C   = '#E0E0E0'
    GREEN    = '#00C896'
    RED      = '#FF4444'
    AMBER    = '#FFB347'
    BLUE     = '#4A9EFF'
    PURPLE   = '#C084FC'
    GOLD     = '#FFD700'

    # ── Panel 1: Cumulative P&L ──
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor(PANEL)
    cum_ret = (1 + returns).cumprod() - 1
    ax1.plot(cum_ret.index, cum_ret * 100, color=BLUE, linewidth=1.2, label='Cumulative Return')
    ax1.fill_between(cum_ret.index, cum_ret * 100, 0,
                     where=cum_ret < 0, color=RED, alpha=0.15)
    ax1.axhline(0, color=GRID_C, linewidth=0.8)
    ax1.set_title('Cumulative Portfolio Return with Drawdown Regions',
                  color=TEXT_C, fontsize=11, fontweight='bold')
    ax1.set_ylabel('Cumulative Return (%)', color=TEXT_C, fontsize=9)
    ax1.tick_params(colors=TEXT_C)
    ax1.grid(True, color=GRID_C, linewidth=0.5)
    ax1.legend(fontsize=9, facecolor=PANEL, labelcolor=TEXT_C)
    for spine in ax1.spines.values(): spine.set_color(GRID_C)

    # ── Panel 2: VaR Backtest — Historical ──
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor(PANEL)
    r_a = bt_hist['returns_aligned']
    v_a = bt_hist['var_series']
    exc = bt_hist['exceptions_mask']
    ax2.plot(r_a.index, r_a * 100, color=BLUE, linewidth=0.6, alpha=0.7, label='Daily Return')
    ax2.plot(v_a.index, -v_a * 100, color=GREEN, linewidth=1.2, label='Historical VaR (99%)')
    ax2.scatter(r_a[exc].index, r_a[exc] * 100, color=RED, s=20, zorder=5,
                label=f'Exceptions ({bt_hist["n_exceptions"]})')
    ax2.set_title(f'Historical VaR Backtest  |  {bt_hist["n_exceptions"]} exceptions',
                  color=TEXT_C, fontsize=10, fontweight='bold')
    ax2.set_ylabel('Return (%)', color=TEXT_C, fontsize=9)
    ax2.tick_params(colors=TEXT_C)
    ax2.grid(True, color=GRID_C, linewidth=0.5)
    ax2.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT_C)
    for spine in ax2.spines.values(): spine.set_color(GRID_C)

    # ── Panel 3: VaR Backtest — Parametric ──
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor(PANEL)
    r_p = bt_param['returns_aligned']
    v_p = bt_param['var_series']
    exc_p = bt_param['exceptions_mask']
    ax3.plot(r_p.index, r_p * 100, color=BLUE, linewidth=0.6, alpha=0.7, label='Daily Return')
    ax3.plot(v_p.index, -v_p * 100, color=AMBER, linewidth=1.2, label='Parametric VaR (99%)')
    ax3.scatter(r_p[exc_p].index, r_p[exc_p] * 100, color=RED, s=20, zorder=5,
                label=f'Exceptions ({bt_param["n_exceptions"]})')
    ax3.set_title(f'Parametric VaR Backtest  |  {bt_param["n_exceptions"]} exceptions',
                  color=TEXT_C, fontsize=10, fontweight='bold')
    ax3.set_ylabel('Return (%)', color=TEXT_C, fontsize=9)
    ax3.tick_params(colors=TEXT_C)
    ax3.grid(True, color=GRID_C, linewidth=0.5)
    ax3.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT_C)
    for spine in ax3.spines.values(): spine.set_color(GRID_C)

    # ── Panel 4: Return Distribution with VaR lines ──
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor(PANEL)
    ax4.hist(returns * 100, bins=80, color=BLUE, alpha=0.6, density=True, label='Actual Returns')
    last_var_h = bt_hist['var_series'].iloc[-1]
    last_var_p = bt_param['var_series'].iloc[-1]
    last_cvar  = cvar_s.iloc[-1]
    ax4.axvline(-last_var_h * 100, color=GREEN,  linewidth=2, linestyle='--', label=f'Hist VaR  = {last_var_h*100:.2f}%')
    ax4.axvline(-last_var_p * 100, color=AMBER,  linewidth=2, linestyle='--', label=f'Param VaR = {last_var_p*100:.2f}%')
    ax4.axvline(-last_cvar  * 100, color=PURPLE, linewidth=2, linestyle=':',  label=f'CVaR (ES) = {last_cvar*100:.2f}%')
    x = np.linspace(returns.min() * 100, returns.max() * 100, 300)
    ax4.plot(x, stats.norm.pdf(x, returns.mean()*100, returns.std()*100),
             color=GOLD, linewidth=1.5, alpha=0.8, label='Normal fit')
    ax4.set_title('Return Distribution with VaR & CVaR Thresholds',
                  color=TEXT_C, fontsize=10, fontweight='bold')
    ax4.set_xlabel('Daily Return (%)', color=TEXT_C, fontsize=9)
    ax4.set_ylabel('Density', color=TEXT_C, fontsize=9)
    ax4.tick_params(colors=TEXT_C)
    ax4.grid(True, color=GRID_C, linewidth=0.5)
    ax4.legend(fontsize=7.5, facecolor=PANEL, labelcolor=TEXT_C)
    for spine in ax4.spines.values(): spine.set_color(GRID_C)

    # ── Panel 5: Method Comparison Bar Chart ──
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor(PANEL)
    methods    = ['Historical', 'Parametric', 'Monte Carlo']
    exceptions = [bt_hist['n_exceptions'], bt_param['n_exceptions'], bt_mc['n_exceptions']]
    colors     = []
    for e in exceptions:
        if e <= 4:   colors.append(GREEN)
        elif e <= 9: colors.append(AMBER)
        else:        colors.append(RED)

    bars = ax5.bar(methods, exceptions, color=colors, alpha=0.8, width=0.5)
    ax5.axhline(bt_hist['expected_n'], color=GOLD, linewidth=1.5,
                linestyle='--', label=f'Expected exceptions ({bt_hist["expected_n"]:.1f})')
    ax5.axhline(4, color=GREEN, linewidth=1, linestyle=':', alpha=0.5, label='Green zone limit (4)')
    ax5.axhline(9, color=AMBER, linewidth=1, linestyle=':', alpha=0.5, label='Amber zone limit (9)')
    for bar, val in zip(bars, exceptions):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 str(val), ha='center', color=TEXT_C, fontsize=11, fontweight='bold')
    ax5.set_title('Exceptions by VaR Method — Basel III Zones',
                  color=TEXT_C, fontsize=10, fontweight='bold')
    ax5.set_ylabel('Number of Exceptions (250-day window)', color=TEXT_C, fontsize=9)
    ax5.tick_params(colors=TEXT_C)
    ax5.grid(True, color=GRID_C, linewidth=0.5, axis='y')
    ax5.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT_C)
    for spine in ax5.spines.values(): spine.set_color(GRID_C)

    fig.suptitle('Value at Risk (VaR) Backtesting — Basel III Framework',
                 color=TEXT_C, fontsize=14, fontweight='bold', y=1.01)

    plt.savefig('/mnt/user-data/outputs/var_backtesting_analysis.png',
                dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print("Chart saved.")


# ─────────────────────────────────────────────
#  8. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 65)
    print("  VALUE AT RISK (VaR) BACKTESTING — Basel III Framework")
    print("=" * 65)

    # Generate 750 days of synthetic portfolio returns
    returns = generate_portfolio_returns(n_days=750)
    print(f"\n  Portfolio: {len(returns)} trading days simulated")
    print(f"  Daily mean return : {returns.mean()*100:.4f}%")
    print(f"  Daily volatility  : {returns.std()*100:.4f}%")
    print(f"  Min daily return  : {returns.min()*100:.4f}%")
    print(f"  Max daily return  : {returns.max()*100:.4f}%")
    print(f"  Skewness          : {returns.skew():.4f}")
    print(f"  Kurtosis (excess) : {returns.kurt():.4f}  (>0 = fat tails)")

    CONFIDENCE = 0.99
    WINDOW     = 250

    # ── Compute VaR ──
    print(f"\n── Computing VaR (confidence={CONFIDENCE*100:.0f}%, window={WINDOW} days) ──")
    print("  Running Historical Simulation...")
    var_hist  = var_historical(returns, CONFIDENCE, WINDOW)
    print("  Running Parametric (Normal)...")
    var_param = var_parametric(returns, CONFIDENCE, WINDOW)
    print("  Running Monte Carlo (10,000 sims per day)...")
    var_mc    = var_monte_carlo(returns, CONFIDENCE, WINDOW, n_simulations=10_000)
    print("  Computing CVaR (Expected Shortfall)...")
    cvar_s    = cvar_historical(returns, CONFIDENCE, WINDOW)

    # Most recent estimates
    print(f"\n── Latest VaR Estimates (most recent trading day) ──")
    print(f"  Historical VaR  : {var_hist.iloc[-1]*100:.4f}%")
    print(f"  Parametric VaR  : {var_param.iloc[-1]*100:.4f}%")
    print(f"  Monte Carlo VaR : {var_mc.iloc[-1]*100:.4f}%")
    print(f"  CVaR (ES)       : {cvar_s.iloc[-1]*100:.4f}%")
    print(f"  Note: CVaR > VaR always (tail average is worse than tail boundary)")

    # ── Backtest ──
    print(f"\n── Backtesting over last {WINDOW} trading days ──")
    bt_hist  = backtest_var(returns, var_hist,  CONFIDENCE)
    bt_param = backtest_var(returns, var_param, CONFIDENCE)
    bt_mc    = backtest_var(returns, var_mc,    CONFIDENCE)

    for name, bt in [('Historical', bt_hist), ('Parametric', bt_param), ('Monte Carlo', bt_mc)]:
        print(f"\n  {name}:")
        print(f"    Exceptions     : {bt['n_exceptions']} / {bt['n_days']} days")
        print(f"    Exception rate : {bt['exception_rate']*100:.2f}%  "
              f"(expected: {bt['expected_rate']*100:.2f}%)")

    # ── Basel Traffic Light ──
    print(f"\n── Basel III Traffic Light Test (250-day window) ──")
    last_250_hist  = backtest_var(returns.iloc[-250:],
                                   var_hist.iloc[-250:],  CONFIDENCE)
    last_250_param = backtest_var(returns.iloc[-250:],
                                   var_param.iloc[-250:], CONFIDENCE)
    last_250_mc    = backtest_var(returns.iloc[-250:],
                                   var_mc.iloc[-250:],    CONFIDENCE)

    for name, bt_250 in [('Historical', last_250_hist),
                          ('Parametric', last_250_param),
                          ('Monte Carlo', last_250_mc)]:
        tl = basel_traffic_light(bt_250['n_exceptions'])
        print(f"\n  {name} VaR — {tl['zone']} ZONE")
        print(f"    Exceptions in last 250 days: {tl['n_exceptions']}")
        print(f"    Capital multiplier         : {tl['capital_multiplier']}")
        print(f"    Regulatory action          : {tl['action']}")

    # ── Kupiec POF Test ──
    print(f"\n── Kupiec POF Test (H0: model exception rate = {(1-CONFIDENCE)*100:.0f}%) ──")
    for name, bt_250 in [('Historical', last_250_hist),
                          ('Parametric', last_250_param),
                          ('Monte Carlo', last_250_mc)]:
        kupiec = kupiec_pof_test(bt_250['n_exceptions'], bt_250['n_days'], CONFIDENCE)
        print(f"\n  {name}:")
        for k, v in kupiec.items():
            print(f"    {k:25s}: {v}")

    # ── Sensitivity: VaR at different confidence levels ──
    print(f"\n── VaR Sensitivity to Confidence Level (Historical, latest estimate) ──")
    print(f"  {'Confidence':>12}  {'VaR':>10}  {'CVaR':>10}  {'CVaR/VaR':>10}")
    for conf in [0.90, 0.95, 0.99, 0.995, 0.999]:
        v = -np.percentile(returns.iloc[-250:], (1-conf)*100)
        tail = returns.iloc[-250:][returns.iloc[-250:] <= -v]
        cv = -tail.mean() if len(tail) > 0 else v
        print(f"  {conf*100:>10.1f}%  {v*100:>9.4f}%  {cv*100:>9.4f}%  {cv/v:>10.3f}x")

    # ── Plot ──
    print(f"\n── Generating Charts ──")
    plot_backtest_results(returns, bt_hist, bt_param, bt_mc, cvar_s)
    print("\nDone. Chart saved to outputs folder.")

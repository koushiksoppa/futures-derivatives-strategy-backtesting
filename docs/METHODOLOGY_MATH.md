# Methodology and mathematics (T6 risk engine)

Every formula below is implemented in `fdsb` and checked against an analytical result, a
hand calculation or a published worked example (references at the end). No external
benchmark datasets were downloaded and no `arch` / `statsmodels` packages are used.

## 1. Valuation

Black-76 for an option on a futures price F, strike K, time T (ACT/365), volatility sigma,
rate r:

    d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)
    call = e^(-rT) [F N(d1) - K N(d2)],   put = e^(-rT) [K N(-d2) - F N(-d1)]

At T <= 0 the value is the intrinsic value. Futures legs are valued at F. Position value =
value per unit x side x lots x lot size x multiplier. `fdsb.options.payoff.leg_value` is the
single implementation; tests check it equals `black76.price`, the T5 theoretical P&L, the T5
Greeks by finite differences (several lot sizes and multipliers) and cash settlement at expiry.

## 2. Accounting (average cost)

For a fill of signed quantity q at price p on a contract with point value v = lot size x
multiplier:
* same direction: avg <- (|pos| avg + |q| p) / (|pos| + |q|);
* reducing: realized += min(|q|, |pos|) x (p - avg) x sign(pos) x v; a flip opens the remainder
  at p.

Unrealized = pos x (mark - avg) x v; cash = initial - sum(q p v) - fees;
equity = cash + sum(pos x mark x v) = initial + realized + unrealized - fees.

## 3. Path generation

GBM (P measure with drift mu, Q measure with drift 0 for futures or r - q for spot):

    S_{t+dt} = S_t exp[(mu - sigma^2/2) dt + sigma sqrt(dt) Z],   Z = L e,  L L' = correlation

Checks: E[ln S_T/S_0] = (mu - sigma^2/2) T, Var = sigma^2 T, E[S_T] = S_0 e^(mu T),
correlation of log returns = input correlation (z-tests and Kolmogorov-Smirnov).

Calibration from n daily log returns x_i: sigma = sd(x) sqrt(252), mu = mean(x) 252 + sigma^2/2,
standard error of the annualised log drift = sigma sqrt(252 / n). With 12 years of data the
standard error is about 5 % a year for an equity index - the drift is not a forecast.

Stationary bootstrap (Politis-Romano): blocks start at random rows, lengths geometric with mean
L; rows are resampled whole so contemporaneous correlation is preserved.

## 4. Monte Carlo pricing

    V = e^(-rT) mean(payoff_i),   s.e. = sd(payoff) / sqrt(n)

With antithetic pairs the standard error uses the n/2 pair means. Checked: within 4 s.e. of
Black-76; s.e. x sqrt(n) constant; put-call parity on common paths.

## 5. Volatility

EWMA: sigma^2_t = lambda sigma^2_{t-1} + (1 - lambda) r^2_{t-1}.
Hull's example: sigma_{n-1} = 1 %, r = 2 %, lambda = 0.9 -> sigma^2_n = 0.00013.

GARCH(1,1): sigma^2_t = omega + alpha eps^2_{t-1} + beta sigma^2_{t-1}, long-run variance
V_L = omega / (1 - alpha - beta), k-step forecast
E[sigma^2_{t+k}] = V_L + (alpha + beta)^k (sigma^2_t - V_L).
Hull's example: omega = 0.000002, alpha = 0.13, beta = 0.86, sigma_{n-1} = 1.6 %, r = 1 % ->
sigma^2_n = 0.00023516, V_L = 0.0002 (tested exactly, and the forecast formula against direct
iteration).

Gaussian log-likelihood (maximised): l = -1/2 sum [ln 2 pi + ln sigma^2_t + eps^2_t / sigma^2_t].
Fitted on returns x 100 for numerical conditioning; the reported log-likelihood is converted
back to unscaled returns by adding n ln 100. Tested: equal to the direct sum; parameter recovery
on simulated GARCH data for three seeds; i.i.d. data gives alpha on its lower bound with a
warning; a variance regime break gives near-integrated persistence with a warning.

Forecast evaluation against squared returns y: MSE; QLIKE = mean(y/f - ln(y/f) - 1);
Mincer-Zarnowitz regression y = a + b f (unbiased: a = 0, b = 1).

## 6. VaR and expected shortfall

Losses L = -P&L, level c, p = 1 - c.
* Historical: VaR = quantile_c(L) (linear interpolation), ES = mean(L | L >= VaR).
* Normal: VaR = -mu + sigma z_c, ES = -mu + sigma phi(z_c) / p. Multiples of sigma: 2.326 / 2.665
  at 99 %, 1.645 / 2.063 at 95 % (tested).
* Student-t with nu degrees of freedom scaled to standard deviation sigma:
  s = sigma sqrt((nu - 2) / nu), VaR = -mu + s t_c, ES = -mu + s [f(t_c) (nu + t_c^2) / ((nu - 1) p)]
  (tested against simulation).
* Square-root-of-time: VaR_h = VaR_1 sqrt(h) (zero mean, i.i.d.). Hull's example: a $10 m position
  with 2 % daily volatility has 10-day 99 % VaR = 10,000,000 x 0.02 x sqrt(10) x 2.326 =
  $1,471,300 (tested to within $200, the rounding of z = 2.326).
* Delta-normal: dV = sum_i delta_i F_i r_i, VaR = z_c sqrt(d' Sigma d).
* Monte Carlo: full revaluation of every holding on P-measure terminal prices; VaR CI from
  order statistics of the simulated losses.

## 7. VaR backtests

Kupiec POF: LR = -2 ln[(1-p)^(n-x) p^x] + 2 ln[(1-x/n)^(n-x) (x/n)^x] ~ chi2(1).
Tested against Jorion's non-rejection regions at 5 % significance: n = 510 at 99 %: 2-10;
n = 1000 at 99 %: 5-16; n = 255 at 95 %: 7-20; n = 1000 at 95 %: 38-64. (At n = 255 / 99 % the
table gives "x < 7" without a lower bound while the LR rejects x = 0: LR = 5.13 > 3.84. Both are
documented in the tests.)

Christoffersen independence: from the transition counts n_ij of the hit sequence,
LR_ind = -2 ln[(1-pi)^(n00+n10) pi^(n01+n11)] + 2 ln[(1-pi01)^n00 pi01^n01 (1-pi11)^n10 pi11^n11]
~ chi2(1); conditional coverage LR_cc = LR_pof + LR_ind ~ chi2(2). Tested on a hand-counted
sequence (n00, n01, n10, n11) = (3, 3, 3, 2).

## 8. Tails and drawdowns

Hill estimator from the k largest losses: alpha_hat = k / sum_{i<=k} ln(L_(i) / L_(k+1)).
Tested on Pareto(3) data. Maximum drawdown per path: min over t of (V_t - max_{s<=t} V_s).

## References

* J. C. Hull, *Options, Futures, and Other Derivatives* and *Risk Management and Financial
  Institutions* - VaR, EWMA and GARCH(1,1) worked examples.
* P. Jorion, *Value at Risk* - Kupiec non-rejection regions.
* P. Kupiec (1995), "Techniques for verifying the accuracy of risk measurement models".
* P. Christoffersen (1998), "Evaluating interval forecasts".
* T. Bollerslev (1986), "Generalized autoregressive conditional heteroskedasticity".
* A. Patton (2011), "Volatility forecast comparison using imperfect volatility proxies" (QLIKE).
* D. Politis and J. Romano (1994), "The stationary bootstrap".
* B. Hill (1975), "A simple general approach to inference about the tail of a distribution".
* F. Black (1976), "The pricing of commodity contracts".

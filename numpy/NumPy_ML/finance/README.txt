FINANCE, QUANT AND CONVEX OPTIMIZATION: 100 LESSONS IN 4 STEPS EACH
====================================================================
Folder: C:\saad\claude\finance   (10 notebooks, 10 lessons each, numbered 1-100)

WHAT THIS IS
  Python lessons on finance, quantitative finance, convex optimization and the math behind them, grouped from big
  concepts down to specific methods. Every lesson follows the same four steps:
    1. Create the data         simulated prices, rates, scenarios or market quotes
    2. Visualize the data      look at it before running the method
    3. Run the Python code     the method itself, with printed results
    4. Visualize the results   charts, with a "What you should see" guide
  then "What to notice" (written to match the printed numbers) and two "Try it yourself" exercises.
  Each lesson has a Type / Library / Level label (levels 1-5, 1 = easiest).

HOW IT IS BUILT
  - NumPy and matplotlib only. SciPy is not used because scipy.stats and scipy.optimize fail to import in
    C:\Python311 (the Jupyter Python). Root finders, the normal CDF and its inverse, Nelder-Mead, the simplex method,
    interior-point, ADMM, Kalman, Baum-Welch, splines and the FFT pricer are all written out in the lessons.
  - All data is simulated with fixed random seeds, so nothing is downloaded and reruns give the same numbers.
    Because the truth is known, every lesson can check whether a method found it.
  - The notebooks have been run once, so you can read the outputs (200 charts) without running anything.
  - Run the setup cell at the top of a notebook first; after that each lesson runs on its own.
  - Where a method does not win, or a first version of a lesson did not behave as expected, the notes say so
    (for example the 10 largest stocks beat a small lasso portfolio in lesson 69, and plain Newton fails from a
    poor start in lesson 91).

HOW THE TOPICS ARE GROUPED
  Foundations      01 money math and fixed income, 02 returns, risk and statistics, 03 stochastic processes
  Derivatives      04 option pricing, 05 Greeks and hedging
  Portfolios       06 portfolio theory, 07 convex optimization in finance
  Risk             08 risk management (market and credit)
  Markets / data   09 time series and trading strategies
  Tools            10 numerical methods and advanced math

NOTEBOOKS AND LESSONS

01_money_math_and_fixed_income.ipynb   (Money Math and Fixed Income; runs in about 18 s)
    1. Compound interest: simple, compound and continuous  [Time value, level 1]
    2. Present value and net present value (NPV)  [Time value, level 1]
    3. Internal rate of return: bisection vs Newton's method  [Time value, level 2]
    4. Loan amortization: where your mortgage payment goes  [Time value, level 1]
    5. Pricing a bond from its yield  [Fixed income, level 2]
    6. Yield to maturity with Newton's method  [Fixed income, level 2]
    7. Duration and convexity  [Fixed income, level 3]
    8. Bootstrapping a zero-coupon yield curve  [Fixed income, level 3]
    9. Fitting a Nelson-Siegel yield curve  [Fixed income, level 3]
   10. Immunization: protecting a future payment from rate moves  [Fixed income, level 3]

02_returns_risk_and_statistics.ipynb   (Returns, Risk and Statistics; runs in about 20 s)
   11. Simple returns vs log returns  [Returns, level 1]
   12. Volatility and the square-root-of-time rule  [Risk, level 1]
   13. Fat tails: why crashes are more common than the bell curve says  [Risk, level 2]
   14. Correlation and diversification  [Risk, level 2]
   15. Drawdowns: measuring the pain of losses  [Risk, level 1]
   16. Sharpe, Sortino and Calmar ratios  [Risk, level 2]
   17. CAPM beta and alpha by least squares  [Statistics, level 2]
   18. EWMA volatility: tracking risk that changes over time  [Risk, level 2]
   19. Volatility clustering and autocorrelation  [Statistics, level 3]
   20. How uncertain is a Sharpe ratio? The bootstrap  [Statistics, level 3]

03_stochastic_processes.ipynb   (Stochastic Processes, the Math of Random Prices; runs in about 15 s)
   21. Random walks and Brownian motion  [Simulation, level 1]
   22. Geometric Brownian motion: the standard stock model  [Simulation, level 2]
   23. Itô's lemma and quadratic variation  [Simulation, level 3]
   24. Mean reversion: the Ornstein-Uhlenbeck process  [Simulation, level 2]
   25. Correlated random paths with the Cholesky factor  [Simulation, level 2]
   26. Jumps: the Merton jump-diffusion model  [Simulation, level 3]
   27. Random volatility: the Heston model  [Simulation, level 4]
   28. Default as a Poisson event: survival and credit spreads  [Credit, level 2]
   29. Credit rating migration as a Markov chain  [Credit, level 3]
   30. Barrier crossings between time steps: the Brownian bridge  [Simulation, level 4]

04_option_pricing.ipynb   (Option Pricing; runs in about 13 s)
   31. Option payoffs and strategies  [Options, level 1]
   32. One-step binomial model: replication and risk-neutral pricing  [Options, level 2]
   33. The binomial tree (CRR) converging to Black-Scholes  [Options, level 2]
   34. The Black-Scholes formula  [Options, level 2]
   35. Put-call parity and spotting an arbitrage  [Options, level 1]
   36. Monte Carlo option pricing with a confidence interval  [Options, level 2]
   37. American options: early exercise in a binomial tree  [Options, level 3]
   38. Implied volatility with Newton's method  [Options, level 3]
   39. Solving the Black-Scholes PDE with Crank-Nicolson  [Numerical methods, level 4]
   40. Asian options by Monte Carlo with a control variate  [Options, level 4]

05_greeks_and_hedging.ipynb   (Greeks and Hedging; runs in about 17 s)
   41. The Black-Scholes Greeks  [Greeks, level 2]
   42. Greeks by bump-and-revalue: choosing the step size  [Numerical methods, level 2]
   43. Delta hedging: making an option position riskless  [Hedging, level 3]
   44. Hedging error and rebalancing frequency  [Hedging, level 3]
   45. Gamma scalping: profiting from realized vs implied volatility  [Hedging, level 4]
   46. Delta-gamma hedging with a second option  [Hedging, level 3]
   47. The volatility smile: from a jump model to an SVI fit  [Volatility, level 4]
   48. Monte Carlo Greeks: pathwise and likelihood-ratio methods  [Greeks, level 4]
   49. P&L explain: splitting a day's profit into Greeks  [Risk, level 3]
   50. Vega hedging an options book  [Hedging, level 3]

06_portfolio_theory.ipynb   (Portfolio Theory; runs in about 11 s)
   51. Two assets: the risk-return curve  [Portfolios, level 1]
   52. The minimum-variance portfolio by Lagrange multipliers  [Portfolios, level 2]
   53. The efficient frontier  [Portfolios, level 3]
   54. The tangency portfolio and the capital market line  [Portfolios, level 3]
   55. Estimation error: why optimized portfolios disappoint  [Portfolios, level 3]
   56. Ledoit-Wolf shrinkage of the covariance matrix  [Estimation, level 3]
   57. Black-Litterman: blending market equilibrium with your views  [Portfolios, level 4]
   58. Risk parity: equal risk contributions  [Portfolios, level 3]
   59. The Kelly criterion: how much to bet  [Portfolios, level 2]
   60. Factor-model covariance with principal components  [Estimation, level 3]

07_convex_optimization.ipynb   (Convex Optimization in Finance; runs in about 32 s)
   61. Convex vs non-convex problems  [Optimization basics, level 1]
   62. Gradient descent and the condition number  [Optimization basics, level 2]
   63. Lagrange multipliers, KKT conditions and shadow prices  [Optimization basics, level 2]
   64. Long-only portfolios: projected gradient descent  [Constraints, level 3]
   65. Interior-point (log-barrier) method  [Constraints, level 4]
   66. Linear programming and duality: cash-flow matching  [Linear programming, level 4]
   67. No-arbitrage and state prices with a linear program  [Linear programming, level 4]
   68. Minimizing tail risk: CVaR with a subgradient method  [Risk optimization, level 4]
   69. Sparse index tracking with the lasso  [Sparsity, level 3]
   70. ADMM: rebalancing with a turnover penalty  [Splitting methods, level 4]

08_risk_management.ipynb   (Risk Management; runs in about 15 s)
   71. Historical VaR and Expected Shortfall  [Market risk, level 1]
   72. Parametric VaR for a portfolio and the square-root-of-time rule  [Market risk, level 2]
   73. Monte Carlo VaR for options: why delta-normal fails  [Market risk, level 3]
   74. Backtesting VaR: the Kupiec test  [Model validation, level 3]
   75. Extreme value theory: modelling the far tail  [Tail risk, level 4]
   76. Copulas and tail dependence  [Dependence, level 4]
   77. Stress testing and reverse stress testing  [Scenario analysis, level 2]
   78. The Merton model: equity as a call option on the firm  [Credit risk, level 3]
   79. Credit portfolio losses: the Vasicek one-factor model  [Credit risk, level 3]
   80. Risk contributions: splitting VaR among positions  [Risk attribution, level 3]

09_time_series_and_trading.ipynb   (Time Series and Trading Strategies; runs in about 19 s)
   81. AR(1): fitting and forecasting a mean-reverting series  [Time series, level 2]
   82. GARCH(1,1) by maximum likelihood  [Volatility models, level 4]
   83. Trend following with the 200-day moving average  [Strategy, level 2]
   84. Momentum or mean reversion? The variance ratio test  [Statistics, level 3]
   85. Pairs trading with cointegration  [Strategy, level 3]
   86. A Kalman filter for a changing hedge ratio  [Filtering, level 4]
   87. The Hurst exponent: rescaled range analysis  [Statistics, level 3]
   88. Detecting bull and bear regimes with a hidden Markov model  [Regime models, level 4]
   89. Backtest overfitting and multiple testing  [Pitfalls, level 3]
   90. Transaction costs: how trading costs eat a strategy  [Pitfalls, level 2]

10_numerical_methods.ipynb   (Numerical Methods and Advanced Math; runs in about 13 s)
   91. Safeguarded root finding: Newton with a bisection fallback  [Root finding, level 2]
   92. Numerical integration: pricing by integrating over the density  [Integration, level 2]
   93. Cubic splines for yield curves  [Interpolation, level 3]
   94. Variance reduction: antithetic, quasi-random and importance sampling  [Monte Carlo, level 3]
   95. Fourier pricing with the FFT: the Heston model  [Fourier methods, level 5]
   96. Repairing a correlation matrix: Higham's nearest correlation matrix  [Linear algebra, level 4]
   97. PCA of the yield curve: level, slope and curvature  [Linear algebra, level 2]
   98. American options by Monte Carlo: Longstaff-Schwartz  [Monte Carlo, level 5]
   99. Simulating SDEs accurately: Euler vs Milstein  [Numerical SDEs, level 4]
  100. Optimal execution: the Almgren-Chriss model  [Stochastic control, level 4]

RELATED FOLDERS
  The machine-learning lesson sets in ..\ml_examples_numpy, ..\Advanced_vis, ..\ml_pure_python and others use the same
  4-step format. Lesson 83 backtests the 200-day simple moving average rule, the same signal as the thinkorswim
  study in ..\pct_from_200sma.txt.

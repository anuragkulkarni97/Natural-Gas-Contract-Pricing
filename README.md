Natural Gas Storage Contract - Pricing & Valuation Model

A comprehensive commodities finance project to price and value natural gas storage contracts by estimating market prices for any date using historical Henry Hub data, then computing the full contract value accounting for every real-world cost component. This repository builds a complete pricing engine from scratch, covering price interpolation, seasonal extrapolation, capacity validation, and a 12-month sensitivity sweep to identify the optimal injection and withdrawal strategy.

The model is applied to real Henry Hub natural gas price data (Oct 2020 – Sep 2024), producing actionable contract valuations across four test cases of increasing complexity and a clear recommendation on the most profitable withdrawal window.

Key Features:

Price Estimator: 

Estimates the natural gas spot price for any date, past or future, using two methods. 

For dates within the historical range, a Cubic Spline is fitted exactly through all observed monthly prices. 
For future dates beyond the data, a sinusoidal seasonal model fitted via SciPy curve_fit is used to extrapolate, capturing both the long-run trend and the annual heating/cooling demand cycle.

Full Cash Flow Model: 

Computes contract value as Revenue minus the sum of all cost components: gas purchase cost, monthly storage fees, per-event injection and withdrawal fees, and transport costs per leg. Every parameter is fully configurable so the same function prices any contract structure.

Capacity Validation: 

Before any valuation, the engine walks through the full event timeline chronologically to guarantee that storage never exceeds the maximum capacity and that no withdrawal is attempted against insufficient inventory, raising a clear error if either constraint is violated.

Four Test Cases: 

Validates the model across a simple single buy/sell contract using model-estimated prices, a textbook example with known prices to verify the math, a multi-injection multi-withdrawal schedule across three events each, and a high-volume winter bet using 2 million MMBtu per event.

12-Month Sensitivity Analysis: 

Sweeps the withdrawal date across every month from October 2024 through September 2025 (fixing injection at June 2024) to show how contract value changes with withdrawal timing, identifying the exact window where the strategy is profitable and where storage cost drag turns it loss-making.

Two-Panel Visualization: 

Plots contract value by withdrawal date (green = profitable, red = loss-making) alongside the raw price spread between the buy price and each potential sell date, showing how storage costs consume a significant portion of the price spread in summer months.

Key Finding:

Injecting in June 2024 at approximately $10.22/MMBtu and withdrawing in December 2024 or January 2025 produces the maximum contract value of approximately $1.67 million. Withdrawing in summer months generates losses even when the price spread is positive, because monthly storage cost drag accumulates faster than the spread can compensate.


Withdrawal Month        ,        Contract Value  

October 2024            ,           +$1.25M

November 2024           ,           +$1.47M

December 2024           ,           +$1.67M - Optimal

January 2025            ,           +$1.67M - Optimal

February 2025           ,           +$1.47M

March 2025              ,           +$0.97M 

April 2025 - onwards    ,            Negative - Loss-making



Tech Stack: 

Python 3.x

Pandas: For date parsing, CSV loading, and data preparation.

NumPy: For numerical arrays and polynomial fitting.

SciPy (CubicSpline): For exact in-sample price interpolation across historical observations.

SciPy (curve_fit): For fitting the sinusoidal seasonal model used in future price extrapolation.

Matplotlib: For the two-panel sensitivity analysis visualization.

How to Run:

Clone this repository to your local machine.

Install the required libraries: pip install pandas numpy scipy matplotlib

Ensure Nat_Gas.csv is in the same folder as the script.

Run the script: python nat_gas_contract.py

The script will print a full valuation report for each of the four test cases and save the sensitivity chart as a PNG file.


Future Work: 
This project provides a strong foundation for real-world commodity contract pricing. Future improvements could include:

Stochastic Price Modelling: Replacing the deterministic seasonal model with a mean-reverting stochastic process such as the Ornstein-Uhlenbeck model, allowing the engine to generate a distribution of contract values rather than a single point estimate.

Monte Carlo Simulation: Running thousands of price path simulations to compute Value at Risk and Expected Shortfall for the contract, giving a risk-adjusted view of profitability alongside the base case valuation.

Dynamic Optimal Strategy: Instead of fixing injection and withdrawal dates upfront, implementing a dynamic programming approach that finds the globally optimal injection/withdrawal schedule given a price forecast and storage constraints.

Multi-Location Pricing: Extending the model to price contracts across multiple storage hubs simultaneously, capturing location basis spreads between Henry Hub and regional delivery points.

About:

Built by Anurag Kulkarni.

Connect on LinkedIn: https://www.linkedin.com/in/anurag-kulkarni97/

GitHub: AnalyticalAnurag97

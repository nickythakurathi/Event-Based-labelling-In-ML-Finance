# Event-Based-labelling-In-ML-Finance

## Machine Learning Trading Backtesting and Robustness Testing

Author: Nicky Thakurathi

---

## Project Overview

This project implements a machine learning based trading backtesting framework to evaluate whether firm level accounting and market variables can predict next quarter stock returns.

The pipeline trains predictive models, generates quarterly forecasts, constructs long short portfolios, and evaluates performance under realistic transaction costs.

The study uses quarterly U.S. equity data from 2000 to 2024.

The project is structured in two main stages.

Week 5 focuses on building a baseline trading model using a combined feature set of accounting and market variables.

Week 6 performs robustness testing by comparing the baseline model against alternative machine learning models to evaluate whether the results remain stable under different modeling assumptions.

---

## Week 5 Baseline Model

The baseline model uses a combined dataset that includes both accounting variables and market variables.

Accounting variables capture firm fundamentals such as profitability, leverage, liquidity, and operational efficiency.

Market variables capture trading activity, firm size, and recent return behavior.

The baseline predictive model uses Ridge regression and serves as the reference model for the trading strategy.

---

## Week 6 Robustness Testing

In Week 6 the same dataset and trading pipeline are used to test alternative model specifications.

The purpose is to evaluate whether the strategy’s performance depends on the choice of model.

The following models are evaluated:

Ridge Regression (baseline model)  
Lasso Regression  
Histogram Gradient Boosting Regressor  

All models are trained using the same feature set and evaluated using the same walk forward backtesting framework.

---

## Modeling Pipeline

The machine learning pipeline follows these steps.

1. Load and preprocess the dataset  
2. Train the predictive model using historical data  
3. Generate next quarter return predictions  
4. Rank stocks based on predicted returns  
5. Construct a long short portfolio  
6. Evaluate strategy performance  

---

## Walk Forward Backtesting

The project uses a walk forward validation framework designed for financial time series.

For each quarter:

The model is trained using only past data  
Predictions are generated for the current quarter  
A portfolio is constructed using predicted rankings  

This approach prevents look ahead bias and simulates how a trading strategy would operate in real time.

---

## Portfolio Construction

Stocks are ranked using predicted next quarter returns.

Long positions are assigned to the top 10 percent of predicted returns.

Short positions are assigned to the bottom 10 percent.

The portfolio is equal weighted and dollar neutral.

---

## Transaction Costs

Trading costs are incorporated to produce realistic performance estimates.

Transaction costs are modeled using a basis point cost applied to portfolio turnover.

Net return is calculated as:

Net Return = Gross Return − Transaction Cost × Turnover

---

## Performance Metrics

The trading strategy is evaluated using both prediction metrics and trading metrics.

Prediction metrics:

RMSE  
Mean Absolute Error  
R²  
Hit Ratio  

Trading metrics:

Sharpe Ratio  
Cumulative Return  
Turnover  
Maximum Drawdown  

---

## Key Results

The robustness analysis shows that linear models such as Ridge and Lasso produce more stable trading performance.

Although Gradient Boosting improves prediction error metrics, it produces weaker trading results due to higher turnover and larger drawdowns.

This result highlights an important insight in financial machine learning: lower prediction error does not necessarily translate into better investment performance.

---

## Repository Structure

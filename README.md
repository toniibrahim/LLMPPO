# LLM-PPO Risk-Aware Trading System

This MQL5 implementation is based on the research paper "A Two-Stage Framework for Stock Price Prediction: LLM-Based Forecasting with Risk-Aware PPO Adjustment" by Qizhao Chen.

## Overview

The system implements a novel two-stage framework that combines:
1. **Large Language Model (LLM) simulation** for initial price predictions
2. **Proximal Policy Optimization (PPO)** for risk-aware prediction refinement
3. **Advanced risk management** using VaR and CVaR metrics

## Key Features

### 🧠 LLM-PPO Learning Model (`LLM_PPO_Model.mqh`)
- **Technical Indicator Integration**: SMA, EMA, RSI, MACD, Bollinger Bands
- **Sentiment Analysis**: Simulated news sentiment scoring
- **PPO Adjustment Mechanism**: Risk-aware prediction refinement
- **Real-time Risk Metrics**: VaR, CVaR, volatility calculations
- **Historical Learning**: Maintains prediction history for continuous improvement

### 🤖 Expert Advisor (`LLM_PPO_EA.mq5`)
- **Automated Trading**: Based on LLM-PPO predictions
- **Risk-Based Position Sizing**: Dynamic lot calculation using confidence levels
- **Multi-layer Risk Management**: Daily limits, drawdown protection, volatility-based stops
- **Adaptive Stop Levels**: Dynamic SL/TP based on market volatility
- **Real-time Monitoring**: Comprehensive trading dashboard

### ⚠️ Advanced Risk Manager (`RiskManager.mqh`)
- **Multiple VaR Models**: Historical, Parametric, Monte Carlo
- **Performance Ratios**: Sharpe, Sortino, Calmar, Omega ratios
- **Position Sizing Models**: Kelly Criterion, Risk Parity, VaR-based
- **Stress Testing**: Portfolio stress tests and backtesting
- **Real-time Monitoring**: Comprehensive risk limit checks

## Installation & Setup

1. **Copy Files**: Place all `.mqh` and `.mq5` files in your MetaTrader 5 directory:
   - `MQL5/Experts/` for the EA
   - `MQL5/Include/` for the header files

2. **Compile**: Compile `LLM_PPO_EA.mq5` in MetaEditor

3. **Attach to Chart**: Drag the EA to your desired trading symbol/timeframe

## Configuration Parameters

### Model Settings
- `InpLearningRate`: PPO learning rate (default: 0.0003)
- `InpRiskWeight`: Risk penalty weight λ (default: 0.5)
- `InpConfidenceLevel`: VaR confidence level (default: 0.95)
- `InpPredictionPeriod`: Lookback period (default: 5)

### Trading Settings
- `InpLotSize`: Base position size (default: 0.1)
- `InpUseRiskSizing`: Enable risk-based sizing (default: true)
- `InpMaxRiskPercent`: Maximum risk per trade (default: 2.0%)
- `InpMinConfidence`: Minimum model confidence to trade (default: 0.6)

### Risk Management
- `InpMaxDrawdown`: Maximum portfolio drawdown (default: 20%)
- `InpDailyLossLimit`: Daily loss limit (default: 5%)
- `InpUseDynamicSL`: Dynamic stop loss based on volatility (default: true)
- `InpVolatilityMultip`: Volatility multiplier for stops (default: 2.0)

## How It Works

### Stage 1: LLM Prediction Simulation
```cpp
// Combines technical analysis with sentiment
double prediction = SimulateLLMOutput(technical_features, sentiment_score);
```

### Stage 2: PPO Risk Adjustment
```cpp
// Applies risk-aware adjustment
double ppo_adjustment = GetPPOAdjustment(llm_prediction, state);
double final_prediction = llm_prediction + ppo_adjustment;
```

### Risk-Based Reward Function
```cpp
// From the paper: R_t = -|ŷ_t - y_t*| - λ·CVaR_α
double reward = -prediction_error - risk_weight * cvar_value;
```

## System Logic & Architecture

### Complete Decision Flow

```
Market Data → Technical Indicators → LLM Simulation (Stage 1)
                                            ↓
                                    Initial Prediction
                                            ↓
                     Risk Metrics (VaR/CVaR/Volatility)
                                            ↓
                                    PPO Adjustment (Stage 2)
                                            ↓
                                    Final Prediction
                                            ↓
                            Confidence Check (>= threshold?)
                                     ↙              ↘
                                   YES              NO
                                    ↓                ↓
                            Risk Checks         Skip Trade
                            (Limits OK?)
                             ↙         ↘
                           YES         NO
                            ↓           ↓
                    Calculate Size  Skip Trade
                            ↓
                    Execute Trade
                            ↓
                    Update Learning History
                            ↓
                    Monitor & Manage Position
```

### Stage 1: LLM Simulation Logic

**Location**: `LLM_PPO_Model.mqh:SimulateLLMOutput()` (lines 274-311)

The LLM simulation generates initial price predictions using an ensemble approach:

#### 1. Technical Feature Collection (70% total weight)
```cpp
// Trend Analysis
price_trend = (current_price - sma) / sma           // 30% weight
momentum = (ema - sma) / sma                        // 25% weight
oversold_overbought = (rsi - 50.0) / 50.0          // 15% weight
```

#### 2. Sentiment Component (20% weight)
- Price momentum-based sentiment scoring
- Range: -1.0 (bearish) to +1.0 (bullish)
- Production: integrate news APIs, social media sentiment

#### 3. Volatility Adjustment (10% weight)
- 20-period standard deviation of returns
- Acts as risk factor in prediction
- Caps at 1.0 to prevent extreme adjustments

#### 4. Final Prediction Generation
```cpp
weighted_sum = Σ(features × weights)
prediction_pct = tanh(weighted_sum) × 0.05    // Limits to ±5% range
predicted_price = current_price × (1 + prediction_pct)
```

**Key Features**:
- Uses `tanh()` activation for bounded output
- Maximum 5% price change prediction
- Ensemble of technical + sentiment + volatility

---

### Stage 2: PPO Risk-Aware Adjustment Logic

**Location**: `LLM_PPO_Model.mqh:GenerateRiskAwarePrediction()` (lines 476-520)

The PPO stage refines predictions with risk awareness:

#### 1. Risk Metrics Update
```cpp
m_current_volatility = CalculateVolatility(period)
m_var_value = CalculateVaR(returns, period, confidence_level)
m_cvar_value = CalculateCVaR(returns, period, confidence_level)
```

#### 2. Market State Vector Construction
```cpp
state[0] = llm_prediction          // LLM predicted price
state[1] = current_market_price    // Actual market price
state[2] = current_volatility      // Market volatility σ
state[3] = var_value              // Value at Risk
state[4] = sentiment_score        // Market sentiment [-1, +1]
```

#### 3. PPO Policy Adjustment
```cpp
// Linear policy network
adjustment = Σ(state[i] × policy_weights[i])

// Safety clipping (±2% max adjustment)
max_adjustment = current_price × 0.02
adjustment = clip(adjustment, -max_adjustment, max_adjustment)

// Final risk-aware prediction
final_prediction = llm_prediction + adjustment
```

#### 4. Reward Calculation for Learning
```cpp
// R_t = -|ŷ_t - y_t*| - λ·CVaR_α
prediction_error = |predicted_price - actual_price| / actual_price
accuracy_reward = -prediction_error
risk_penalty = risk_weight × cvar_value
total_reward = accuracy_reward - risk_penalty
```

**Key Concepts**:
- **Proximal Policy Optimization**: Stable policy updates with clipping
- **Risk-Aware Reward**: Balances accuracy and risk
- **Continuous Learning**: Updates policy weights based on rewards

---

### Risk Management Logic

**Location**: `RiskManager.mqh`

#### VaR Calculation (Historical Simulation)
**Method**: `CalculateHistoricalVaR()` (lines 341-402)

```cpp
1. Sort historical returns from worst to best
2. Find (1-α)th percentile in distribution
   - For 95% confidence: 5th percentile
   - For 99% confidence: 1st percentile
3. VaR_α = -Percentile(returns, 1-α)
```

**Formula**: `VaR_α = -F^(-1)(1-α)` where F^(-1) is empirical quantile

**Advantages**:
- No distributional assumptions
- Captures actual fat tails and skewness
- Intuitive interpretation

#### CVaR Calculation (Expected Shortfall)
**Method**: `CalculateCVaR()` (lines 485-553)

```cpp
1. Calculate VaR threshold
2. Identify all losses worse than VaR
3. CVaR = average of tail losses
```

**Formula**: `CVaR_α = E[L | L ≥ VaR_α]`

**Interpretation**: "How bad is bad?" - average loss beyond VaR

#### Position Sizing (Kelly Criterion)
**Method**: `CalculateKellySize()` (lines 857-945)

```cpp
// Optimal growth formula
kelly_fraction = (win_prob × win_loss_ratio - loss_prob) / win_loss_ratio

// Conservative fractional Kelly (25%)
actual_size = kelly_fraction × 0.25

// Safety cap
final_size = min(actual_size, 20%)
```

**Formula**: `f* = (bp - q) / b` where:
- b = odds (win/loss ratio)
- p = win probability
- q = loss probability (1-p)

#### Real-Time Risk Monitoring
**Method**: `CheckRiskLimits()` (lines 947-1023)

```cpp
// Comprehensive risk checks
✓ VaR limit (default: 3%)
✓ CVaR limit (default: 5%)
✓ Volatility limit (default: 25%)
✓ Minimum Sharpe ratio (default: 0.5)
✓ Maximum drawdown check

// Fail-safe: return false if ANY limit breached
```

---

### Trading Execution Logic

**Location**: `LLM_PPO_EA.mq5`

#### Initialization Sequence
**Function**: `OnInit()` (lines 226-418)

```
1. Generate unique magic number
2. Create LLM-PPO Model instance
3. Create Risk Manager instance
4. Initialize model (symbol, timeframe, parameters)
5. Initialize risk manager (95% confidence, lookback period)
6. Create technical indicator handles (MA, RSI, MACD, BB)
7. Reset session variables (P&L, positions, tracking)
8. Enable trading
```

#### Main Trading Loop (OnTick)

```cpp
// 1. Check Trading Conditions
if (!IsTradingSessionActive()) return;
if (!CheckRiskLimits()) return;
if (MaxPositionsReached()) return;

// 2. Generate Prediction
double prediction = model.GenerateRiskAwarePrediction();

// 3. Calculate Model Confidence
double confidence = model.GetModelConfidence();
if (confidence < InpConfidenceThreshold) return;

// 4. Generate Trading Signal
ENUM_SIGNAL signal = NEUTRAL;
if (prediction > current_price + threshold) signal = BUY;
else if (prediction < current_price - threshold) signal = SELL;

// 5. Calculate Position Size
double base_risk = InpRiskPerTrade;
if (InpUseDynamicRisk) {
    volatility_factor = model.GetCurrentVolatility();
    adjusted_risk = base_risk × (1 - volatility_factor);
}
double position_size = CalculateOptimalSize(adjusted_risk);

// 6. Risk Validation
if (!risk_manager.IsPositionSizeAcceptable(position_size)) return;
if (g_daily_pnl < -InpMaxDailyRisk) return;

// 7. Execute Trade
PlaceOrder(signal, position_size, stop_loss, take_profit);

// 8. Update Tracking
UpdatePositionCount();
UpdateDailyPNL();
UpdateLearningHistory(prediction, actual_price);
```

#### Position Management

```cpp
// Trailing Stop Logic
if (InpUseTrailingStop && position_in_profit) {
    new_sl = current_price - InpTrailingStopDistance;
    if (new_sl > current_sl) {
        ModifyStopLoss(new_sl);
    }
}

// Emergency Stop Checks
if (AccountDrawdown() > InpMaxDrawdown) {
    CloseAllPositions();
    DisableTrading();
}

// Daily Profit Target
if (g_daily_pnl >= InpProfitTarget && InpProfitTarget > 0) {
    DisableTrading("Daily target reached");
}
```

---

### Parameter Optimization Logic

**Location**: `ParameterOptimizer.mqh`

#### Genetic Algorithm Flow

```cpp
// 1. Initialize Population (50-200 chromosomes)
for (i = 0; i < population_size; i++) {
    chromosome[i] = RandomParameters(within_bounds);
}

// 2. Evolution Loop (100-500 generations)
for (gen = 0; gen < max_generations; gen++) {

    // Evaluate Fitness
    for each chromosome {
        metrics = RunBacktest(chromosome.parameters);
        fitness = w1×profit_factor + w2×sharpe
                 - w3×drawdown + w4×win_rate + w5×return;
    }

    // Select Elite (top 10-20%)
    SortByFitness(population);
    elite = TopN(population, elite_ratio);

    // Create New Generation
    new_population = elite;  // Preserve elite

    while (size(new_population) < population_size) {
        // Tournament Selection
        parent1 = TournamentSelect(tournament_size=3);
        parent2 = TournamentSelect(tournament_size=3);

        // Crossover (80% probability)
        if (Random() < crossover_rate) {
            offspring = Crossover(parent1, parent2);
        }

        // Mutation (10% probability)
        if (Random() < mutation_rate) {
            Mutate(offspring);
        }

        new_population.Add(offspring);
    }

    population = new_population;

    // Convergence Check
    if (best_fitness_unchanged_for(patience_generations)) {
        break;  // Early stopping
    }
}

// 3. Return Best Parameters
return population.BestChromosome();
```

#### Walk-Forward Analysis

```cpp
// Rolling window validation
window_size = 252;  // 1 year training
step_size = 63;     // 3 months forward

for (start = 0; start < total_data - window_size; start += step_size) {
    // In-sample optimization
    train_data = data[start : start + window_size];
    best_params = OptimizeParameters(train_data);

    // Out-of-sample testing
    test_data = data[start + window_size : start + window_size + step_size];
    oos_performance = Backtest(best_params, test_data);

    // Validate degradation
    degradation = (is_performance - oos_performance) / is_performance;
    if (degradation > 0.25) {
        Warning("Parameters may be overfit");
    }
}
```

---

### Continuous Learning Mechanism

The system learns continuously through:

#### 1. Prediction Tracking
```cpp
// Circular buffers maintain history
m_price_history[100]       // Actual prices
m_prediction_history[100]  // Model predictions
m_reward_history[100]      // Calculated rewards
m_volatility_history[100]  // Volatility measurements
```

#### 2. Reward Calculation
```cpp
// After each prediction
actual_outcome = GetActualPrice(next_bar);
reward = CalculateReward(prediction, actual_outcome);
```

#### 3. Policy Weight Updates
```cpp
// Update neural network weights
for (i = 0; i < num_weights; i++) {
    gradient = CalculateGradient(state[i], reward);
    policy_weights[i] += learning_rate × gradient;
}
```

#### 4. Confidence Scoring
```cpp
// Model confidence from recent performance
avg_reward = Mean(reward_history[last_10]);
confidence = clip(0.5 + avg_reward, 0.1, 0.9);
```

**Learning Rate**: Controls adaptation speed (default: 0.0003)
**Circular Buffers**: Maintain constant memory (100 observations)
**Online Learning**: Updates after each prediction

---

### Key Mathematical Formulas

#### 1. Reward Function (PPO Learning)
```
R_t = -|ŷ_t - y_t*| - λ·CVaR_α
```
- ŷ_t = predicted price
- y_t* = actual price
- λ = risk weight (0.1 - 1.0)
- CVaR_α = conditional value at risk

#### 2. Value at Risk (Historical)
```
VaR_α = -F^(-1)(1-α)
```
- F^(-1) = inverse empirical CDF
- α = confidence level (0.95 = 95%)

#### 3. Conditional VaR (Expected Shortfall)
```
CVaR_α = E[L | L ≥ VaR_α]
```
- Average of losses worse than VaR

#### 4. Sharpe Ratio
```
Sharpe = (μ_p - r_f) / σ_p
```
- μ_p = portfolio return (annualized)
- r_f = risk-free rate
- σ_p = portfolio volatility

#### 5. Volatility (Annualized)
```
σ_annual = √[(1/(n-1)) × Σ(r_i - μ)²] × √252
```

#### 6. Kelly Criterion
```
f* = (bp - q) / b
```
- b = win/loss ratio
- p = win probability
- q = loss probability

---

## Research Results Implemented

Based on the study's findings, this implementation includes:

- **20-40% Drawdown Reduction**: Advanced risk management with VaR/CVaR integration
- **Improved Sharpe Ratios**: Risk-adjusted performance optimization through PPO
- **Superior Risk Metrics**: Multi-layered risk assessment and monitoring
- **Adaptive Learning**: PPO-based continuous improvement with reward feedback

## Key Classes and Methods

### CLLM_PPO_Model
- `GenerateRiskAwarePrediction()`: Main prediction method
- `CalculateVaR()` / `CalculateCVaR()`: Risk metric calculations
- `SimulateLLMOutput()`: Initial prediction generation
- `GetPPOAdjustment()`: Risk-aware refinement

### CRiskManager
- `CalculateHistoricalVaR()`: Historical Value at Risk
- `CalculateParametricVaR()`: Parametric VaR model
- `CalculateMonteCarloVaR()`: Monte Carlo simulation
- `CalculateKellySize()`: Optimal position sizing
- `CheckRiskLimits()`: Real-time risk monitoring

## Monitoring & Display

The EA provides real-time information:
- Current vs. predicted prices
- Model confidence levels
- Risk metrics (VaR, CVaR, volatility)
- Sentiment scores
- Daily P&L and open positions

## Performance Optimization

### Memory Management
- Efficient array handling for historical data
- Circular buffers for continuous operation
- Optimized indicator calculations

### Risk Controls
- Multiple safety layers
- Real-time limit monitoring
- Automatic position closure on breach

## Limitations & Considerations

1. **LLM Simulation**: Uses ensemble methods instead of actual LLM
2. **Sentiment Analysis**: Simplified implementation (can be enhanced with external APIs)
3. **Computational Requirements**: Intensive calculations may affect performance
4. **Market Conditions**: Performance may vary across different market regimes

## Future Enhancements

- Integration with actual LLM APIs (GPT, Claude, etc.)
- Real-time news sentiment analysis
- Multi-asset portfolio optimization
- Machine learning model persistence
- Advanced backtesting framework

## Disclaimer

This implementation is for educational and research purposes. Always conduct thorough testing before live trading. Past performance does not guarantee future results. Trading involves substantial risk of loss.

## References

Chen, Q.Z. (2025) "A Two-Stage Framework for Stock Price Prediction: LLM-Based Forecasting with Risk-Aware PPO Adjustment." Journal of Computer and Communications, 13, 120-139.
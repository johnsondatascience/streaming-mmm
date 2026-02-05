# 📺 Streaming Media Marketing Mix Model

An interactive MMM demonstration for ad-supported streaming platforms, showing how to optimize marketing budget allocation across CTV, social, programmatic, search, and audio channels.

**[Live Demo →](https://your-app-url.streamlit.app)**

![Streaming MMM Screenshot](screenshot.png)

## Why This Matters for Streaming

Ad-supported streaming (AVOD/FAST) is one of the fastest-growing segments in media. Companies like Pluto TV, Tubi, Peacock, and Netflix (ads tier) face unique measurement challenges:

1. **Channel fragmentation**: Users discover content via CTV ads, social, search, and programmatic display
2. **Long consideration cycles**: Streaming app installs have carryover effects (adstock)
3. **Diminishing returns**: Each channel saturates at different spend levels
4. **Cross-device complexity**: A user might see a CTV ad but convert on mobile

MMM provides a privacy-safe, holistic view of marketing effectiveness that doesn't rely on user-level tracking.

## Features

- **Interactive Budget Allocation**: Drag sliders to see real-time DAU and ROI predictions
- **Saturation Curves**: Visualize diminishing returns by channel
- **Adstock Decay**: Understand carryover effects (CTV vs Search)
- **Budget Optimizer**: Gradient-based optimization to maximize DAU or profit
- **Marginal ROAS Analysis**: See where your next dollar should go
- **Exportable Results**: Download allocation recommendations as JSON

## The Model

### Structure

```
DAU = Baseline + Σ (β_i × Hill(Adstock(Spend_i)))
```

Where:
- **Baseline**: Organic DAU without marketing (~2.5M in demo)
- **Adstock**: Geometric decay modeling carryover effects
- **Hill function**: S-curve for diminishing returns
- **β_i**: Channel-specific effectiveness coefficient

### Adstock Transformation

Advertising has lasting effects. Today's CTV impression might drive an app install next week.

```python
def apply_adstock(spend, decay, periods=8):
    """Geometric adstock with configurable decay."""
    carryover = sum(decay ** t for t in range(periods))
    return spend * carryover / periods
```

**Decay rates by channel:**
| Channel | Decay | Interpretation |
|---------|-------|----------------|
| CTV | 0.60 | Long brand-building effect |
| Audio | 0.50 | Moderate carryover |
| Programmatic | 0.40 | Medium decay |
| Social | 0.30 | Fast, impulse-driven |
| Search | 0.15 | Captures existing intent |

### Saturation (Hill Function)

Each additional dollar produces smaller incremental effect:

```python
def apply_saturation(spend, k, n):
    """Hill function for diminishing returns."""
    return (spend ** n) / (k ** n + spend ** n)
```

**Parameters:**
- **K**: Half-saturation point (spend where effect = 50% of max)
- **n**: Steepness (higher = sharper saturation)

### Budget Optimization

The optimizer uses SLSQP (Sequential Least Squares Quadratic Programming) to find the allocation that maximizes either:
- **DAU**: Total reach regardless of efficiency
- **Profit**: Revenue minus cost (respects ROAS)

```python
def optimize_budget(total_budget, objective="max_dau"):
    result = minimize(
        objective_function,
        initial_allocation,
        method="SLSQP",
        bounds=channel_bounds,
        constraints=[{"type": "eq", "fun": lambda x: sum(x) - total_budget}]
    )
    return result.x
```

## How This Relates to Production MMM

This demo simplifies several production complexities:

| Demo | Production |
|------|------------|
| Pre-set coefficients | Estimated via ridge regression |
| Point estimates | Bayesian posteriors with uncertainty |
| No seasonality | Prophet/STL decomposition |
| Single outcome (DAU) | Multiple KPIs, hierarchical |
| Instant optimization | Calibrated with incrementality tests |

For production, consider:
- **[Meta's Robyn](https://github.com/facebookexperimental/Robyn)**: Automated MMM with Nevergrad optimization
- **[Google's LightweightMMM](https://github.com/google/lightweight_mmm)**: Bayesian MMM in JAX
- **[PyMC-Marketing](https://github.com/pymc-labs/pymc-marketing)**: Flexible Bayesian MMM

## Connecting to Real Data

To use with actual data, you would:

1. **Collect weekly/daily data:**
   - Spend by channel
   - Impressions/GRPs
   - Outcome metric (DAU, signups, revenue)
   - Control variables (seasonality, promotions, competitor activity)

2. **Estimate parameters:**
   ```python
   import pymc as pm
   
   with pm.Model() as mmm:
       # Priors for adstock decay
       decay = pm.Beta("decay", alpha=2, beta=2, shape=n_channels)
       
       # Priors for saturation
       k = pm.HalfNormal("k", sigma=100_000, shape=n_channels)
       
       # Transform spend
       adstocked = apply_adstock(spend_data, decay)
       saturated = apply_saturation(adstocked, k, n=2)
       
       # Regression
       beta = pm.Normal("beta", mu=0, sigma=1, shape=n_channels)
       mu = baseline + pm.math.dot(saturated, beta)
       
       # Likelihood
       y = pm.Normal("y", mu=mu, sigma=sigma, observed=dau_data)
       
       trace = pm.sample(2000)
   ```

3. **Validate with incrementality tests:**
   - Geo-holdout experiments
   - Conversion lift studies
   - Calibrate model posteriors

## Local Development

```bash
git clone https://github.com/yourusername/streaming-mmm.git
cd streaming-mmm

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Interview Talking Points

This demo enables discussion of:

1. **MMM fundamentals**: "Walk me through how adstock and saturation work"
2. **Channel dynamics**: "Why does CTV have longer decay than search?"
3. **Optimization**: "How would you determine the optimal budget split?"
4. **Validation**: "How do you know your MMM is accurate?"
5. **Limitations**: "What can't MMM tell us?"

**Sample answer for "How do you validate MMM?"**

> "MMM produces observational estimates that need causal validation. The gold standard is calibrating against incrementality tests—geo-holdout experiments or lift studies. At Pluto TV, I built a framework that compared MMM predictions to actual holdout results, allowing us to adjust priors and identify when the model was overestimating channel effectiveness. The key insight is that MMM is one input in a triangulation strategy alongside MTA and incrementality—no single methodology gives ground truth."

## About

Built by **Michael Johnson** — a data scientist specializing in marketing measurement, experimentation, and causal inference for streaming media.

At Pluto TV, I:
- Evaluated Deloitte's MMM for Paramount integration
- Built the Bayesian A/B testing framework for product experiments
- Owned revenue forecasting for 100M+ users across 30+ device types
- Optimized marketing spend allocation, delivering 3% lift in ROI

This demo showcases the measurement thinking I apply to real marketing optimization challenges.

- [LinkedIn](https://linkedin.com/in/data-arts-data-science)
- [Email](mailto:mchl.dvd.jhnsn@gmail.com)

## License

MIT License - use freely for learning and portfolio purposes.

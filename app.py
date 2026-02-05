"""
Streaming Media Marketing Mix Model (MMM) Budget Allocator
A portfolio demonstration of MMM concepts for ad-supported streaming.

Author: Michael Johnson
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import json


# =============================================================================
# MMM Model Configuration
# =============================================================================

@dataclass
class ChannelConfig:
    """Configuration for a marketing channel."""
    name: str
    display_name: str
    color: str
    # Model parameters (pre-calibrated for demo)
    coefficient: float  # Base effect on DAU
    adstock_decay: float  # Geometric decay rate (0-1)
    saturation_k: float  # Hill function half-saturation point
    saturation_n: float  # Hill function shape parameter
    # Budget constraints
    min_spend: float = 0
    max_spend: float = 500_000
    current_spend: float = 100_000
    # Cost per unit
    cpm: float = 10.0  # Cost per thousand impressions


# Pre-calibrated channel configurations based on typical streaming media patterns
CHANNEL_CONFIGS = {
    "ctv": ChannelConfig(
        name="ctv",
        display_name="Connected TV",
        color="#636EFA",
        coefficient=0.35,
        adstock_decay=0.6,
        saturation_k=150_000,
        saturation_n=1.8,
        current_spend=180_000,
        cpm=25.0,
    ),
    "social": ChannelConfig(
        name="social",
        display_name="Social (Meta/TikTok)",
        color="#EF553B",
        coefficient=0.25,
        adstock_decay=0.3,
        saturation_k=100_000,
        saturation_n=2.2,
        current_spend=150_000,
        cpm=8.0,
    ),
    "programmatic": ChannelConfig(
        name="programmatic",
        display_name="Programmatic Display",
        color="#00CC96",
        coefficient=0.15,
        adstock_decay=0.4,
        saturation_k=80_000,
        saturation_n=2.0,
        current_spend=100_000,
        cpm=5.0,
    ),
    "search": ChannelConfig(
        name="search",
        display_name="Paid Search",
        color="#AB63FA",
        coefficient=0.20,
        adstock_decay=0.15,
        saturation_k=60_000,
        saturation_n=2.5,
        current_spend=70_000,
        cpm=15.0,
    ),
    "audio": ChannelConfig(
        name="audio",
        display_name="Streaming Audio",
        color="#FFA15A",
        coefficient=0.10,
        adstock_decay=0.5,
        saturation_k=50_000,
        saturation_n=1.5,
        current_spend=50_000,
        cpm=12.0,
    ),
}

# Model baseline (organic DAU without any marketing)
BASELINE_DAU = 2_500_000


# =============================================================================
# MMM Core Functions
# =============================================================================

def apply_adstock(spend: float, decay: float, periods: int = 8) -> float:
    """
    Apply geometric adstock transformation.
    
    Adstock models the carryover effect of advertising - today's ad spend
    continues to influence users for several periods after exposure.
    
    The geometric adstock formula:
        adstocked_effect = spend * sum(decay^t for t in 0..periods)
    
    Args:
        spend: Current period spend
        decay: Decay rate (0-1). Higher = longer carryover effect.
        periods: Number of periods to consider for carryover
    
    Returns:
        Adstock-transformed spend value
    """
    if decay <= 0:
        return spend
    
    # Sum of geometric series: spend * (1 + decay + decay^2 + ... + decay^periods)
    carryover_multiplier = sum(decay ** t for t in range(periods))
    return spend * carryover_multiplier / periods  # Normalize


def apply_saturation(spend: float, k: float, n: float) -> float:
    """
    Apply Hill function saturation transformation.
    
    The Hill function models diminishing returns - as spend increases,
    each additional dollar produces less incremental effect.
    
    Hill function: effect = spend^n / (k^n + spend^n)
    
    Args:
        spend: Spend amount (after adstock)
        k: Half-saturation point (spend at which effect = 50% of max)
        n: Shape parameter (higher = steeper saturation curve)
    
    Returns:
        Saturated effect (0-1 range)
    """
    if spend <= 0:
        return 0
    return (spend ** n) / (k ** n + spend ** n)


def calculate_channel_contribution(
    spend: float,
    config: ChannelConfig,
    scale_factor: float = 1_000_000
) -> float:
    """
    Calculate a channel's contribution to DAU.
    
    Pipeline: Spend -> Adstock -> Saturation -> Coefficient -> DAU contribution
    
    Args:
        spend: Monthly spend for the channel
        config: Channel configuration with model parameters
        scale_factor: Scaling factor for DAU contribution
    
    Returns:
        Incremental DAU contribution from this channel
    """
    # Apply adstock (carryover effect)
    adstocked = apply_adstock(spend, config.adstock_decay)
    
    # Apply saturation (diminishing returns)
    saturated = apply_saturation(adstocked, config.saturation_k, config.saturation_n)
    
    # Apply coefficient and scale
    contribution = saturated * config.coefficient * scale_factor
    
    return contribution


def calculate_total_dau(spends: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    """
    Calculate total predicted DAU given spend allocation.
    
    Args:
        spends: Dictionary mapping channel name to spend amount
    
    Returns:
        Tuple of (total_dau, channel_contributions)
    """
    contributions = {}
    
    for channel_name, spend in spends.items():
        config = CHANNEL_CONFIGS[channel_name]
        contributions[channel_name] = calculate_channel_contribution(spend, config)
    
    total_dau = BASELINE_DAU + sum(contributions.values())
    
    return total_dau, contributions


def calculate_roi_metrics(spends: Dict[str, float], arpu: float = 5.0) -> Dict[str, Dict]:
    """
    Calculate ROI metrics for each channel.
    
    Args:
        spends: Channel spend allocation
        arpu: Average Revenue Per User (monthly)
    
    Returns:
        Dictionary with ROI metrics per channel
    """
    total_dau, contributions = calculate_total_dau(spends)
    
    metrics = {}
    for channel_name, contribution in contributions.items():
        spend = spends[channel_name]
        config = CHANNEL_CONFIGS[channel_name]
        
        # Calculate incremental revenue (DAU * ARPU)
        incremental_revenue = contribution * arpu
        
        # ROI = (Revenue - Cost) / Cost
        roi = (incremental_revenue - spend) / spend if spend > 0 else 0
        
        # ROAS = Revenue / Cost
        roas = incremental_revenue / spend if spend > 0 else 0
        
        # Cost per incremental DAU
        cpa = spend / contribution if contribution > 0 else float('inf')
        
        # Marginal ROI (derivative - how much more DAU from $1 more spend)
        delta = 1000  # $1k increment for numerical derivative
        dau_base, _ = calculate_total_dau({**spends, channel_name: spend})
        dau_plus, _ = calculate_total_dau({**spends, channel_name: spend + delta})
        marginal_dau = (dau_plus - dau_base) / delta * 1000  # per $1k
        marginal_roas = (marginal_dau * arpu) / 1000 if delta > 0 else 0
        
        metrics[channel_name] = {
            "spend": spend,
            "contribution": contribution,
            "incremental_revenue": incremental_revenue,
            "roi": roi,
            "roas": roas,
            "cpa": cpa,
            "marginal_roas": marginal_roas,
            "share_of_contribution": contribution / sum(contributions.values()) if sum(contributions.values()) > 0 else 0
        }
    
    return metrics


def optimize_budget(
    total_budget: float,
    objective: str = "max_dau",
    arpu: float = 5.0
) -> Dict[str, float]:
    """
    Optimize budget allocation across channels.
    
    Args:
        total_budget: Total budget to allocate
        objective: Optimization objective ("max_dau" or "max_roi")
        arpu: Average Revenue Per User
    
    Returns:
        Optimal spend allocation
    """
    channels = list(CHANNEL_CONFIGS.keys())
    n_channels = len(channels)
    
    def objective_function(x):
        spends = {channels[i]: x[i] for i in range(n_channels)}
        total_dau, _ = calculate_total_dau(spends)
        
        if objective == "max_dau":
            return -total_dau  # Negative because we minimize
        else:  # max_roi
            total_spend = sum(x)
            total_revenue = total_dau * arpu
            return -(total_revenue - total_spend)  # Maximize profit
    
    # Constraints
    constraints = [
        {"type": "eq", "fun": lambda x: sum(x) - total_budget}  # Budget constraint
    ]
    
    # Bounds for each channel
    bounds = [
        (CHANNEL_CONFIGS[ch].min_spend, min(CHANNEL_CONFIGS[ch].max_spend, total_budget))
        for ch in channels
    ]
    
    # Initial guess: equal allocation
    x0 = np.array([total_budget / n_channels] * n_channels)
    
    # Optimize
    result = minimize(
        objective_function,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000}
    )
    
    optimal_spends = {channels[i]: max(0, result.x[i]) for i in range(n_channels)}
    
    return optimal_spends


# =============================================================================
# Visualization Functions
# =============================================================================

def create_saturation_curves() -> go.Figure:
    """Create saturation curves for all channels."""
    fig = go.Figure()
    
    x = np.linspace(0, 300_000, 200)
    
    for channel_name, config in CHANNEL_CONFIGS.items():
        y = [apply_saturation(xi, config.saturation_k, config.saturation_n) for xi in x]
        
        fig.add_trace(go.Scatter(
            x=x,
            y=y,
            mode='lines',
            name=config.display_name,
            line=dict(color=config.color, width=2.5),
            hovertemplate=f"{config.display_name}<br>Spend: $%{{x:,.0f}}<br>Effect: %{{y:.1%}}<extra></extra>"
        ))
        
        # Add marker at current spend
        current_effect = apply_saturation(config.current_spend, config.saturation_k, config.saturation_n)
        fig.add_trace(go.Scatter(
            x=[config.current_spend],
            y=[current_effect],
            mode='markers',
            marker=dict(color=config.color, size=12, symbol='circle'),
            showlegend=False,
            hovertemplate=f"{config.display_name}<br>Current: ${config.current_spend:,.0f}<br>Effect: {current_effect:.1%}<extra></extra>"
        ))
    
    fig.update_layout(
        title="Channel Saturation Curves (Diminishing Returns)",
        xaxis_title="Monthly Spend ($)",
        yaxis_title="Marginal Effect (% of maximum)",
        xaxis_tickformat="$,.0f",
        yaxis_tickformat=".0%",
        hovermode='x unified',
        legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        height=400
    )
    
    return fig


def create_contribution_waterfall(contributions: Dict[str, float]) -> go.Figure:
    """Create waterfall chart showing DAU contributions."""
    
    # Prepare data
    labels = ["Baseline (Organic)"]
    values = [BASELINE_DAU]
    colors = ["#CCCCCC"]
    
    for channel_name, contribution in sorted(contributions.items(), key=lambda x: -x[1]):
        config = CHANNEL_CONFIGS[channel_name]
        labels.append(config.display_name)
        values.append(contribution)
        colors.append(config.color)
    
    labels.append("Total DAU")
    values.append(BASELINE_DAU + sum(contributions.values()))
    colors.append("#333333")
    
    # Create waterfall
    fig = go.Figure(go.Waterfall(
        name="DAU",
        orientation="v",
        measure=["absolute"] + ["relative"] * len(contributions) + ["total"],
        x=labels,
        y=[BASELINE_DAU] + list(sorted(contributions.values(), reverse=True)) + [0],
        text=[f"{v:,.0f}" for v in values],
        textposition="outside",
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        decreasing={"marker": {"color": "#EF553B"}},
        increasing={"marker": {"color": "#00CC96"}},
        totals={"marker": {"color": "#636EFA"}}
    ))
    
    fig.update_layout(
        title="DAU Contribution Breakdown",
        yaxis_title="Daily Active Users",
        yaxis_tickformat=",",
        showlegend=False,
        height=400
    )
    
    return fig


def create_allocation_comparison(
    current_spends: Dict[str, float],
    optimal_spends: Dict[str, float]
) -> go.Figure:
    """Create comparison chart of current vs optimal allocation."""
    
    channels = list(CHANNEL_CONFIGS.keys())
    display_names = [CHANNEL_CONFIGS[ch].display_name for ch in channels]
    colors = [CHANNEL_CONFIGS[ch].color for ch in channels]
    
    current_values = [current_spends.get(ch, 0) for ch in channels]
    optimal_values = [optimal_spends.get(ch, 0) for ch in channels]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Current',
        x=display_names,
        y=current_values,
        marker_color='rgba(100, 100, 100, 0.5)',
        text=[f"${v:,.0f}" for v in current_values],
        textposition='auto'
    ))
    
    fig.add_trace(go.Bar(
        name='Optimized',
        x=display_names,
        y=optimal_values,
        marker_color=colors,
        text=[f"${v:,.0f}" for v in optimal_values],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Budget Allocation: Current vs Optimized",
        yaxis_title="Monthly Spend ($)",
        yaxis_tickformat="$,.0f",
        barmode='group',
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        height=400
    )
    
    return fig


def create_roi_table(metrics: Dict[str, Dict]) -> pd.DataFrame:
    """Create ROI metrics table."""
    
    rows = []
    for channel_name, m in metrics.items():
        config = CHANNEL_CONFIGS[channel_name]
        rows.append({
            "Channel": config.display_name,
            "Spend": f"${m['spend']:,.0f}",
            "Incremental DAU": f"{m['contribution']:,.0f}",
            "Revenue": f"${m['incremental_revenue']:,.0f}",
            "ROAS": f"{m['roas']:.2f}x",
            "Marginal ROAS": f"{m['marginal_roas']:.2f}x",
            "CPA": f"${m['cpa']:.2f}",
            "Share": f"{m['share_of_contribution']:.1%}"
        })
    
    return pd.DataFrame(rows)


def create_marginal_roas_chart(spends: Dict[str, float], arpu: float) -> go.Figure:
    """Create marginal ROAS curve for budget allocation decisions."""
    
    fig = go.Figure()
    
    # For each channel, show how marginal ROAS changes with spend
    spend_range = np.linspace(10_000, 400_000, 50)
    
    for channel_name, config in CHANNEL_CONFIGS.items():
        marginal_roas_values = []
        
        for spend in spend_range:
            # Calculate marginal effect
            delta = 1000
            base_spends = {ch: spends[ch] if ch != channel_name else spend for ch in spends}
            plus_spends = {ch: spends[ch] if ch != channel_name else spend + delta for ch in spends}
            
            dau_base, _ = calculate_total_dau(base_spends)
            dau_plus, _ = calculate_total_dau(plus_spends)
            
            marginal_dau = (dau_plus - dau_base)
            marginal_revenue = marginal_dau * arpu
            marginal_roas = marginal_revenue / delta
            marginal_roas_values.append(marginal_roas)
        
        fig.add_trace(go.Scatter(
            x=spend_range,
            y=marginal_roas_values,
            mode='lines',
            name=config.display_name,
            line=dict(color=config.color, width=2),
        ))
        
        # Mark current spend
        current_idx = np.argmin(np.abs(spend_range - spends[channel_name]))
        fig.add_trace(go.Scatter(
            x=[spends[channel_name]],
            y=[marginal_roas_values[min(current_idx, len(marginal_roas_values)-1)]],
            mode='markers',
            marker=dict(color=config.color, size=10),
            showlegend=False
        ))
    
    # Add break-even line
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", 
                  annotation_text="Break-even (ROAS = 1.0)")
    
    fig.update_layout(
        title="Marginal ROAS by Spend Level",
        xaxis_title="Monthly Spend ($)",
        yaxis_title="Marginal ROAS",
        xaxis_tickformat="$,.0f",
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        height=400
    )
    
    return fig


# =============================================================================
# Streamlit App
# =============================================================================

def main():
    st.set_page_config(
        page_title="Streaming Media MMM",
        page_icon="📺",
        layout="wide"
    )
    
    # Header
    st.title("📺 Streaming Media Marketing Mix Model")
    st.markdown("""
    **Optimize your ad-supported streaming marketing budget.**
    
    This interactive tool demonstrates how Media Mix Modeling (MMM) helps streaming platforms 
    understand channel effectiveness and optimize budget allocation. Adjust spend levels to see 
    how predicted DAU and ROI change based on adstock (carryover) and saturation (diminishing returns) effects.
    
    ---
    """)
    
    # Sidebar for budget inputs
    with st.sidebar:
        st.header("💰 Budget Allocation")
        
        st.markdown("**Adjust monthly spend by channel:**")
        
        spends = {}
        for channel_name, config in CHANNEL_CONFIGS.items():
            spends[channel_name] = st.slider(
                config.display_name,
                min_value=int(config.min_spend),
                max_value=int(config.max_spend),
                value=int(config.current_spend),
                step=5000,
                format="$%d",
                key=f"spend_{channel_name}"
            )
        
        total_spend = sum(spends.values())
        st.metric("Total Monthly Budget", f"${total_spend:,.0f}")
        
        st.divider()
        
        # Model parameters
        st.header("⚙️ Model Settings")
        
        arpu = st.slider(
            "ARPU ($/user/month)",
            min_value=1.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
            help="Average Revenue Per User - ad revenue per monthly active user"
        )
        
        st.divider()
        
        # Optimization
        st.header("🎯 Budget Optimizer")
        
        optimize_objective = st.radio(
            "Optimization Goal",
            ["Maximize DAU", "Maximize Profit"],
            help="DAU maximization ignores efficiency; Profit considers ROI"
        )
        
        if st.button("🚀 Optimize Budget", type="primary"):
            objective = "max_dau" if optimize_objective == "Maximize DAU" else "max_roi"
            optimal = optimize_budget(total_spend, objective, arpu)
            st.session_state['optimal_spends'] = optimal
            st.success("Optimization complete! See comparison below.")
    
    # ==========================================================================
    # Main Content
    # ==========================================================================
    
    # Calculate current metrics
    total_dau, contributions = calculate_total_dau(spends)
    metrics = calculate_roi_metrics(spends, arpu)
    
    # Key Metrics Row
    st.header("📊 Predicted Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total DAU",
            value=f"{total_dau:,.0f}",
            delta=f"+{sum(contributions.values()):,.0f} from marketing",
            help="Daily Active Users"
        )
    
    with col2:
        total_revenue = total_dau * arpu
        st.metric(
            label="Est. Monthly Revenue",
            value=f"${total_revenue:,.0f}",
            help="DAU × ARPU"
        )
    
    with col3:
        total_spend = sum(spends.values())
        overall_roas = total_revenue / total_spend if total_spend > 0 else 0
        st.metric(
            label="Overall ROAS",
            value=f"{overall_roas:.2f}x",
            help="Return on Ad Spend (Revenue / Spend)"
        )
    
    with col4:
        profit = total_revenue - total_spend
        st.metric(
            label="Marketing Profit",
            value=f"${profit:,.0f}",
            delta="Revenue - Spend",
            delta_color="normal" if profit > 0 else "inverse"
        )
    
    st.divider()
    
    # Visualizations
    tab1, tab2, tab3 = st.tabs(["📈 Channel Analysis", "🔧 Model Mechanics", "📋 Detailed Metrics"])
    
    with tab1:
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.plotly_chart(
                create_contribution_waterfall(contributions),
                use_container_width=True
            )
        
        with col_right:
            st.plotly_chart(
                create_marginal_roas_chart(spends, arpu),
                use_container_width=True
            )
        
        # Optimization comparison if available
        if 'optimal_spends' in st.session_state:
            st.subheader("🎯 Optimization Results")
            
            optimal_spends = st.session_state['optimal_spends']
            optimal_dau, optimal_contributions = calculate_total_dau(optimal_spends)
            
            col_opt1, col_opt2, col_opt3 = st.columns(3)
            
            with col_opt1:
                dau_change = optimal_dau - total_dau
                st.metric(
                    "Optimized DAU",
                    f"{optimal_dau:,.0f}",
                    f"{dau_change:+,.0f} vs current"
                )
            
            with col_opt2:
                optimal_revenue = optimal_dau * arpu
                rev_change = optimal_revenue - total_revenue
                st.metric(
                    "Optimized Revenue",
                    f"${optimal_revenue:,.0f}",
                    f"${rev_change:+,.0f}"
                )
            
            with col_opt3:
                optimal_profit = optimal_revenue - sum(optimal_spends.values())
                profit_change = optimal_profit - profit
                st.metric(
                    "Optimized Profit",
                    f"${optimal_profit:,.0f}",
                    f"${profit_change:+,.0f}"
                )
            
            st.plotly_chart(
                create_allocation_comparison(spends, optimal_spends),
                use_container_width=True
            )
    
    with tab2:
        st.subheader("Understanding the Model")
        
        col_mech1, col_mech2 = st.columns(2)
        
        with col_mech1:
            st.plotly_chart(
                create_saturation_curves(),
                use_container_width=True
            )
            
            st.markdown("""
            **Saturation (Diminishing Returns)**
            
            The Hill function models how additional spend produces 
            progressively smaller effects. Each channel has different 
            saturation characteristics:
            
            - **CTV**: Slow saturation (high reach potential)
            - **Social**: Moderate saturation 
            - **Search**: Fast saturation (limited intent-based inventory)
            """)
        
        with col_mech2:
            # Adstock visualization
            fig_adstock = go.Figure()
            
            weeks = np.arange(0, 12)
            for channel_name, config in list(CHANNEL_CONFIGS.items())[:3]:  # Show top 3
                decay_curve = [config.adstock_decay ** t for t in weeks]
                fig_adstock.add_trace(go.Scatter(
                    x=weeks,
                    y=decay_curve,
                    mode='lines+markers',
                    name=config.display_name,
                    line=dict(color=config.color, width=2)
                ))
            
            fig_adstock.update_layout(
                title="Adstock Decay Curves (Carryover Effect)",
                xaxis_title="Weeks After Ad Exposure",
                yaxis_title="Remaining Effect (%)",
                yaxis_tickformat=".0%",
                height=400
            )
            
            st.plotly_chart(fig_adstock, use_container_width=True)
            
            st.markdown("""
            **Adstock (Carryover Effect)**
            
            Advertising doesn't just work instantly—it has lasting 
            effects. The decay rate determines how quickly the effect 
            diminishes:
            
            - **CTV** (60% decay): Long-lasting brand effect
            - **Social** (30% decay): Short-lived but immediate
            - **Search** (15% decay): Captures existing intent
            """)
    
    with tab3:
        st.subheader("Channel ROI Metrics")
        
        df_metrics = create_roi_table(metrics)
        st.dataframe(
            df_metrics,
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("""
        **Metric Definitions:**
        - **ROAS**: Total Return on Ad Spend (Revenue / Cost)
        - **Marginal ROAS**: Return on the *next* dollar spent (indicates where to shift budget)
        - **CPA**: Cost Per Acquisition (per incremental DAU)
        - **Share**: Channel's share of total marketing-driven DAU
        
        **Decision Rule:** Shift budget from channels with low marginal ROAS to channels 
        with high marginal ROAS until they equalize (optimal allocation).
        """)
        
        # Export functionality
        st.divider()
        st.subheader("📥 Export Results")
        
        export_data = {
            "total_dau": total_dau,
            "total_spend": total_spend,
            "total_revenue": total_revenue,
            "overall_roas": overall_roas,
            "channels": {
                ch: {
                    "spend": spends[ch],
                    "contribution": contributions[ch],
                    **metrics[ch]
                }
                for ch in spends.keys()
            }
        }
        
        st.download_button(
            label="Download Results (JSON)",
            data=json.dumps(export_data, indent=2, default=str),
            file_name="mmm_results.json",
            mime="application/json"
        )
    
    # Methodology
    with st.expander("📚 Methodology & Assumptions"):
        st.markdown("""
        ### Media Mix Model Structure
        
        This demo uses a simplified but realistic MMM structure commonly used in streaming media:
        
        **Model Equation:**
        ```
        DAU = Baseline + Σ (Coefficient_i × Saturation(Adstock(Spend_i)))
        ```
        
        **Components:**
        
        1. **Baseline DAU (2.5M):** Organic users who would engage without marketing
        
        2. **Adstock Transformation (Geometric Decay):**
           ```
           Adstocked_Spend = Spend × Σ(decay^t) for t = 0 to n
           ```
           Models the carryover effect of advertising over time.
        
        3. **Saturation Transformation (Hill Function):**
           ```
           Saturated = Spend^n / (K^n + Spend^n)
           ```
           Models diminishing returns at higher spend levels.
        
        4. **Channel Coefficient:** Scales the saturated effect to DAU contribution.
        
        ### Parameter Calibration
        
        In production, these parameters would be estimated from historical data using:
        - Ridge regression (handles multicollinearity)
        - Bayesian inference (uncertainty quantification)
        - Incrementality tests (causal validation)
        
        The demo uses realistic parameters based on typical streaming media patterns:
        
        | Channel | Adstock Decay | Saturation K | Coefficient |
        |---------|---------------|--------------|-------------|
        | CTV | 0.60 (long) | $150K | 0.35 (high) |
        | Social | 0.30 (short) | $100K | 0.25 |
        | Programmatic | 0.40 | $80K | 0.15 |
        | Search | 0.15 (very short) | $60K | 0.20 |
        | Audio | 0.50 | $50K | 0.10 |
        
        ### Limitations
        
        This demo simplifies several real-world complexities:
        - No seasonality or trend decomposition
        - No interaction effects between channels
        - No lag structure (all effects are contemporaneous)
        - No confidence intervals (would require Bayesian approach)
        
        For production MMM, consider using [Meta's Robyn](https://github.com/facebookexperimental/Robyn) 
        or [Google's LightweightMMM](https://github.com/google/lightweight_mmm).
        
        ---
        *Built with Python, Streamlit, NumPy, and Plotly*
        """)
    
    # Footer
    st.divider()
    st.caption("""
    **About this tool:** A demonstration of Marketing Mix Modeling concepts applied to 
    ad-supported streaming media. Built to showcase the analytical frameworks used to 
    optimize marketing spend across channels like CTV, social, and programmatic.
    
    [GitHub](https://github.com/yourusername/streaming-mmm) | 
    [LinkedIn](https://linkedin.com/in/data-arts-data-science) |
    Built by Michael Johnson
    """)


if __name__ == "__main__":
    main()

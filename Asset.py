import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="Asset Management Dashboard",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Compact CSS
st.markdown("""
<style>
    .block-container {padding-top: 1rem; padding-bottom: 0rem;}
    h1 {font-size: 1.8rem; margin: 0; padding: 0;}
    h2 {font-size: 1.2rem; margin: 0.3rem 0;}
    h3 {font-size: 1rem; margin: 0.2rem 0;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {padding: 8px 16px; font-size: 0.9rem;}
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0.8rem;
        border-radius: 8px;
        color: white;
        text-align: center;
    }
    .metric-card h3 {font-size: 0.75rem; margin: 0;}
    .metric-card h2 {font-size: 1.3rem; margin: 0.2rem 0;}
    .metric-card p {font-size: 0.7rem; margin: 0;}
    div[data-testid="stMetricValue"] {font-size: 1.2rem;}
    div[data-testid="stMetricLabel"] {font-size: 0.8rem;}
    .summary-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .recommendation-box {
        background: #e0f7fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #00acc1;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

class AssetManagementML:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def generate_sample_data(self):
        # Portfolio data
        self.portfolio = pd.DataFrame({
            'Asset': ['BBCA', 'BBRI', 'TLKM', 'ASII', 'UNVR', 'BMRI', 'BBNI'],
            'Sector': ['Banking', 'Banking', 'Telecom', 'Automotive', 'Consumer', 'Banking', 'Banking'],
            'Amount': [50000000, 40000000, 30000000, 25000000, 22000000, 20000000, 18000000],
            'Return': [12.5, 10.8, 8.5, 9.2, 7.8, 11.2, 9.8],
            'Risk': [15.2, 18.5, 12.3, 16.8, 10.5, 17.2, 14.8]
        })
        
        # Historical price data
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', '2024-12-31', freq='D')
        base_price = 8500
        prices = [base_price]
        
        for i in range(len(dates)-1):
            change = np.random.normal(0.001, 0.02)
            prices.append(prices[-1] * (1 + change))
        
        self.price_data = pd.DataFrame({
            'Date': dates,
            'Price': prices
        })
        
        return True
    
    def portfolio_optimization(self, filtered_portfolio):
        returns = filtered_portfolio['Return'].values / 100
        risks = filtered_portfolio['Risk'].values / 100
        n_assets = len(returns)
        
        if n_assets < 2:
            return 0, 0, 0, filtered_portfolio, np.array([[1]])
        
        corr_matrix = np.eye(n_assets)
        for i in range(n_assets):
            for j in range(i+1, n_assets):
                corr_matrix[i,j] = corr_matrix[j,i] = np.random.uniform(0.3, 0.7)
        
        cov_matrix = np.outer(risks, risks) * corr_matrix
        
        def neg_sharpe_ratio(weights):
            portfolio_return = np.dot(weights, returns)
            portfolio_risk = np.sqrt(np.dot(weights, np.dot(cov_matrix, weights)))
            if portfolio_risk == 0:
                return 0
            return -(portfolio_return / portfolio_risk)
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(n_assets))
        x0 = np.array([1/n_assets] * n_assets)
        
        result = minimize(neg_sharpe_ratio, x0, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        optimal_weights = result.x
        optimal_return = np.dot(optimal_weights, returns)
        optimal_risk = np.sqrt(np.dot(optimal_weights, np.dot(cov_matrix, optimal_weights)))
        optimal_sharpe = optimal_return / optimal_risk if optimal_risk > 0 else 0
        
        filtered_portfolio = filtered_portfolio.copy()
        filtered_portfolio['Optimal_Allocation'] = optimal_weights * 100
        
        return optimal_return, optimal_risk, optimal_sharpe, filtered_portfolio, corr_matrix
    
    def price_prediction(self, days_back, forecast_days):
        df = self.price_data.copy()
        
        if days_back > 0:
            cutoff_date = df['Date'].max() - timedelta(days=days_back)
            df = df[df['Date'] >= cutoff_date]
        
        df['Day'] = range(len(df))
        df['MA_7'] = df['Price'].rolling(window=7).mean()
        df['MA_30'] = df['Price'].rolling(window=30).mean()
        df['Volatility'] = df['Price'].rolling(window=30).std()
        df = df.dropna()
        
        if len(df) < 50:
            return None, None, df, 0, 0
        
        train_size = int(len(df) * 0.8)
        train = df[:train_size]
        test = df[train_size:]
        
        X_train = train[['Day', 'MA_7', 'MA_30', 'Volatility']]
        y_train = train['Price']
        X_test = test[['Day', 'MA_7', 'MA_30', 'Volatility']]
        y_test = test['Price']
        
        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        rf_model.fit(X_train, y_train)
        
        from sklearn.metrics import mean_squared_error, r2_score
        rf_pred = rf_model.predict(X_test)
        rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
        rf_r2 = r2_score(y_test, rf_pred)
        
        last_day = df['Day'].iloc[-1]
        future_days = np.arange(last_day + 1, last_day + forecast_days + 1)
        last_ma7 = df['MA_7'].iloc[-1]
        last_ma30 = df['MA_30'].iloc[-1]
        last_vol = df['Volatility'].iloc[-1]
        
        future_features = [[day, last_ma7, last_ma30, last_vol] for day in future_days]
        future_X = pd.DataFrame(future_features, columns=['Day', 'MA_7', 'MA_30', 'Volatility'])
        future_pred = rf_model.predict(future_X)
        
        return future_pred, future_days, df, rf_rmse, rf_r2
    
    def anomaly_detection(self, days_back):
        df = self.price_data.copy()
        
        if days_back > 0:
            cutoff_date = df['Date'].max() - timedelta(days=days_back)
            df = df[df['Date'] >= cutoff_date]
        
        df['Returns'] = df['Price'].pct_change()
        df = df.dropna()
        
        if len(df) < 10:
            return df, pd.DataFrame()
        
        features = ['Returns', 'Price']
        X = df[features].values
        X_scaled = self.scaler.fit_transform(X)
        
        iso_forest = IsolationForest(contamination=0.05, random_state=42)
        df['Anomaly'] = iso_forest.fit_predict(X_scaled)
        
        anomalies = df[df['Anomaly'] == -1].copy()
        
        return df, anomalies
    
    def monte_carlo_simulation(self, filtered_portfolio, n_simulations):
        if 'Optimal_Allocation' not in filtered_portfolio.columns:
            return np.array([]), 0
        
        returns = filtered_portfolio['Return'].values / 100
        risks = filtered_portfolio['Risk'].values / 100
        weights = filtered_portfolio['Optimal_Allocation'].values / 100
        
        portfolio_return = np.dot(weights, returns)
        portfolio_risk = np.sqrt(np.dot(weights**2, risks**2))
        
        simulations = np.zeros(n_simulations)
        
        for i in range(n_simulations):
            random_returns = np.random.normal(portfolio_return/252, 
                                             portfolio_risk/np.sqrt(252), 
                                             252)
            simulations[i] = np.prod(1 + random_returns) - 1
        
        var_95 = np.percentile(simulations, 5)
        
        return simulations, var_95

@st.cache_resource
def load_model():
    return AssetManagementML()

am = load_model()

# Auto-load data
if not st.session_state.data_loaded:
    am.generate_sample_data()
    st.session_state.data_loaded = True

# Header
st.markdown("# 💼 Asset Management & Financial Analysis Dashboard")

# DYNAMIC FILTERS
st.markdown("### 🎛️ Dynamic Filters")

filter_col1, filter_col2, filter_col3, filter_col4, filter_col5 = st.columns([2, 2, 1.5, 1.5, 1])

with filter_col1:
    selected_assets = st.multiselect(
        "Select Assets",
        options=am.portfolio['Asset'].tolist(),
        default=am.portfolio['Asset'].tolist()[:5],
        key='asset_filter'
    )

with filter_col2:
    selected_sectors = st.multiselect(
        "Select Sectors",
        options=am.portfolio['Sector'].unique().tolist(),
        default=am.portfolio['Sector'].unique().tolist(),
        key='sector_filter'
    )

with filter_col3:
    date_range = st.selectbox(
        "Historical Period",
        options=['30 Days', '90 Days', '180 Days', '1 Year', 'All'],
        index=2,
        key='date_range'
    )

with filter_col4:
    forecast_period = st.selectbox(
        "Forecast Period",
        options=['30 Days', '60 Days', '90 Days', '180 Days'],
        index=2,
        key='forecast_period'
    )

with filter_col5:
    sim_count = st.selectbox(
        "Simulations",
        options=[500, 1000, 2000],
        index=0,
        key='sim_count'
    )

# Process filters
days_map = {'30 Days': 30, '90 Days': 90, '180 Days': 180, '1 Year': 365, 'All': 0}
forecast_map = {'30 Days': 30, '60 Days': 60, '90 Days': 90, '180 Days': 180}

days_back = days_map[date_range]
forecast_days = forecast_map[forecast_period]

# Filter portfolio
filtered_portfolio = am.portfolio[
    (am.portfolio['Asset'].isin(selected_assets)) & 
    (am.portfolio['Sector'].isin(selected_sectors))
].copy()

if len(filtered_portfolio) == 0:
    st.error("⚠️ No assets selected. Please select at least one asset.")
    st.stop()

# Calculate all metrics
opt_return, opt_risk, opt_sharpe, filtered_portfolio, corr_matrix = am.portfolio_optimization(filtered_portfolio)
total_value = filtered_portfolio['Amount'].sum()
future_pred, future_days, historical_df, rf_rmse, rf_r2 = am.price_prediction(days_back, forecast_days)
df_anomaly, anomalies = am.anomaly_detection(days_back)
simulations, var_95 = am.monte_carlo_simulation(filtered_portfolio, sim_count)

st.markdown("---")

# TABS
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Portfolio Analysis", 
    "🔮 Price Prediction", 
    "🔍 Anomaly Detection", 
    "🎲 Risk Analysis", 
    "📋 Executive Summary"
])

# TAB 1: Portfolio Analysis
with tab1:
    st.markdown("## 📊 Portfolio Optimization & Allocation")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Assets", f"Rp {total_value/1000000:.0f}M")
    with col2:
        st.metric("Expected Return", f"{opt_return*100:.2f}%")
    with col3:
        st.metric("Portfolio Risk", f"{opt_risk*100:.2f}%")
    with col4:
        st.metric("Sharpe Ratio", f"{opt_sharpe:.2f}")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Asset Allocation")
        fig = go.Figure(data=[go.Pie(
            labels=filtered_portfolio['Asset'],
            values=filtered_portfolio['Optimal_Allocation'],
            hole=0.5,
            marker=dict(colors=px.colors.qualitative.Set3),
            textinfo='label+percent',
            textfont_size=11
        )])
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.markdown("### Risk-Return Profile")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=filtered_portfolio['Risk'],
            y=filtered_portfolio['Return'],
            mode='markers+text',
            marker=dict(
                size=filtered_portfolio['Optimal_Allocation'] * 5,
                color=filtered_portfolio['Optimal_Allocation'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Allocation %")
            ),
            text=filtered_portfolio['Asset'],
            textposition="top center"
        ))
        fig.update_layout(
            height=350,
            xaxis_title="Risk (%)",
            yaxis_title="Return (%)",
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### Portfolio Details")
    display_df = filtered_portfolio[['Asset', 'Sector', 'Amount', 'Return', 'Risk', 'Optimal_Allocation']].copy()
    display_df['Amount'] = display_df['Amount'].apply(lambda x: f"Rp {x/1000000:.1f}M")
    display_df['Return'] = display_df['Return'].apply(lambda x: f"{x:.2f}%")
    display_df['Risk'] = display_df['Risk'].apply(lambda x: f"{x:.2f}%")
    display_df['Optimal_Allocation'] = display_df['Optimal_Allocation'].apply(lambda x: f"{x:.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    if len(filtered_portfolio) >= 2:
        st.markdown("### Asset Correlation Matrix")
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix,
            x=filtered_portfolio['Asset'],
            y=filtered_portfolio['Asset'],
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr_matrix, 2),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

# TAB 2: Price Prediction
with tab2:
    st.markdown("## 🔮 Machine Learning Price Prediction")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Historical Period", date_range)
    with col2:
        st.metric("Forecast Period", forecast_period)
    with col3:
        st.metric("Model R² Score", f"{rf_r2:.4f}" if rf_r2 > 0 else "N/A")
    with col4:
        st.metric("Model RMSE", f"{rf_rmse:.2f}" if rf_rmse > 0 else "N/A")
    
    if future_pred is not None:
        st.markdown("### Price Forecast Chart")
        fig = go.Figure()
        
        # Historical
        fig.add_trace(go.Scatter(
            x=historical_df['Date'],
            y=historical_df['Price'],
            mode='lines',
            name='Historical Price',
            line=dict(color='#667eea', width=2)
        ))
        
        # Forecast
        future_dates = pd.date_range(
            historical_df['Date'].iloc[-1], 
            periods=len(future_pred)+1
        )[1:]
        
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=future_pred,
            mode='lines',
            name='ML Forecast',
            line=dict(color='#f59e0b', width=3, dash='dot')
        ))
        
        fig.update_layout(
            height=400,
            xaxis_title="Date",
            yaxis_title="Price (Rp)",
            hovermode='x unified',
            legend=dict(x=0, y=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Prediction Summary")
            current_price = historical_df['Price'].iloc[-1]
            predicted_price = future_pred[-1]
            price_change = ((predicted_price - current_price) / current_price) * 100
            
            st.write(f"**Current Price:** Rp {current_price:,.2f}")
            st.write(f"**Predicted Price ({forecast_period}):** Rp {predicted_price:,.2f}")
            st.write(f"**Expected Change:** {price_change:+.2f}%")
            
            if price_change > 5:
                st.success("📈 Strong upward trend predicted")
            elif price_change > 0:
                st.info("📊 Moderate upward trend predicted")
            elif price_change > -5:
                st.warning("📉 Slight downward trend predicted")
            else:
                st.error("⚠️ Strong downward trend predicted")
        
        with col2:
            st.markdown("### Model Performance")
            st.write(f"**R² Score:** {rf_r2:.4f} (Accuracy: {rf_r2*100:.2f}%)")
            st.write(f"**RMSE:** Rp {rf_rmse:,.2f}")
            st.write(f"**Data Points:** {len(historical_df)}")
            st.write(f"**Algorithm:** Random Forest Regressor")
            
            if rf_r2 > 0.8:
                st.success("✅ Excellent model performance")
            elif rf_r2 > 0.6:
                st.info("ℹ️ Good model performance")
            else:
                st.warning("⚠️ Model performance could be improved")
    else:
        st.warning("⚠️ Insufficient data for prediction. Please select a longer historical period.")

# TAB 3: Anomaly Detection
with tab3:
    st.markdown("## 🔍 Anomaly Detection Analysis")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Data Points", len(df_anomaly))
    with col2:
        st.metric("Anomalies Detected", len(anomalies))
    with col3:
        st.metric("Anomaly Rate", f"{(len(anomalies)/len(df_anomaly))*100:.2f}%" if len(df_anomaly) > 0 else "0%")
    with col4:
        st.metric("Analysis Period", date_range)
    
    st.markdown("### Anomaly Detection Chart")
    fig = go.Figure()
    
    normal = df_anomaly[df_anomaly['Anomaly'] == 1]
    fig.add_trace(go.Scatter(
        x=normal['Date'],
        y=normal['Returns'],
        mode='markers',
        name='Normal Returns',
        marker=dict(size=4, color='#3b82f6', opacity=0.5)
    ))
    
    if len(anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=anomalies['Date'],
            y=anomalies['Returns'],
            mode='markers',
            name='Anomalies',
            marker=dict(size=12, color='#ef4444', symbol='x', line=dict(width=2, color='darkred'))
        ))
    
    fig.update_layout(
        height=400,
        xaxis_title="Date",
        yaxis_title="Returns (%)",
        hovermode='closest',
        legend=dict(x=0, y=1)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    if len(anomalies) > 0:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Recent Anomalies")
            recent = anomalies.tail(10).copy()
            recent['Date'] = recent['Date'].dt.strftime('%Y-%m-%d')
            recent['Returns'] = recent['Returns'].apply(lambda x: f"{x*100:.2f}%")
            recent['Price'] = recent['Price'].apply(lambda x: f"Rp {x:,.2f}")
            st.dataframe(recent[['Date', 'Price', 'Returns']], use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### Anomaly Statistics")
            st.write(f"**Largest Positive Anomaly:** {anomalies['Returns'].max()*100:.2f}%")
            st.write(f"**Largest Negative Anomaly:** {anomalies['Returns'].min()*100:.2f}%")
            st.write(f"**Average Anomaly Magnitude:** {abs(anomalies['Returns']).mean()*100:.2f}%")
            st.write(f"**Detection Algorithm:** Isolation Forest")
            
            if len(anomalies) > len(df_anomaly) * 0.1:
                st.warning("⚠️ High anomaly rate detected - investigate market conditions")
            else:
                st.success("✅ Normal anomaly rate - portfolio stable")
    else:
        st.info("✅ No anomalies detected in the selected period")

# TAB 4: Risk Analysis
with tab4:
    st.markdown("## 🎲 Monte Carlo Risk Analysis")
    
    if len(simulations) > 0:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Simulations", f"{sim_count:,}")
        with col2:
            st.metric("Expected Return", f"{np.mean(simulations)*100:.2f}%")
        with col3:
            st.metric("VaR 95%", f"{var_95*100:.2f}%", delta=f"{var_95*100:.2f}%", delta_color="inverse")
        with col4:
            st.metric("Best Case (95%)", f"{np.percentile(simulations, 95)*100:.2f}%")
        
        st.markdown("### Return Distribution")
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=simulations * 100,
            nbinsx=50,
            name='Return Distribution',
            marker_color='#8b5cf6',
            opacity=0.7
        ))
        
        fig.add_vline(x=var_95*100, line_dash="dash", line_color="red", line_width=3,
                      annotation_text=f"VaR 95%: {var_95*100:.2f}%",
                      annotation_position="top right")
        
        fig.add_vline(x=np.mean(simulations)*100, line_dash="dash", line_color="green", line_width=2,
                      annotation_text=f"Expected: {np.mean(simulations)*100:.2f}%",
                      annotation_position="top left")
        
        fig.update_layout(
            height=400,
            xaxis_title="Annual Return (%)",
            yaxis_title="Frequency",
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Risk Metrics")
            st.metric("Standard Deviation", f"{np.std(simulations)*100:.2f}%")
            st.metric("VaR 99% (Worst Case)", f"{np.percentile(simulations, 1)*100:.2f}%", delta_color="inverse")
            st.metric("Median Return", f"{np.median(simulations)*100:.2f}%")
            st.metric("Positive Return Probability", f"{(simulations > 0).sum() / len(simulations) * 100:.1f}%")
        
        with col2:
            st.markdown("### Stress Test Scenarios")
            scenarios = pd.DataFrame({
                'Scenario': ['Market Crash', 'Bear Market', 'Normal Correction', 'Bull Market', 'Strong Bull'],
                'Impact': ['-30%', '-15%', '-5%', '+20%', '+40%'],
                'Portfolio Value': [
                    f"Rp {total_value*0.7/1e6:.1f}M",
                    f"Rp {total_value*0.85/1e6:.1f}M",
                    f"Rp {total_value*0.95/1e6:.1f}M",
                    f"Rp {total_value*1.2/1e6:.1f}M",
                    f"Rp {total_value*1.4/1e6:.1f}M"
                ],
                'Loss/Gain': [
                    f"-Rp {total_value*0.3/1e6:.1f}M",
                    f"-Rp {total_value*0.15/1e6:.1f}M",
                    f"-Rp {total_value*0.05/1e6:.1f}M",
                    f"+Rp {total_value*0.2/1e6:.1f}M",
                    f"+Rp {total_value*0.4/1e6:.1f}M"
                ]
            })
            st.dataframe(scenarios, use_container_width=True, hide_index=True)
    else:
        st.warning("⚠️ Select at least 2 assets for risk analysis")

# TAB 5: Executive Summary
with tab5:
    st.markdown("## 📋 Executive Summary Report")
    
    summary_html = f"""
    <div class="summary-box">
        <h2>📊 Portfolio Performance Overview</h2>
        <p><strong>Report Date:</strong> {datetime.now().strftime('%B %d, %Y')}</p>
        <p><strong>Analysis Period:</strong> {date_range}</p>
        <p><strong>Assets Under Management:</strong> {len(filtered_portfolio)} assets across {len(selected_sectors)} sectors</p>
    </div>
    """
    st.markdown(summary_html, unsafe_allow_html=True)
    
    # Key Metrics Summary
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        metric_html = f"""
        <div class="metric-card">
            <h3>Total Value</h3>
            <h2>Rp {total_value/1000000:.0f}M</h2>
            <p>AUM</p>
        </div>
        """
        st.markdown(metric_html, unsafe_allow_html=True)
    
    with col2:
        metric_html = f"""
        <div class="metric-card">
            <h3>Expected Return</h3>
            <h2>{opt_return*100:.2f}%</h2>
            <p>Annualized</p>
        </div>
        """
        st.markdown(metric_html, unsafe_allow_html=True)
    
    with col3:
        metric_html = f"""
        <div class="metric-card">
            <h3>Portfolio Risk</h3>
            <h2>{opt_risk*100:.2f}%</h2>
            <p>Volatility</p>
        </div>
        """
        st.markdown(metric_html, unsafe_allow_html=True)
    
    with col4:
        metric_html = f"""
        <div class="metric-card">
            <h3>Sharpe Ratio</h3>
            <h2>{opt_sharpe:.2f}</h2>
            <p>Risk-Adjusted</p>
        </div>
        """
        st.markdown(metric_html, unsafe_allow_html=True)
    
    with col5:
        var_value = var_95*100 if len(simulations) > 0 else 0
        metric_html = f"""
        <div class="metric-card">
            <h3>VaR 95%</h3>
            <h2>{var_value:.2f}%</h2>
            <p>Max Loss</p>
        </div>
        """
        st.markdown(metric_html, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Two column layout for summary
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Portfolio Composition")
        
        # Top 3 holdings
        top_holdings = filtered_portfolio.nlargest(3, 'Optimal_Allocation')
        st.write("**Top 3 Holdings:**")
        for idx, row in top_holdings.iterrows():
            st.write(f"• **{row['Asset']}** ({row['Sector']}): {row['Optimal_Allocation']:.1f}%")
        
        st.write(f"\n**Sector Distribution:**")
        sector_summary = filtered_portfolio.groupby('Sector')['Optimal_Allocation'].sum().sort_values(ascending=False)
        for sector, alloc in sector_summary.items():
            st.write(f"• {sector}: {alloc:.1f}%")
        
        st.markdown("### 📈 Performance Metrics")
        performance_data = {
            'Metric': ['Expected Annual Return', 'Portfolio Volatility', 'Sharpe Ratio', 'Best Asset', 'Risk Level'],
            'Value': [
                f"{opt_return*100:.2f}%",
                f"{opt_risk*100:.2f}%",
                f"{opt_sharpe:.2f}",
                filtered_portfolio.loc[filtered_portfolio['Return'].idxmax(), 'Asset'],
                "Moderate" if opt_risk*100 < 15 else "High"
            ]
        }
        st.dataframe(pd.DataFrame(performance_data), use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("### 🔮 Forecast & Risk Assessment")
        
        if future_pred is not None and len(future_pred) > 0:
            current_price = historical_df['Price'].iloc[-1]
            predicted_price = future_pred[-1]
            price_change = ((predicted_price - current_price) / current_price) * 100
            
            st.write(f"**Price Forecast ({forecast_period}):**")
            st.write(f"• Current: Rp {current_price:,.2f}")
            st.write(f"• Predicted: Rp {predicted_price:,.2f}")
            st.write(f"• Change: {price_change:+.2f}%")
            st.write(f"• Model Accuracy: {rf_r2*100:.1f}%")
        
        if len(simulations) > 0:
            st.write(f"\n**Risk Analysis ({sim_count} simulations):**")
            st.write(f"• Expected Return: {np.mean(simulations)*100:.2f}%")
            st.write(f"• Value at Risk (95%): {var_95*100:.2f}%")
            st.write(f"• Best Case (95th percentile): {np.percentile(simulations, 95)*100:.2f}%")
            st.write(f"• Worst Case (5th percentile): {np.percentile(simulations, 5)*100:.2f}%")
        
        st.write(f"\n**Anomaly Detection:**")
        st.write(f"• Anomalies Found: {len(anomalies)}")
        st.write(f"• Anomaly Rate: {(len(anomalies)/len(df_anomaly))*100:.2f}%" if len(df_anomaly) > 0 else "0%")
        st.write(f"• Status: {'⚠️ Review Required' if len(anomalies) > 10 else '✅ Normal'}")
    
    st.markdown("---")
    
    # Recommendations
    st.markdown("### 💡 Key Recommendations")
    
    recommendations = []
    
    # Sharpe ratio recommendation
    if opt_sharpe > 1.5:
        recommendations.append(("✅ Excellent", "Portfolio shows excellent risk-adjusted returns. Maintain current allocation strategy."))
    elif opt_sharpe > 1.0:
        recommendations.append(("ℹ️ Good", "Portfolio has good risk-adjusted returns. Consider minor rebalancing for optimization."))
    else:
        recommendations.append(("⚠️ Review", "Portfolio risk-adjusted returns could be improved. Consider rebalancing towards higher Sharpe ratio assets."))
    
    # Risk recommendation
    if opt_risk * 100 > 18:
        recommendations.append(("⚠️ High Risk", "Portfolio volatility is high. Consider adding more defensive assets to reduce risk."))
    elif opt_risk * 100 < 10:
        recommendations.append(("ℹ️ Low Risk", "Portfolio is conservative. Consider adding growth assets if higher returns are desired."))
    else:
        recommendations.append(("✅ Balanced", "Portfolio risk level is well-balanced for moderate growth objectives."))
    
    # Diversification recommendation
    if len(filtered_portfolio) < 4:
        recommendations.append(("⚠️ Diversification", "Portfolio concentration is high. Consider adding more assets for better diversification."))
    else:
        recommendations.append(("✅ Diversified", "Portfolio is well-diversified across multiple assets and sectors."))
    
    # Anomaly recommendation
    if len(anomalies) > len(df_anomaly) * 0.08:
        recommendations.append(("⚠️ Market Volatility", "High anomaly rate detected. Monitor market conditions closely and consider defensive positions."))
    
    # Forecast recommendation
    if future_pred is not None and len(future_pred) > 0:
        price_change = ((future_pred[-1] - historical_df['Price'].iloc[-1]) / historical_df['Price'].iloc[-1]) * 100
        if price_change > 10:
            recommendations.append(("📈 Bullish", "ML forecast shows strong upward trend. Current positions look favorable."))
        elif price_change < -10:
            recommendations.append(("📉 Bearish", "ML forecast indicates downward trend. Consider risk mitigation strategies."))
    
    for status, recommendation in recommendations:
        rec_html = f"""
        <div class="recommendation-box">
            <strong>{status}:</strong> {recommendation}
        </div>
        """
        st.markdown(rec_html, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Action Items
    st.markdown("### 📝 Action Items")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Short Term (1-3 months):**")
        st.write("☐ Review and rebalance portfolio quarterly")
        st.write("☐ Monitor top performing assets")
        st.write("☐ Track anomaly patterns")
        st.write("☐ Adjust based on ML forecasts")
    
    with col2:
        st.markdown("**Long Term (3-12 months):**")
        st.write("☐ Diversify into new sectors if needed")
        st.write("☐ Optimize for better Sharpe ratio")
        st.write("☐ Review risk tolerance annually")
        st.write("☐ Update investment strategy")
    
    st.markdown("---")
    
    # Download Report
    st.markdown("### 📥 Export Report")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv_portfolio = filtered_portfolio.to_csv(index=False)
        st.download_button(
            label="📊 Download Portfolio Data",
            data=csv_portfolio,
            file_name=f"portfolio_report_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        if len(anomalies) > 0:
            csv_anomalies = anomalies.to_csv(index=False)
            st.download_button(
                label="🔍 Download Anomalies",
                data=csv_anomalies,
                file_name=f"anomalies_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
    
    with col3:
        # Create summary report
        summary_text = f"""EXECUTIVE SUMMARY REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

PORTFOLIO OVERVIEW
Total Assets: Rp {total_value:,.0f}
Number of Holdings: {len(filtered_portfolio)}
Sectors: {', '.join(selected_sectors)}

PERFORMANCE METRICS
Expected Return: {opt_return*100:.2f}%
Portfolio Risk: {opt_risk*100:.2f}%
Sharpe Ratio: {opt_sharpe:.2f}

RISK ANALYSIS
VaR 95%: {var_95*100:.2f}%
Anomalies Detected: {len(anomalies)}

TOP HOLDINGS
{chr(10).join([f"{row['Asset']}: {row['Optimal_Allocation']:.2f}%" for _, row in filtered_portfolio.nlargest(5, 'Optimal_Allocation').iterrows()])}
        """
        
        st.download_button(
            label="📋 Download Summary",
            data=summary_text,
            file_name=f"executive_summary_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    st.markdown("---")
    st.caption("💡 **Disclaimer:** This analysis is for educational purposes only and should not be considered as financial advice. Always consult with a qualified financial advisor before making investment decisions.")
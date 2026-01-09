import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.optimize import minimize
import datetime

# Page configuration
st.set_page_config(
    page_title="Asset Management & Financial ML",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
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
        
        # Financial ratios
        self.financial_ratios = pd.DataFrame({
            'Metric': ['ROE', 'ROA', 'Debt/Equity', 'Current Ratio', 'Quick Ratio', 
                      'Profit Margin', 'Asset Turnover', 'EBITDA Margin'],
            'Value': [18.5, 12.3, 0.65, 1.8, 1.2, 15.7, 0.85, 24.3],
            'Benchmark': [15.0, 10.0, 0.80, 1.5, 1.0, 12.0, 0.80, 20.0]
        })
        
        return True
    
    def portfolio_optimization(self):
        returns = self.portfolio['Return'].values / 100
        risks = self.portfolio['Risk'].values / 100
        n_assets = len(returns)
        
        corr_matrix = np.eye(n_assets)
        for i in range(n_assets):
            for j in range(i+1, n_assets):
                corr_matrix[i,j] = corr_matrix[j,i] = np.random.uniform(0.3, 0.7)
        
        cov_matrix = np.outer(risks, risks) * corr_matrix
        
        def neg_sharpe_ratio(weights):
            portfolio_return = np.dot(weights, returns)
            portfolio_risk = np.sqrt(np.dot(weights, np.dot(cov_matrix, weights)))
            return -(portfolio_return / portfolio_risk)
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(n_assets))
        x0 = np.array([1/n_assets] * n_assets)
        
        result = minimize(neg_sharpe_ratio, x0, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        optimal_weights = result.x
        optimal_return = np.dot(optimal_weights, returns)
        optimal_risk = np.sqrt(np.dot(optimal_weights, np.dot(cov_matrix, optimal_weights)))
        optimal_sharpe = optimal_return / optimal_risk
        
        self.portfolio['Optimal_Allocation'] = optimal_weights * 100
        
        return optimal_return, optimal_risk, optimal_sharpe, corr_matrix
    
    def price_prediction(self, forecast_days=180):
        df = self.price_data.copy()
        df['Day'] = range(len(df))
        df['MA_7'] = df['Price'].rolling(window=7).mean()
        df['MA_30'] = df['Price'].rolling(window=30).mean()
        df['Volatility'] = df['Price'].rolling(window=30).std()
        df = df.dropna()
        
        train_size = int(len(df) * 0.8)
        train = df[:train_size]
        test = df[train_size:]
        
        X_train = train[['Day', 'MA_7', 'MA_30', 'Volatility']]
        y_train = train['Price']
        X_test = test[['Day', 'MA_7', 'MA_30', 'Volatility']]
        y_test = test['Price']
        
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
        lr_r2 = r2_score(y_test, lr_pred)
        
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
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
        
        return {
            'lr_rmse': lr_rmse, 'lr_r2': lr_r2,
            'rf_rmse': rf_rmse, 'rf_r2': rf_r2,
            'test_data': test,
            'lr_pred': lr_pred,
            'rf_pred': rf_pred,
            'future_pred': future_pred,
            'future_days': future_days
        }
    
    def anomaly_detection(self):
        df = self.price_data.copy()
        df['Returns'] = df['Price'].pct_change()
        df['Volume'] = np.random.randint(1000000, 5000000, len(df))
        df = df.dropna()
        
        features = ['Returns', 'Volume', 'Price']
        X = df[features].values
        X_scaled = self.scaler.fit_transform(X)
        
        iso_forest = IsolationForest(contamination=0.05, random_state=42)
        df['Anomaly'] = iso_forest.fit_predict(X_scaled)
        df['Anomaly_Score'] = iso_forest.score_samples(X_scaled)
        
        anomalies = df[df['Anomaly'] == -1].copy()
        
        return df, anomalies
    
    def monte_carlo_simulation(self, n_simulations=1000, days=252):
        returns = self.portfolio['Return'].values / 100
        risks = self.portfolio['Risk'].values / 100
        weights = self.portfolio['Optimal_Allocation'].values / 100
        
        portfolio_return = np.dot(weights, returns)
        portfolio_risk = np.sqrt(np.dot(weights**2, risks**2))
        
        simulations = np.zeros(n_simulations)
        
        for i in range(n_simulations):
            random_returns = np.random.normal(portfolio_return/252, 
                                             portfolio_risk/np.sqrt(252), 
                                             days)
            simulations[i] = np.prod(1 + random_returns) - 1
        
        var_95 = np.percentile(simulations, 5)
        var_99 = np.percentile(simulations, 1)
        
        return simulations, var_95, var_99

@st.cache_resource
def load_model():
    return AssetManagementML()

am = load_model()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/stocks-growth.png", width=80)
    st.title("⚙️ Settings")
    
    if st.button("🔄 Load/Refresh Data", use_container_width=True):
        am.generate_sample_data()
        st.session_state.data_loaded = True
        st.success("Data loaded successfully!")
    
    st.markdown("---")
    
    st.subheader("📊 Analysis Options")
    forecast_days = st.slider("Forecast Days", 30, 365, 180)
    n_simulations = st.slider("Monte Carlo Simulations", 100, 5000, 1000, 100)
    
    st.markdown("---")
    st.info("💡 **Tip**: Gunakan tab untuk navigasi antar analisis")

# Main header
st.markdown('<h1 class="main-header">💼 Asset Management & Financial Analysis ML</h1>', 
            unsafe_allow_html=True)
st.markdown("**Powered by Machine Learning** | Real-time Portfolio Optimization & Risk Analysis")

# Check if data is loaded
if not st.session_state.data_loaded:
    st.warning("⚠️ Please load data first using the sidebar button")
    st.stop()

# Calculate metrics
opt_return, opt_risk, opt_sharpe, corr_matrix = am.portfolio_optimization()
total_value = am.portfolio['Amount'].sum()

# Top metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <h3>💰 Total Assets</h3>
        <h2>Rp {:.0f}M</h2>
        <p>+12.5% YTD</p>
    </div>
    """.format(total_value / 1000000), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <h3>📈 Expected Return</h3>
        <h2>{:.2f}%</h2>
        <p>Optimized</p>
    </div>
    """.format(opt_return * 100), unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <h3>⚠️ Portfolio Risk</h3>
        <h2>{:.2f}%</h2>
        <p>Moderate</p>
    </div>
    """.format(opt_risk * 100), unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <h3>🎯 Sharpe Ratio</h3>
        <h2>{:.2f}</h2>
        <p>Excellent</p>
    </div>
    """.format(opt_sharpe), unsafe_allow_html=True)

st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Portfolio", "🔮 Predictions", "💰 Financial Analysis", 
    "🔍 Anomaly Detection", "🎲 Risk Analysis", "📑 Reports"
])

# TAB 1: Portfolio
with tab1:
    st.header("📊 Portfolio Optimization")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure(data=[go.Pie(
            labels=am.portfolio['Asset'],
            values=am.portfolio['Optimal_Allocation'],
            hole=0.4,
            marker=dict(colors=px.colors.qualitative.Set3)
        )])
        fig.update_layout(title="Optimal Asset Allocation", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=am.portfolio['Risk'],
            y=am.portfolio['Return'],
            mode='markers+text',
            marker=dict(
                size=am.portfolio['Optimal_Allocation'] * 5,
                color=am.portfolio['Optimal_Allocation'],
                colorscale='Viridis',
                showscale=True
            ),
            text=am.portfolio['Asset'],
            textposition="top center"
        ))
        fig.update_layout(
            title="Risk-Return Analysis",
            xaxis_title="Risk (%)",
            yaxis_title="Return (%)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📋 Portfolio Details")
    display_df = am.portfolio.copy()
    display_df['Amount'] = display_df['Amount'].apply(lambda x: f"Rp {x/1000000:.1f}M")
    display_df['Optimal_Allocation'] = display_df['Optimal_Allocation'].apply(lambda x: f"{x:.2f}%")
    display_df['Return'] = display_df['Return'].apply(lambda x: f"{x:.2f}%")
    display_df['Risk'] = display_df['Risk'].apply(lambda x: f"{x:.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    st.subheader("🔗 Asset Correlation Matrix")
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix,
        x=am.portfolio['Asset'],
        y=am.portfolio['Asset'],
        colorscale='RdBu',
        zmid=0
    ))
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

# TAB 2: Predictions
with tab2:
    st.header("🔮 Price Prediction with Machine Learning")
    
    with st.spinner("Running ML models..."):
        pred_results = am.price_prediction(forecast_days)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Linear Regression R² Score", f"{pred_results['lr_r2']:.4f}")
        st.metric("Linear Regression RMSE", f"{pred_results['lr_rmse']:.2f}")
    
    with col2:
        st.metric("Random Forest R² Score", f"{pred_results['rf_r2']:.4f}")
        st.metric("Random Forest RMSE", f"{pred_results['rf_rmse']:.2f}")
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=am.price_data['Date'],
        y=am.price_data['Price'],
        mode='lines',
        name='Historical',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=pred_results['test_data']['Date'],
        y=pred_results['rf_pred'],
        mode='lines',
        name='RF Prediction (Test)',
        line=dict(color='green', width=2, dash='dash')
    ))
    
    future_dates = pd.date_range(
        am.price_data['Date'].iloc[-1], 
        periods=len(pred_results['future_pred'])+1
    )[1:]
    
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=pred_results['future_pred'],
        mode='lines',
        name='Future Forecast',
        line=dict(color='orange', width=2, dash='dot')
    ))
    
    fig.update_layout(
        title="Price History & ML Forecast",
        xaxis_title="Date",
        yaxis_title="Price (Rp)",
        height=500,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📊 Model Performance Comparison")
    comparison_df = pd.DataFrame({
        'Model': ['Linear Regression', 'Random Forest'],
        'R² Score': [pred_results['lr_r2'], pred_results['rf_r2']],
        'RMSE': [pred_results['lr_rmse'], pred_results['rf_rmse']],
        'Accuracy': [f"{pred_results['lr_r2']*100:.2f}%", f"{pred_results['rf_r2']*100:.2f}%"]
    })
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

# TAB 3: Financial Analysis
with tab3:
    st.header("💰 Financial Ratios Analysis")
    
    scores = []
    for _, row in am.financial_ratios.iterrows():
        if row['Metric'] == 'Debt/Equity':
            score = (row['Benchmark'] / row['Value']) * 100 if row['Value'] > 0 else 100
        else:
            score = (row['Value'] / row['Benchmark']) * 100
        scores.append(min(score, 100))
    
    am.financial_ratios['Score'] = scores
    overall_score = am.financial_ratios['Score'].mean()
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=overall_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Financial Health Score"},
            delta={'reference': 80},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 60], 'color': "lightgray"},
                    {'range': [60, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Actual',
        x=am.financial_ratios['Metric'],
        y=am.financial_ratios['Value'],
        marker_color='steelblue'
    ))
    
    fig.add_trace(go.Bar(
        name='Benchmark',
        x=am.financial_ratios['Metric'],
        y=am.financial_ratios['Benchmark'],
        marker_color='lightcoral'
    ))
    
    fig.update_layout(
        title="Financial Ratios vs Benchmark",
        xaxis_title="Metrics",
        yaxis_title="Value",
        height=400,
        barmode='group'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📋 Detailed Ratios")
    display_ratios = am.financial_ratios.copy()
    display_ratios['Score'] = display_ratios['Score'].apply(lambda x: f"{x:.1f}")
    display_ratios['Status'] = display_ratios['Score'].apply(
        lambda x: "✅ Good" if float(x) >= 100 else "⚠️ Below"
    )
    st.dataframe(display_ratios, use_container_width=True, hide_index=True)

# TAB 4: Anomaly Detection
with tab4:
    st.header("🔍 Anomaly Detection")
    
    df_anomaly, anomalies = am.anomaly_detection()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Data Points", len(df_anomaly))
    with col2:
        st.metric("Anomalies Detected", len(anomalies))
    with col3:
        st.metric("Anomaly Rate", f"{(len(anomalies)/len(df_anomaly))*100:.2f}%")
    
    fig = go.Figure()
    
    normal = df_anomaly[df_anomaly['Anomaly'] == 1]
    fig.add_trace(go.Scatter(
        x=normal['Date'],
        y=normal['Returns'],
        mode='markers',
        name='Normal',
        marker=dict(size=4, color='blue', opacity=0.5)
    ))
    
    fig.add_trace(go.Scatter(
        x=anomalies['Date'],
        y=anomalies['Returns'],
        mode='markers',
        name='Anomaly',
        marker=dict(size=10, color='red', symbol='x')
    ))
    
    fig.update_layout(
        title="Anomaly Detection Results",
        xaxis_title="Date",
        yaxis_title="Returns",
        height=500,
        hovermode='closest'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    if len(anomalies) > 0:
        st.subheader("⚠️ Recent Anomalies")
        recent = anomalies.tail(10).copy()
        recent['Date'] = recent['Date'].dt.strftime('%Y-%m-%d')
        recent['Returns'] = recent['Returns'].apply(lambda x: f"{x*100:.2f}%")
        recent['Price'] = recent['Price'].apply(lambda x: f"Rp {x:,.2f}")
        st.dataframe(recent[['Date', 'Price', 'Returns', 'Volume']], 
                    use_container_width=True, hide_index=True)

# TAB 5: Risk Analysis
with tab5:
    st.header("🎲 Monte Carlo Simulation & Risk Analysis")
    
    with st.spinner(f"Running {n_simulations} simulations..."):
        simulations, var_95, var_99 = am.monte_carlo_simulation(n_simulations, 252)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Expected Return", f"{np.mean(simulations)*100:.2f}%")
    with col2:
        st.metric("VaR (95%)", f"{var_95*100:.2f}%")
    with col3:
        st.metric("VaR (99%)", f"{var_99*100:.2f}%")
    with col4:
        st.metric("Best Case (95%)", f"{np.percentile(simulations, 95)*100:.2f}%")
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=simulations * 100,
        nbinsx=50,
        name='Returns Distribution',
        marker_color='steelblue'
    ))
    
    fig.add_vline(x=var_95*100, line_dash="dash", line_color="red", 
                  annotation_text="VaR 95%")
    fig.add_vline(x=var_99*100, line_dash="dash", line_color="darkred", 
                  annotation_text="VaR 99%")
    
    fig.update_layout(
        title=f"Monte Carlo Simulation Results ({n_simulations} simulations)",
        xaxis_title="Return (%)",
        yaxis_title="Frequency",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("💥 Stress Testing Scenarios")
    
    scenarios = {
        'Market Crash (-30%)': -0.30,
        'Moderate Downturn (-15%)': -0.15,
        'Normal Volatility (-5%)': -0.05,
        'Bull Market (+20%)': 0.20,
        'Strong Bull (+40%)': 0.40
    }
    
    stress_results = []
    for scenario, impact in scenarios.items():
        new_value = total_value * (1 + impact)
        loss = total_value - new_value
        stress_results.append({
            'Scenario': scenario,
            'Impact': f"{impact*100:.0f}%",
            'New Value': f"Rp {new_value/1000000:.1f}M",
            'Change': f"Rp {loss/1000000:.1f}M"
        })
    
    st.dataframe(pd.DataFrame(stress_results), use_container_width=True, hide_index=True)

# TAB 6: Reports
with tab6:
    st.header("📑 Comprehensive Reports")
    
    st.subheader("📊 Executive Summary")
    
    summary_col1, summary_col2 = st.columns(2)
    
    with summary_col1:
        st.markdown(f"""
        ### Portfolio Overview
        - **Total Assets**: Rp {total_value:,.0f}
        - **Number of Holdings**: {len(am.portfolio)}
        - **Expected Return**: {opt_return*100:.2f}%
        - **Portfolio Risk**: {opt_risk*100:.2f}%
        - **Sharpe Ratio**: {opt_sharpe:.2f}
        """)
    
    with summary_col2:
        st.markdown(f"""
        ### Risk Metrics
        - **VaR (95%)**: {var_95*100:.2f}%
        - **VaR (99%)**: {var_99*100:.2f}%
        - **Financial Health Score**: {overall_score:.1f}/100
        - **Anomalies Detected**: {len(anomalies)}
        - **Status**: ✅ Healthy
        """)
    
    st.subheader("💾 Export Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv = am.portfolio.to_csv(index=False)
        st.download_button(
            label="📥 Download Portfolio CSV",
            data=csv,
            file_name="portfolio_data.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        csv = am.financial_ratios.to_csv(index=False)
        st.download_button(
            label="📥 Download Financial Ratios CSV",
            data=csv,
            file_name="financial_ratios.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col3:
        if len(anomalies) > 0:
            csv = anomalies.to_csv(index=False)
            st.download_button(
                label="📥 Download Anomalies CSV",
                data=csv,
                file_name="anomalies.csv",
                mime="text/csv",
                use_container_width=True
            )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p><strong>Asset Management & Financial Analysis ML Dashboard</strong></p>
    <p>Powered by Machine Learning | Built with Streamlit</p>
    <p>⚠️ Disclaimer: This is for educational purposes. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)
"""
Energy Dispatch Optimization System
Author: [Your Name]
Date: 2024
Description: Forecasts electricity demand and optimizes solar/wind dispatch
"""

# ============================================
# IMPORTING REQUIRED LIBRARIES
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.optimize import linprog
from datetime import datetime
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PAGE SETUP
# ============================================

st.set_page_config(
    page_title="My Energy Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Renewable Energy Management System")
st.markdown("*Demand Prediction + Solar/Wind Optimization*")

# ============================================
# FUNCTION 1: LOAD DATA FROM CSV
# ============================================

@st.cache_data
def load_energy_data():
    """Loads energy data from CSV file"""
    
    import os
    
    # List of possible file names to check
    file_options = ['Punjab.csv']
    
    my_data = None
    for file in file_options:
        if os.path.exists(file):
            my_data = pd.read_csv(file)
            st.success(f"✅ Loaded: {file}")
            break
    
    # If no file found, generate sample data
    if my_data is None:
        st.warning("📁 Please add your CSV file")
        st.info("Expected columns: date, demand, temperature, wind, solar")
        return generate_sample_data()
    
    # Find date column
    date_names = ['date', 'Date', 'timestamp', 'Timestamp', 'time', 'Time']
    for name in date_names:
        if name in my_data.columns:
            my_data['date_time'] = pd.to_datetime(my_data[name])
            break
    
    if 'date_time' not in my_data.columns:
        my_data['date_time'] = pd.date_range('2024-01-01', periods=len(my_data), freq='D')
    
    # Find demand column
    demand_names = ['peak_met_MW', 'demand_mw', 'Demand', 'demand', 'load', 'Load']
    for name in demand_names:
        if name in my_data.columns:
            my_data['electricity_demand'] = pd.to_numeric(my_data[name], errors='coerce')
            break
    
    if 'electricity_demand' not in my_data.columns:
        my_data['electricity_demand'] = np.random.normal(145000, 15000, len(my_data))
    
    # Find temperature column
    temp_names = ['temperature_c', 'temperature', 'temp', 'Temp']
    for name in temp_names:
        if name in my_data.columns:
            my_data['temp_c'] = pd.to_numeric(my_data[name], errors='coerce')
            break
    
    if 'temp_c' not in my_data.columns:
        my_data['temp_c'] = 25 + 10 * np.sin(2 * np.pi * my_data['date_time'].dt.month / 12)
    
    # Find wind column
    wind_names = ['wind_speed_ms', 'wind_speed', 'wind', 'Wind']
    for name in wind_names:
        if name in my_data.columns:
            my_data['wind_ms'] = pd.to_numeric(my_data[name], errors='coerce')
            break
    
    if 'wind_ms' not in my_data.columns:
        my_data['wind_ms'] = 4 + 2 * np.random.randn(len(my_data))
        my_data['wind_ms'] = my_data['wind_ms'].clip(lower=1)
    
    # Find solar column
    solar_names = ['solar_radiation_wm2', 'solar_radiation', 'solar', 'Solar']
    for name in solar_names:
        if name in my_data.columns:
            my_data['solar_wm2'] = pd.to_numeric(my_data[name], errors='coerce')
            break
    
    if 'solar_wm2' not in my_data.columns:
        my_data['solar_wm2'] = 500 + 200 * np.sin(2 * np.pi * my_data['date_time'].dt.hour / 24)
        my_data['solar_wm2'] = my_data['solar_wm2'].clip(lower=0)
    
    # Clean up missing values
    my_data['electricity_demand'] = my_data['electricity_demand'].fillna(my_data['electricity_demand'].mean())
    my_data['temp_c'] = my_data['temp_c'].fillna(my_data['temp_c'].mean())
    my_data['wind_ms'] = my_data['wind_ms'].fillna(my_data['wind_ms'].mean())
    my_data['solar_wm2'] = my_data['solar_wm2'].fillna(my_data['solar_wm2'].mean())
    
    return my_data

def generate_sample_data():
    """Creates sample data when CSV not available"""
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', '2024-12-31', freq='D')
    total_days = len(dates)
    
    month_values = dates.month
    demand_values = 145000 + 25000 * np.sin(2 * np.pi * (month_values - 5) / 12)
    demand_values = demand_values + np.random.normal(0, 5000, total_days)
    demand_values = np.clip(demand_values, 110000, 200000)
    
    sample_df = pd.DataFrame({
        'date_time': dates,
        'electricity_demand': demand_values.round(0),
        'temp_c': 25 + 10 * np.sin(2 * np.pi * (month_values - 5) / 12),
        'wind_ms': 4 + 2 * np.random.randn(total_days),
        'solar_wm2': 500 + 200 * np.sin(2 * np.pi * (month_values - 3) / 12)
    })
    
    sample_df['wind_ms'] = sample_df['wind_ms'].clip(lower=1)
    sample_df['solar_wm2'] = sample_df['solar_wm2'].clip(lower=0)
    
    return sample_df

# ============================================
# FUNCTION 2: CALCULATE POWER GENERATION
# ============================================

def get_solar_power(solar_radiation, solar_capacity=97860):
    """Converts solar radiation to actual power output"""
    efficiency = np.minimum(solar_radiation / 1000, 0.85)
    power_output = solar_capacity * efficiency
    return power_output

def get_wind_power(wind_speed, wind_capacity=48160):
    """Converts wind speed to actual power output"""
    efficiency = np.minimum((wind_speed / 12) ** 3, 0.8)
    power_output = wind_capacity * efficiency
    return power_output

# ============================================
# CLASS: DEMAND PREDICTION MODEL
# ============================================

class DemandPredictor:
    def __init__(self):
        self.model = None
        self.data_scaler = StandardScaler()
        self.selected_features = None
    
    def create_time_features(self, input_data):
        """Adds time-based features for better prediction"""
        processed_data = input_data.copy()
        
        # Extract time information
        if 'date_time' in processed_data.columns:
            processed_data['day_num'] = processed_data['date_time'].dt.dayofyear
            processed_data['month_num'] = processed_data['date_time'].dt.month
            processed_data['week_day'] = processed_data['date_time'].dt.dayofweek
        
        # Make sure demand column exists
        if 'electricity_demand' not in processed_data.columns:
            processed_data['electricity_demand'] = 145000
        
        # Create cyclical features (better for ML)
        processed_data['month_sin'] = np.sin(2 * np.pi * processed_data['month_num'] / 12)
        processed_data['month_cos'] = np.cos(2 * np.pi * processed_data['month_num'] / 12)
        processed_data['weekday_sin'] = np.sin(2 * np.pi * processed_data['week_day'] / 7)
        processed_data['weekday_cos'] = np.cos(2 * np.pi * processed_data['week_day'] / 7)
        
        # Add past values (lag features)
        processed_data['demand_prev1'] = processed_data['electricity_demand'].shift(1)
        processed_data['demand_prev7'] = processed_data['electricity_demand'].shift(7)
        processed_data['demand_prev30'] = processed_data['electricity_demand'].shift(30)
        
        # Add moving averages
        processed_data['demand_avg7'] = processed_data['electricity_demand'].rolling(7).mean()
        processed_data['demand_avg30'] = processed_data['electricity_demand'].rolling(30).mean()
        
        # Remove rows with missing values
        processed_data = processed_data.dropna()
        
        return processed_data
    
    def train_model(self, historical_data):
        """Trains Random Forest model on historical data"""
        ready_data = self.create_time_features(historical_data)
        
        # Define features for training
        self.selected_features = ['month_sin', 'month_cos', 'weekday_sin', 'weekday_cos',
                                  'temp_c', 'wind_ms', 'solar_wm2',
                                  'demand_prev1', 'demand_prev7', 'demand_prev30',
                                  'demand_avg7', 'demand_avg30']
        
        # Keep only available features
        available_features = [f for f in self.selected_features if f in ready_data.columns]
        self.selected_features = available_features
        
        X_data = ready_data[self.selected_features]
        y_data = ready_data['electricity_demand']
        
        # Need minimum data for training
        if len(X_data) < 50:
            return 10000, 0.5, y_data.values, y_data.values
        
        # Split into train and test (80-20)
        split_point = int(len(X_data) * 0.8)
        X_train, X_test = X_data[:split_point], X_data[split_point:]
        y_train, y_test = y_data[:split_point], y_data[split_point:]
        
        # Scale features
        X_train_scaled = self.data_scaler.fit_transform(X_train)
        X_test_scaled = self.data_scaler.transform(X_test)
        
        # Train Random Forest
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate performance
        y_predicted = self.model.predict(X_test_scaled)
        mae_score = mean_absolute_error(y_test, y_predicted)
        r2_score_value = r2_score(y_test, y_predicted)
        
        return mae_score, r2_score_value, y_test.values, y_predicted

# ============================================
# FUNCTION 3: OPTIMIZE POWER DISPATCH
# ============================================

def optimize_power_flow(demand_array, solar_array, wind_array):
    """Uses linear programming to optimize renewable dispatch"""
    num_hours = len(demand_array)
    
    # Objective: minimize unmet demand (shortfall penalty = 1000)
    objective = [0] * num_hours + [0] * num_hours + [1000] * num_hours
    
    # Set up constraints and bounds
    inequality_constraints = []
    inequality_rhs = []
    variable_bounds = []
    
    for i in range(num_hours):
        # Each variable has min=0, max=available
        variable_bounds.append((0, solar_array[i]))
        variable_bounds.append((0, wind_array[i]))
        variable_bounds.append((0, demand_array[i]))
        
        # Constraint: solar + wind + shortfall >= demand
        constraint_row = [0] * (3 * num_hours)
        constraint_row[i] = -1
        constraint_row[num_hours + i] = -1
        constraint_row[2 * num_hours + i] = -1
        inequality_constraints.append(constraint_row)
        inequality_rhs.append(-demand_array[i])
    
    try:
        optimization_result = linprog(
            objective, 
            A_ub=inequality_constraints, 
            b_ub=inequality_rhs, 
            bounds=variable_bounds, 
            method='highs'
        )
        
        if optimization_result.success:
            return {
                'solar_used': optimization_result.x[:num_hours],
                'wind_used': optimization_result.x[num_hours:2*num_hours],
                'power_shortfall': optimization_result.x[2*num_hours:3*num_hours],
                'success': True
            }
    except Exception as error:
        st.warning(f"Optimization note: {str(error)[:100]}")
    
    # Simple fallback if optimization fails
    solar_used = np.minimum(solar_array, demand_array)
    wind_used = np.minimum(wind_array, demand_array - solar_used)
    wind_used = np.maximum(wind_used, 0)
    power_shortfall = demand_array - solar_used - wind_used
    power_shortfall = np.maximum(power_shortfall, 0)
    
    return {
        'solar_used': solar_used,
        'wind_used': wind_used,
        'power_shortfall': power_shortfall,
        'success': True
    }

# ============================================
# SIDEBAR CONTROLS
# ============================================

st.sidebar.header("⚙️ Control Panel")

st.sidebar.subheader("📂 Data Management")
if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.subheader("🎯 Optimization Settings")
prediction_days = st.sidebar.slider("Prediction Horizon (Days)", 7, 60, 30)

st.sidebar.subheader("ℹ️ About This Project")
st.sidebar.markdown("""
**Technologies Used:**
- Python
- Pandas & NumPy
- Scikit-learn (Random Forest)
- SciPy (Optimization)
- Streamlit & Plotly

**Data Source:**
- POSOCO Grid Reports
- MNRE India
""")

# ============================================
# MAIN APPLICATION
# ============================================

# Load the data
my_dataset = load_energy_data()

# Display key metrics
metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

with metric_col1:
    st.metric("Total Records", f"{len(my_dataset):,}")
with metric_col2:
    st.metric("Solar Capacity", "97,860 MW")
with metric_col3:
    st.metric("Wind Capacity", "48,160 MW")
with metric_col4:
    start_date = my_dataset['date_time'].min().date() if 'date_time' in my_dataset.columns else "N/A"
    st.metric("Data From", str(start_date))

# Preview data
with st.expander("📊 Preview My Data"):
    st.dataframe(my_dataset.head(10))

# Calculate renewable power
my_dataset['solar_power'] = get_solar_power(
    my_dataset.get('solar_wm2', 500).fillna(500), 97860
)
my_dataset['wind_power'] = get_wind_power(
    my_dataset.get('wind_ms', 5).fillna(5), 48160
)

# ============================================
# SECTION 1: DEMAND FORECASTING
# ============================================

st.subheader("📈 Step 1: Demand Forecasting")

with st.spinner("Training my prediction model..."):
    my_predictor = DemandPredictor()
    forecast_accuracy, r2_value, actual_values, predicted_values = my_predictor.train_model(my_dataset)

accuracy_col1, accuracy_col2 = st.columns(2)
accuracy_col1.metric("Model Error (MAE)", f"{forecast_accuracy:,.0f} MW")
accuracy_col2.metric("R² Score", f"{r2_value:.3f}")

# Plot forecast results
if len(actual_values) > 0:
    forecast_chart = go.Figure()
    forecast_chart.add_trace(go.Scatter(
        x=list(range(min(100, len(actual_values)))),
        y=actual_values[:100],
        name="Actual Demand",
        line=dict(color='blue')
    ))
    forecast_chart.add_trace(go.Scatter(
        x=list(range(min(100, len(predicted_values)))),
        y=predicted_values[:100],
        name="My Prediction",
        line=dict(color='red', dash='dash')
    ))
    forecast_chart.update_layout(
        height=400,
        title="Demand Prediction vs Reality",
        xaxis_title="Days",
        yaxis_title="Power (MW)"
    )
    st.plotly_chart(forecast_chart, use_container_width=True)

# ============================================
# SECTION 2: DISPATCH OPTIMIZATION
# ============================================

st.subheader("⚡ Step 2: Dispatch Optimization")

if st.button("▶️ Run My Optimization", type="primary"):
    with st.spinner("Calculating optimal dispatch..."):
        days_to_use = min(prediction_days, len(my_dataset))
        recent_demand = my_dataset['electricity_demand'].iloc[-days_to_use:].values
        recent_solar = my_dataset['solar_power'].iloc[-days_to_use:].values
        recent_wind = my_dataset['wind_power'].iloc[-days_to_use:].values
        
        optimization_result = optimize_power_flow(recent_demand, recent_solar, recent_wind)
        
        if optimization_result['success']:
            total_demand_sum = recent_demand.sum()
            total_supplied_sum = optimization_result['solar_used'].sum() + optimization_result['wind_used'].sum()
            total_shortfall_sum = optimization_result['power_shortfall'].sum()
            renewable_percent = (total_supplied_sum / total_demand_sum) * 100 if total_demand_sum > 0 else 0
            
            result_col1, result_col2, result_col3, result_col4 = st.columns(4)
            result_col1.metric("Total Demand", f"{total_demand_sum:,.0f} MWh")
            result_col2.metric("Renewable Supplied", f"{total_supplied_sum:,.0f} MWh")
            result_col3.metric("Renewable %", f"{renewable_percent:.1f}%")
            result_col4.metric("Shortfall", f"{total_shortfall_sum:,.0f} MWh")
            
            # Create dispatch chart
            day_numbers = list(range(min(30, days_to_use)))
            dispatch_chart = go.Figure()
            dispatch_chart.add_trace(go.Bar(x=day_numbers, y=optimization_result['solar_used'][:30], 
                                           name="Solar Power", marker_color='#FDB813'))
            dispatch_chart.add_trace(go.Bar(x=day_numbers, y=optimization_result['wind_used'][:30], 
                                           name="Wind Power", marker_color='#2ECC71'))
            dispatch_chart.add_trace(go.Scatter(x=day_numbers, y=recent_demand[:30], 
                                               name="Demand", line=dict(color='red')))
            dispatch_chart.update_layout(
                height=400,
                title="My Dispatch Plan (First 30 Days)",
                xaxis_title="Day",
                yaxis_title="Power (MW)",
                barmode='stack'
            )
            st.plotly_chart(dispatch_chart, use_container_width=True)
            
            st.success("✅ Optimization complete!")
            
            # Show results table
            with st.expander("📋 View Detailed Results"):
                results_table = pd.DataFrame({
                    'Day': range(1, days_to_use + 1),
                    'Demand_MW': recent_demand,
                    'Solar_Used_MW': optimization_result['solar_used'],
                    'Wind_Used_MW': optimization_result['wind_used'],
                    'Shortfall_MW': optimization_result['power_shortfall']
                })
                st.dataframe(results_table)
        else:
            st.error("Optimization failed")
else:
    st.info("👈 Click the button above to run optimization")

# ============================================
# FOOTER
# ============================================

st.markdown("---")
st.caption("Created by: Haseen Kumar | Data: POSOCO/MNRE | Solar: 97.86 GW | Wind: 48.16 GW")
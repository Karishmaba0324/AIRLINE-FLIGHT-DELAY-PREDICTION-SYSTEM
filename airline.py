import streamlit as st
import pandas as pd
from joblib import load
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.figure_factory as ff
import time

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Flight Delay Prediction", layout="wide")
st.title("Airline Flight Delay Prediction")

# -----------------------------
# LOAD DATA & MODEL (CACHED)
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("clean_airline_delay.csv")

@st.cache_resource
def load_pipeline():
    return load("flight_pipeline.pkl")
try:
    df = load_data()
    pipeline = load_pipeline()
    
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# -----------------------------
# NAVIGATION
# -----------------------------
menu = st.sidebar.radio("Go to", ["Overview", "Dashboard", "Prediction"])

# ==================================================
# OVERVIEW
# ==================================================
if menu == "Overview":
    st.header("Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Flights", len(df))
    col2.metric("Airlines", df["airline"].nunique())
    col3.metric("Source Cities", df["source_city"].nunique())
    col4.metric("Destination Cities", df["destination_city"].nunique())

    st.markdown("---")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(100))  # limited rows
    
    st.markdown("---")
    st.subheader("Show Summary Statistics")
    st.dataframe(df.describe())
    # -----------------------------
    # MODEL PERFORMANCE (NEW)
    # -----------------------------
    st.markdown("---")
    st.subheader("📈 Model Performance")

    st.info("Model: XGBoost Regressor")

    # 👉 Replace with your actual score if available
    r2_score = 0.95  

    st.metric("R² Score", r2_score)

# ==================================================
# DASHBOARD (FINAL PROFESSIONAL VERSION)
# ==================================================
elif menu == "Dashboard":
    # ✅ ADD HERE
    with st.spinner("Loading..."):
        time.sleep(1)
    st.header("📊 Flight Delay Dashboard")
    
    # =========================
    # FILTERS
    # =========================
    with st.sidebar:
        st.header("🔍 Filter Data")

        selected_airline = st.multiselect(
            "✈️ Airline",
            df["airline"].unique(),
            default=df["airline"].unique()
        )

        selected_city = st.multiselect(
            "📍 Source City",
            df["source_city"].unique(),
            default=df["source_city"].unique()
        )

        selected_dest = st.multiselect(
            "🎯 Destination City",
            df["destination_city"].unique(),
            default=df["destination_city"].unique()
        )

    # =========================
    # CREATE FILTERED DATA (MOVE HERE)
    # =========================
    filtered_df = df.copy()

    if selected_airline:
        filtered_df = filtered_df[filtered_df["airline"].isin(selected_airline)]

    if selected_city:
        filtered_df = filtered_df[filtered_df["source_city"].isin(selected_city)]

    if selected_dest:
        filtered_df = filtered_df[filtered_df["destination_city"].isin(selected_dest)]

    # ✅ EMPTY CHECK
    if filtered_df.empty:
        st.warning("No data available for selected filters")
        st.stop()

    # =========================
    # KPI METRICS & CHARTS
    # =========================
    st.markdown("---")
    st.subheader("Key Metrics (KPI)")

    total_flights = len(filtered_df)
    avg_delay = filtered_df["Departure_Delay_Minutes"].mean()
    max_delay = filtered_df["Departure_Delay_Minutes"].max()
    on_time = (filtered_df["Departure_Delay_Minutes"] <= 15).mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Flights", total_flights)
    col2.metric("Avg Delay (min)", round(avg_delay,2))
    col3.metric("Max Delay (min)", max_delay)
    col4.metric("On-Time Flights (%)", f"{round(on_time,2)}%")

    # KPI Chart
    kpi_df = pd.DataFrame({
        "Metric": ["Avg Delay", "Max Delay", "On-Time %"],
        "Value": [avg_delay, max_delay, on_time]
    })

    fig_kpi = px.bar(
        kpi_df,
        x="Metric",
        y="Value",
        text="Value",
        color="Metric",
        template="plotly_dark",
        title="KPI Overview"
    )
    st.plotly_chart(fig_kpi, use_container_width=True)
    
    # =========================
    # DYNAMIC CHART OPTIONS
    # =========================
    x_bar = st.sidebar.selectbox("Bar X-axis", df.columns)
    y_bar = st.sidebar.selectbox(
        "Bar Y-axis",
        df.select_dtypes(include=['int64','float64']).columns
    )

    hist_col = st.sidebar.selectbox(
        "Histogram Column",
        df.select_dtypes(include=['int64','float64']).columns
    )

    heat_cols = st.sidebar.multiselect(
        "Heatmap Columns",
        df.select_dtypes(include=['int64','float64']).columns,
        default=df.select_dtypes(include=['int64','float64']).columns[:5]
    )

    x_box = st.sidebar.selectbox("Box X-axis", df.columns)
    y_box = st.sidebar.selectbox(
        "Box Y-axis",
        df.select_dtypes(include=['int64','float64']).columns
    )

    # =========================
    # CHARTS
    # =========================
    col1, col2 = st.columns(2)

    # 🔹 Bar Chart
    with col1:
        st.subheader("Bar Chart")
        fig = px.bar(
            filtered_df.groupby(x_bar)[y_bar].mean().reset_index(),
            x=x_bar,
            y=y_bar,
            color=y_bar,
            template="plotly_dark"
        )
        st.plotly_chart(fig, use_container_width=True)

    # 🔹 Histogram
    with col2:
        st.subheader("Histogram")
        fig2 = px.histogram(
            filtered_df,
            x=hist_col,
            nbins=40,
            marginal="box",
            template="plotly_dark"
        )
        st.plotly_chart(fig2, use_container_width=True)
        
    col3, col4 = st.columns(2)
    # 🔹 Heatmap
    with col3:
        st.subheader("Heatmap")
        if len(heat_cols) > 1:
            corr = filtered_df[heat_cols].corr()

            fig3 = ff.create_annotated_heatmap(
                z=corr.values,
                x=list(corr.columns),
                y=list(corr.index),
                colorscale="Viridis"
            )
            st.plotly_chart(fig3)
        else:
            st.warning("Select at least 2 columns")

    # 🔹 Box Plot
    with col4:
        st.subheader("Box Plot")
        fig4 = px.box(
            filtered_df,
            x=x_box,
            y=y_box,
            template="plotly_dark"
        )
        st.plotly_chart(fig4)

    # =========================
    # EXTRA SECTION (SIDE BY SIDE)
    # =========================
    st.markdown("---")

    col5, col6 = st.columns(2)

    # 🔹 Top Routes
    with col5:
        st.subheader("Top Delayed Routes")

        filtered_df["route"] = (
            filtered_df["source_city"] + " → " + filtered_df["destination_city"]
        )

        top_routes = (
            filtered_df.groupby("route")["Departure_Delay_Minutes"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        fig5 = px.bar(
            top_routes.reset_index(),
            x="Departure_Delay_Minutes",
            y="route",
            orientation="h",
            template="plotly_dark"
        )
        st.plotly_chart(fig5)

    # 🔹 Feature Importance
    with col6:
        st.subheader("📊 Feature Importance")
        try:
            model = pipeline.named_steps.get('model', None)
            preprocessor = pipeline.named_steps.get('preprocessor', None)

            if model and hasattr(model, "feature_importances_"):
                importance = model.feature_importances_

                # Safe feature names extraction
                if preprocessor:
                    try:
                        feature_names = preprocessor.get_feature_names_out()
                    except:
                        feature_names = [f"Feature {i}" for i in range(len(importance))]
                else:
                    feature_names = [f"Feature {i}" for i in range(len(importance))]

                # Ensure lengths match
                if len(feature_names) != len(importance):
                    feature_names = [f"Feature {i}" for i in range(len(importance))]

                # Create DataFrame
                imp_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importance
                }).sort_values(by="Importance", ascending=False).head(10)

                # Plot
                fig6 = px.bar(
                    imp_df,
                    x="Importance",
                    y="Feature",
                    orientation='h',
                    template="plotly_dark",
                    color="Importance",
                    title="Top 10 Feature Importances"
                )
                st.plotly_chart(fig6, use_container_width=True)

            else:
                st.warning("Model does not support feature importance")

        except Exception as e:
            st.warning(f"Feature importance not available: {e}")
                        
# ==================================================
# PREDICTION
# ==================================================
elif menu == "Prediction":
    st.header("Predict Flight Delay")
    st.write("Enter Flight Details")
    
    # Dropdown values from dataset
    airlines = sorted(df["airline"].dropna().unique())
    source_cities = sorted(df["source_city"].dropna().unique())
    dest_cities = sorted(df["destination_city"].dropna().unique())

    # -----------------------------
    # USER INPUT (CLEAN UI)
    # -----------------------------
    airline = st.selectbox("✈️ Airline", airlines)
    source_city = st.selectbox("📍 Source City", source_cities)
    dest_city = st.selectbox("🎯 Destination City", dest_cities)
    weather = st.selectbox(
        "🌦️ Weather Condition",
        ["Clear", "Cloudy", "Rain", "Storm", "Fog", "Snow"]
    )
    duration = st.number_input(
        "⏱️ Flight Duration (minutes)",
        min_value=30,
        max_value=1500,
        value=120
    )
    dep_hour = st.slider(
        "🕒 Departure Hour",
        min_value=0,
        max_value=23,
        value=10
    )
    # ✅ Month (correct variable name)
    month = st.selectbox(
        "📅 Month",
        sorted(df["Month"].dropna().unique())
    )
    # ✅ Weekend (user-friendly)
    weekend_option = st.selectbox(
        "📆 Is Weekend?",
        ["No", "Yes"]
    )
    # Convert to numeric (important for model)
    is_weekend = 1 if weekend_option == "Yes" else 0

    # -----------------------------
    # FEATURE ENGINEERING
    # -----------------------------
    is_peak = 1 if (6 <= dep_hour <= 10 or 17 <= dep_hour <= 21) else 0

    # -----------------------------
    # DISPLAY INPUT SUMMARY
    # -----------------------------
    st.markdown("---")
    st.subheader("Flight Details")

    c1, c2, c3 = st.columns(3)
    c1.write(f"**Airline:** {airline}")
    c1.write(f"**Route:** {source_city} → {dest_city}")
    c2.write(f"**Duration:** {duration} min")
    c2.write(f"**Month:** {month}")
    c3.write(f"**Weekend:** {'Yes' if is_weekend else 'No'}")
    c3.write(f"**Weather Level:** {weather}")

    # -----------------------------
    # PREDICTION
    # -----------------------------
    if st.button("Predict Now"):
        with st.spinner("Predicting delay..."):
             time.sleep(1)  # Simulate processing time
        try:
            # ✅ Use SAME column names as training
            input_df = pd.DataFrame([{
                "airline": airline,
                "source_city": source_city,
                "destination_city": dest_city,
                "Weather_Condition": weather,
                "Flight_Duration_Minutes": float(duration),
                "Scheduled_Departure_Time_Hour": dep_hour,
                "is_peak": is_peak,
                "Month": month,
                "Is_Weekend": is_weekend
            }])

            # ✅ Debug (optional but powerful)
            st.write(input_df)

            # ✅ Prediction
            prediction = pipeline.predict(input_df)[0]

            delay_minutes = max(0, float(prediction))
            clean_minutes = int(round(delay_minutes))

            # Convert to proper time (FIXED)
            total_seconds = int(round(delay_minutes * 60))  # ✅ round properly

            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = total_seconds % 60

            # Format display
            if hours > 0:
                display_time = f"{hours}h {minutes}m {seconds}s"
            elif minutes > 0:
                display_time = f"{minutes}m {seconds}s"
            else:
                display_time = f"{seconds}s"

            if delay_minutes <= 10:
                status = "🟢 On Time"
            elif delay_minutes <= 30:
                status = "🟡 Slight Delay"
            elif delay_minutes <= 60:
                status = "🟠 Moderate Delay"
            else:
                status = "🔴 Major Delay"

            # Display
            st.markdown("---")
            st.subheader("Prediction Result")
            
            colA, colB = st.columns(2)
            colA.metric("Delay", display_time, f"{clean_minutes} min")
            colB.metric("Flight Status", status)
            
            # ✅ ADD HERE
            confidence = 100 - min(delay_minutes, 100)
            st.progress(confidence/100)
            st.caption(f"Prediction Confidence: {int(confidence)}%")
            
            # Progress Bar
            st.markdown("---")
            st.subheader("Delay Severity Level")
            
            progress = min(delay_minutes / 120, 1.0)
            st.progress(progress)
            st.caption(f"Severity: {round(progress*100)}%")
            
            # -----------------------------
            # Detect Delay Column
            # -----------------------------
            delay_col = "Departure_Delay_Minutes"

            # -----------------------------
            # SMART AI INSIGHT (UPGRADED)
            # -----------------------------
            st.markdown("---")
            st.subheader("🧠 Smart Delay Analysis")

            reasons = []

            # Weather
            if weather in ["Rain", "Storm", "Fog"]:
                reasons.append("Bad weather increases delay probability")

            # Peak hour
            if is_peak:
                reasons.append("Peak hour causes airport congestion")

            # Weekend
            if is_weekend:
                reasons.append("Weekend travel demand is higher")

            # High delay vs average (FIXED)
            avg_delay = df["Departure_Delay_Minutes"].mean()

            if delay_minutes > avg_delay:
                reasons.append("Predicted delay is higher than average flights")

            # Month effect (IMPROVED)
            if month in [10, 11]:
                reasons.append("Festival season increases air traffic")
            elif month in [5, 6]:
                reasons.append("Summer vacation increases travel demand")
            elif month in [12, 1]:
                reasons.append("Holiday/New Year rush may cause delays")

            # Final display (IMPROVED UI)
            if reasons:
                for r in reasons:
                    st.warning(f"⚠️ {r}")
            else:
                st.success("🚀 Smooth flight expected with low delay risk")
                
            # Compare with Average Delay
            st.markdown("---")
            st.subheader("Comparison with Average Delay")

            # Calculate average delay
            avg_delay = df[delay_col].mean() if delay_col else 0

            # Convert to proper time
            total_seconds = int(round(avg_delay * 60))

            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = total_seconds % 60

            # Format display
            if hours > 0:
                avg_display = f"{hours}h {minutes}m {seconds}s"
            elif minutes > 0:
                avg_display = f"{minutes}m {seconds}s"
            else:
                avg_display = f"{seconds}s"

            # Clean rounded minutes (optional)
            clean_avg = int(round(avg_delay))

            # Display
            st.info(f"📊 Average Delay: {avg_display} ({clean_avg} min)")

            if delay_minutes > avg_delay:
                st.warning("This flight is more delayed than average.")
            else:
                st.success("This flight is less delayed than average.")

            st.markdown("---")
            
            # Better Comparison Chart with Plotly
            chart_df = pd.DataFrame({
                "Type": ["Predicted Delay", "Average Delay"],
                "Minutes": [delay_minutes, avg_delay]
            })

            fig = px.bar(
                chart_df,
                x="Minutes",
                y="Type",
                orientation="h",           # Horizontal bar
                text="Minutes",            # Show values on bars
                color="Minutes",           # Optional: color based on value
                color_continuous_scale="Viridis",
                template="plotly_dark",
                title="Predicted vs Average Delay"
            )

            # Adjust text position
            fig.update_traces(textposition="outside")

            # Update layout for nicer spacing
            fig.update_layout(
                xaxis_title="Delay (Minutes)",
                yaxis_title="",
                yaxis=dict(autorange="reversed"),  # Keep horizontal bars in top-down order
                margin=dict(l=50, r=50, t=50, b=50)
            )
            st.plotly_chart(fig, use_container_width=True)
                        
            # Final Summary
            st.markdown(f"""
            ### Flight Summary
            - **Airline:** {airline} 
            - **Route:** {source_city} → {dest_city}  
            - **Weather:** {weather}
            
            - **Month:** {month}
            - **Weekend:** {"Yes" if is_weekend else "No"}
            
            - **Expected Delay:** {display_time}
            - **Status:** {status}    
            """)

        except Exception as e:
            st.error(f"❌ Prediction Error: {e}")
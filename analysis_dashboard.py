import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from datetime import datetime
from PIL import Image
import zipfile
import io
import openai
import json
import os
from openai import OpenAI
#client = OpenAI(api_key=os.getenv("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"))
from openai import OpenAI
client = OpenAI(api_key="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")


def run_ai_analysis(df):
    try:
        # Reduce dataset for API efficiency
        sample = df.head(200).to_dict(orient="records")

        prompt = f"""
You are an AI expert analyzing a solar–EV hybrid energy monitoring dataset.

Provide a detailed but concise technical analysis including:
1. Key trends over time (solar, load, battery, grid, inverter flows).
2. Efficiency analysis (solar utilization, charging patterns, battery efficiency).
3. Detection of anomalies or unusual patterns (voltage dips, solar dropouts, load spikes).
4. Possible root causes for anomalies.
5. Recommendations for improving system performance and reliability.
6. Any actionable insights for the next 7 days of operation.

Dataset sample (first 200 rows):
{json.dumps(sample, indent=2)}
"""

        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a senior energy systems engineer specializing in solar EV analytics."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=1200
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ AI Analysis Error: {e}"


# ----------------- Page Setup -----------------
st.set_page_config(page_title="Solar Analysis Dashboard", layout="wide")

# ================== LOGIN SYSTEM ======================

USERS = {
    "admin": "admin",
    "user1": "abcd"
}

# Initialize session state
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

def login_page():
    st.markdown(
        """
        <style>
            .main {display: flex; justify-content: center; align-items: center; height: 100vh;}
            .login-card {
                background: #ffffff;
                padding: 40px 50px;
                width: 450px;
                border-radius: 40px;
                box-shadow: 0 5px 25px rgba(0,0,0,0.10);
                text-align: center;
            }
            .stButton>button {width: 100%; padding: 10px; border-radius: 10px; 
                background: #4a90e2; color: white; font-weight: bold; border: none;}
            .stButton>button:hover {background: #357ABD;}
            .login-card input {border-radius: 10px !important;}
        </style>
        """,
        unsafe_allow_html=True
    )

    # 👉 Force login page to be narrow (not wide)
    st.markdown("""
    <style>
        .block-container {
            max-width: 650px;
            padding-top: 5%;
        }
    </style>
    """, unsafe_allow_html=True)

    # Logo
    try:
        logo = Image.open("logo.jpg")
        st.image(logo, width=280)
    except:
        st.info("Upload 'logo.jpg' to show logo")

    st.markdown("### Login Username and Password Here!")

    username = st.text_input("Username", key="login_user")
    password = st.text_input("Password", type="password", key="login_pass")

    if st.button("Login"):
        if username in USERS and USERS[username] == password:
            st.session_state["authenticated"] = True
            st.session_state["username"] = username
            st.success("Login successful 🎉")
            st.rerun()
        else:
            st.error("Invalid username or password ❌")


    st.markdown("</div>", unsafe_allow_html=True)

# If not authenticated → show only login
if not st.session_state["authenticated"]:
    login_page()
    st.stop()

# ================== LOGOUT ======================
st.sidebar.markdown("### 🔓 Account")
if st.sidebar.button("Logout"):
    st.session_state["authenticated"] = False
    st.rerun()

# ----------------- Sidebar Navigation -----------------
st.sidebar.markdown("## 📂 Navigation")

pages = [
    "📋 Data Preview",
    "📈 Statistics & Correlation",
    "📆 Time-Series & Efficiency",
    "🚨 Anomalies",
    "🔮 Prediction & Reports",
    "📉 Data Charts",
    "Trend Analysis and Insights"
]

selected_page = st.sidebar.radio("Go to:", pages)
st.session_state["active_page"] = selected_page

# ----------------- Page Title -----------------
st.title("📊 Solar-based EV Charging Analysis Dashboard")
st.markdown(
    "Upload CSV/Excel files or a ZIP file containing them. Analyze trends, efficiency, anomalies, and generate reports."
)

# -------------------------------------------------
#                  FILE UPLOAD SECTION
# -------------------------------------------------
upload_type = st.radio("Upload type:", ["Single/Multiple Files", "ZIP File"])
dfs = []

if upload_type == "Single/Multiple Files":
    uploaded_files = st.file_uploader("📂 Upload CSV files", type=["csv"], accept_multiple_files=True)
    if uploaded_files:
        for f in uploaded_files:
            try:
                dfs.append(pd.read_csv(f))
            except UnicodeDecodeError:
                dfs.append(pd.read_csv(f, encoding="ISO-8859-1"))

elif upload_type == "ZIP File":
    zip_file = st.file_uploader("📂 Upload ZIP containing CSV files", type=["zip"])
    if zip_file:
        with zipfile.ZipFile(zip_file) as z:
            for filename in z.namelist():
                if filename.endswith(".csv"):
                    with z.open(filename) as f:
                        dfs.append(pd.read_csv(f))

if len(dfs) == 0:
    st.error("❌ No valid CSV files found.")
    st.stop()

df = pd.concat(dfs, ignore_index=True)
st.success(f"Total records combined: **{len(df)}**")

# ----------------- Preprocessing -----------------
if "Timestamp" not in df.columns:
    st.error("❌ Missing required column: Timestamp")
    st.stop()

df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp")

# ----------------- Date-Time Filter (Sidebar) -----------------
st.sidebar.subheader("📅 Date & ⏰ Time Filter")

min_dt = df["Timestamp"].min()
max_dt = df["Timestamp"].max()
now = max_dt

preset = st.sidebar.selectbox("Quick Select Range", ["Custom Range", "Today", "Last 24 Hours", "Last 7 Days"])

if preset == "Today":
    start_datetime = now.replace(hour=0, minute=0, second=0)
    end_datetime = now

elif preset == "Last 24 Hours":
    start_datetime = now - pd.Timedelta(hours=24)
    end_datetime = now

elif preset == "Last 7 Days":
    start_datetime = now - pd.Timedelta(days=7)
    end_datetime = now

else:
    start_date = st.sidebar.date_input("Start Date", min_dt.date())
    end_date = st.sidebar.date_input("End Date", max_dt.date())
    start_time = st.sidebar.time_input("Start Time", min_dt.time())
    end_time = st.sidebar.time_input("End Time", max_dt.time())
    start_datetime = datetime.combine(start_date, start_time)
    end_datetime = datetime.combine(end_date, end_time)

if start_datetime > end_datetime:
    st.sidebar.error("❌ Start DateTime must be earlier")
    st.stop()

df = df[(df["Timestamp"] >= start_datetime) & (df["Timestamp"] <= end_datetime)]

st.sidebar.success(f"⏳ Showing {len(df)} records")

if df.empty:
    st.error("❌ No data in selected range")
    st.stop()

# Pivot if possible
if "Label" in df.columns and "Value" in df.columns:
    df_pivot = df.pivot_table(index="Timestamp", columns="Label", values="Value", aggfunc="mean")
    df_pivot = df_pivot.reset_index()
else:
    df_pivot = df.copy()

numeric_cols = df_pivot.select_dtypes(include=np.number).columns.tolist()

# ---------------------------------------------------------------
#                     ⬇️ PAGE CONTENT SWITCHER ⬇️
# ---------------------------------------------------------------
page = st.session_state["active_page"]

# ============================================================
# ----------------- PAGE 1: DATA PREVIEW ---------------------
# ============================================================
if page == "📋 Data Preview":

    st.header("📋 Data Preview")

    # -----------------------------
    # Hide/Show Data Preview Table
    # -----------------------------
    show_preview = st.checkbox("Show Data Preview (Top 10 Rows)", value=False)

    if show_preview:
        st.dataframe(df_pivot.head(10))

    # -----------------------------
    # Hide/Show Full Filtered Table
    # -----------------------------
    show_full = st.checkbox("Show Full Filtered Data", value=False)

    if show_full:
        st.dataframe(df_pivot)

    # Download button always visible
    st.download_button(
        "⬇️ Download CSV",
        df_pivot.to_csv(index=False).encode("utf-8"),
        file_name="filtered_data.csv",
        mime="text/csv",
    )
    # ---------------------------------------------------
    # TIMESTAMP ANALYSIS (ONLY ON THIS PAGE)
    # ---------------------------------------------------
    # ----------------- TIMESTAMP HISTOGRAM -----------------
    st.subheader("📊 Timestamp Distribution (Data Density)")
    hist_df = df.copy()
    hist_df["Date"] = hist_df["Timestamp"].dt.date

    fig_hist = px.histogram(
        hist_df,
        x="Timestamp",
        nbins=50,
        title="Timestamp Distribution (Identify Missing or Dense Data Regions)"
    )
    fig_hist.update_layout(bargap=0.05)
    st.plotly_chart(fig_hist, use_container_width=True)


    # ============================================
    # 🔍 ADVANCED TIMESTAMP ANALYSIS (SIDE-BY-SIDE)
    # ============================================

    st.subheader("📊 Advanced Timestamp Analysis")

    col1, col2 = st.columns(2)

    # --------------------------------------------
    # LEFT COLUMN — Histogram per hour
    # --------------------------------------------
    with col1:
        st.markdown("### ⏰ Histogram per Hour of Day")
        df['Hour'] = df['Timestamp'].dt.hour

        fig_hour = px.histogram(
            df,
            x='Hour',
            nbins=24,
            title="Records per Hour",
            labels={'Hour': 'Hour of Day'}
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    # --------------------------------------------
    # RIGHT COLUMN — Timestamp distribution
    # --------------------------------------------
    with col2:
        st.markdown("### 📅 Original Timestamp Distribution")
        fig_hist = px.histogram(
            df,
            x="Timestamp",
            nbins=50,
            title="Timestamp Distribution"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ======================================================
    ##Data Count per Hour & Minutes Coverage

    st.markdown("### 📋 Data Count per Hour & Minutes Coverage")

        # Extract hour and minute
    df['Hour'] = df['Timestamp'].dt.hour
    df['Minute'] = df['Timestamp'].dt.minute

        # --- Count number of records per hour ---
    hourly_records = (
        df.groupby('Hour')
            .size()
            .reset_index(name='Number of Records')
    )

    # --- Count unique minutes per hour ---
    hourly_minutes = (
        df.groupby('Hour')['Minute']
            .nunique()
            .reset_index(name='Minutes Covered')
    )

        # Merge
    hourly_summary = pd.merge(hourly_records, hourly_minutes, on='Hour')

        # Compute missing minutes + missing percentage
    hourly_summary['Missing Minutes'] = 60 - hourly_summary['Minutes Covered']
    hourly_summary['Missing %'] = (hourly_summary['Missing Minutes'] / 60 * 100).round(2)

        # Rename columns
    hourly_summary = hourly_summary.rename(columns={
        'Hour': 'Hour of Day'
    })

        # Sort by hour
    hourly_summary = hourly_summary.sort_values('Hour of Day')

        # ---------------------------------------
        # 🎨 COLOR-CODING RULES
        # ---------------------------------------
    def highlight_row(row):
        missing = row['Missing %']

        if missing == 0:       # perfect data
            color = 'background-color: #d4f8d4'   # green
        elif missing <= 30:    # acceptable
            color = 'background-color: #fff3b0'   # yellow
        else:                  # poor data
            color = 'background-color: #f8d4d4'   # red

        return [color] * len(row)

    styled_table = hourly_summary.style.apply(highlight_row, axis=1)

    st.dataframe(styled_table, use_container_width=True)


    # --------------------------------------------
    # RIGHT: Missing Data Detector
    # --------------------------------------------

    st.markdown("### 🕒 Missing Data Summary")

    # --- Minute-level ---
    full_range_min = pd.date_range(df['Timestamp'].min(), df['Timestamp'].max(), freq='1min')
    missing_min_count = len(full_range_min.difference(df['Timestamp']))

    # --- Hour-level ---
    df['Hour'] = df['Timestamp'].dt.floor('H')
    full_range_hour = pd.date_range(df['Timestamp'].min(), df['Timestamp'].max(), freq='1H')
    missing_hour_count = len(full_range_hour.difference(df['Hour']))

    # Summary table
    summary = pd.DataFrame({
        "Category": ["Minutes Missing", "Hours Missing"],
        "Count": [missing_min_count, missing_hour_count]
    })

    # ✅ Fix: Ensure Count is integer
    summary["Count"] = summary["Count"].astype(int)

    # Color function
    def color_missing(val):
        if val > 1000:
            return "background-color: #ffcccc"   # red
        elif val > 0:
            return "background-color: #fff3cd"   # yellow
        return "background-color: #d4edda"        # green

    # Show colored summary table
    st.dataframe(summary.style.applymap(color_missing, subset=["Count"]), height=120)

    # ----------------------------------------
    # Missing hours visualization
    # ----------------------------------------
    st.markdown("### 📊 Missing Hours Visualization")

    missing_hours = full_range_hour.difference(df['Hour'])
    missing_hour_df = pd.DataFrame({"Missing_Hour": missing_hours})

    if len(missing_hour_df) > 0:
        chart_data = missing_hour_df['Missing_Hour'].dt.hour.value_counts().sort_index()
        st.bar_chart(chart_data)
    else:
        st.success("No missing hours detected!")

    # ----------------------------------------
    # Optional detailed viewer
    # ----------------------------------------
    with st.expander("Show detailed missing timestamps"):
        st.write("Missing Minutes", missing_min_count)
        st.write("Missing Hours", missing_hour_count)

        if missing_min_count > 0:
            st.dataframe(pd.DataFrame(full_range_min.difference(df['Timestamp']), columns=["Missing Minute"]))

        if missing_hour_count > 0:
            st.dataframe(pd.DataFrame(missing_hours, columns=["Missing Hour"]))

# ============================================================
# --------- PAGE 2: STATISTICS & CORRELATION -----------------
# ============================================================
elif page == "📈 Statistics & Correlation":
    st.header("📈 Statistics & Correlation")

    selected_vars = st.multiselect("Select variables:", numeric_cols)

    if len(selected_vars) >= 2:
        corr = df_pivot[selected_vars].corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap")
        st.plotly_chart(fig)
        st.dataframe(corr)

        # ----------------------------------------------
        # 🔍 AUTO INSIGHTS GENERATOR (No AI Required)
        # ----------------------------------------------
        st.subheader("Data Insights")

        insights = []
        high_threshold = 0.7
        medium_threshold = 0.5

        for col1 in selected_vars:
            for col2 in selected_vars:
                if col1 != col2:
                    value = corr.loc[col1, col2]

                    # High correlation (positive)
                    if value >= high_threshold:
                        insights.append(f"• **{col1}** and **{col2}** have a **strong positive correlation** ({value:.2f}). When **{col1}** increases, **{col2}** tends to increase.")

                    # High correlation (negative)
                    elif value <= -high_threshold:
                        insights.append(f"• **{col1}** and **{col2}** have a **strong negative correlation** ({value:.2f}). When **{col1}** goes up, **{col2}** goes down.")

                    # Medium correlation
                    elif abs(value) >= medium_threshold:
                        insights.append(f"• **{col1}** and **{col2}** show a **moderate relationship** ({value:.2f}). They may influence each other.")

        # Remove duplicates (col1-col2 == col2-col1)
        insights = list(dict.fromkeys(insights))

        if len(insights) == 0:
            st.info("No meaningful correlations detected between selected variables.")
        else:
            for text in insights:
                st.markdown(text)


# ============================================================
# --------- PAGE 3: TIME SERIES & EFFICIENCY -----------------
# ============================================================
elif page == "📆 Time-Series & Efficiency":
    st.header("📆 Time Series")

    if numeric_cols:
        var = st.selectbox("Select variable:", numeric_cols)
        st.plotly_chart(px.line(df_pivot, x="Timestamp", y=var))

    st.subheader("⚡ Efficiency Calculation")
    if len(numeric_cols) >= 2:
        solar_col = st.selectbox("Solar Input", numeric_cols)
        battery_col = st.selectbox("Battery Output", numeric_cols)
        df_pivot["Efficiency (%)"] = df_pivot[battery_col] / df_pivot[solar_col] * 100
        st.plotly_chart(px.line(df_pivot, x="Timestamp", y="Efficiency (%)"))

# ============================================================
# ----------------- PAGE 4: ANOMALIES ------------------------
# ============================================================
elif page == "🚨 Anomalies":
    st.header("🚨 Anomaly Detection")

    vars_selected = st.multiselect("Select variables:", numeric_cols)

    if vars_selected and st.button("Run Detection"):
        df_clean = df_pivot.dropna(subset=vars_selected)
        model = IsolationForest(contamination=0.02)
        model.fit(df_clean[vars_selected])
        df_clean["anomaly"] = model.predict(df_clean[vars_selected])

        st.plotly_chart(px.scatter(
            df_clean,
            x="Timestamp",
            y=vars_selected[0],
            color=df_clean["anomaly"].astype(str)
        ))

# ============================================================
# ----------------- PAGE 5: PREDICTION -----------------------
# ============================================================
elif page == "🔮 Prediction & Reports":
    st.header("🔮 Prediction & Reports (Smart Local Analysis)")

    if numeric_cols:
        target = st.selectbox("Select variable to analyze:", numeric_cols, key="prediction_target")

        # ----------------- 1. Descriptive Stats -----------------
        st.subheader("📊 Descriptive Statistics")
        stats = df_pivot[target].describe()
        st.write(stats)
        st.markdown(f"**Insight:** The {target} ranges from {stats['min']:.2f} to {stats['max']:.2f} with an average of {stats['mean']:.2f}.")

        # ----------------- 2. Trend Analysis -----------------
        st.subheader("📈 Trend Analysis")
        df_trend = df_pivot.dropna(subset=[target]).copy()
        df_trend['t'] = np.arange(len(df_trend))
        model = LinearRegression().fit(df_trend[['t']], df_trend[target])
        df_trend['Trend'] = model.predict(df_trend[['t']])
        st.line_chart(df_trend.set_index('Timestamp')[[target, 'Trend']])

        trend_slope = model.coef_[0]
        if trend_slope > 0:
            st.markdown(f"**Insight:** The {target} is generally increasing over time.")
        elif trend_slope < 0:
            st.markdown(f"**Insight:** The {target} is generally decreasing over time.")
        else:
            st.markdown(f"**Insight:** The {target} is stable over time.")

        # ----------------- 3. Forecast -----------------
        st.subheader("🔮 Forecast Next Values")
        future_steps = st.slider("Future steps (minutes):", 10, 200, 50, key="forecast_slider")
        future_t = np.arange(len(df_trend), len(df_trend) + future_steps)
        future_preds = model.predict(future_t.reshape(-1, 1))
        future_df = pd.DataFrame({
            "Timestamp": pd.date_range(df_trend["Timestamp"].iloc[-1], periods=future_steps+1, freq="min")[1:],
            "Forecast": future_preds
        })
        st.line_chart(pd.concat([
            df_trend.set_index("Timestamp")[[target, 'Trend']],
            future_df.set_index("Timestamp")
        ], axis=1))

        # ----------------- 4. Anomaly Detection -----------------
        st.subheader("🚨 Anomaly Detection")
        iso = IsolationForest(contamination=0.02, random_state=42)
        df_trend['anomaly'] = iso.fit_predict(df_trend[[target]])
        df_trend['anomaly_label'] = df_trend['anomaly'].apply(lambda x: 'Anomaly' if x==-1 else 'Normal')
        st.plotly_chart(px.scatter(
            df_trend,
            x='Timestamp',
            y=target,
            color='anomaly_label',
            title=f"Anomaly Detection for {target}"
        ))

        anomalies = df_trend[df_trend['anomaly_label']=='Anomaly']
        if not anomalies.empty:
            st.markdown(f"**Insight:** {len(anomalies)} anomalies detected at: {', '.join(map(str, anomalies['Timestamp'].values[:5]))} ...")
        else:
            st.markdown("**Insight:** No significant anomalies detected.")

        # ----------------- 5. Download Analysis -----------------

        st.subheader("💾 Download Full Analysis")

        # Merge trend + forecast for download
        download_df = df_trend[['Timestamp', target, 'Trend', 'anomaly_label']].copy()
        future_df_renamed = future_df.rename(columns={"Forecast": target})  # align column name
        download_df = pd.concat([download_df, future_df_renamed], ignore_index=True)

        st.download_button(
            "Download CSV with Forecast & Anomalies",
            download_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{target}_analysis.csv",
            mime="text/csv"
        )

# ============================================================
# ----------------- PAGE 6: DATA CHARTS ----------------------
# ============================================================
elif page == "📉 Data Charts":
    st.header("📉 Multi-Variable Charts")

    selected = st.multiselect("Select variables:", numeric_cols)
    chart_type = st.radio("Chart type:", ["Line", "Area", "Scatter"])

    if selected:
        melt = df_pivot[["Timestamp"] + selected].melt(id_vars="Timestamp", var_name="Var")
        if chart_type == "Line":
            fig = px.line(melt, x="Timestamp", y="value", color="Var")
        elif chart_type == "Area":
            fig = px.area(melt, x="Timestamp", y="value", color="Var")
        else:
            fig = px.scatter(melt, x="Timestamp", y="value", color="Var")

        st.plotly_chart(fig)


# ============================================================
# --------- PAGE: TREND ANALYSIS & INSIGHTS ------------------
# ============================================================
elif page == "Trend Analysis and Insights":

    st.header("📉 Trend Analysis & Insights")

    st.markdown("""
    This section automatically detects trends using **linear regression** and 
    highlights whether each parameter is **increasing**, **decreasing**, or **stable**.
    """)

    # Make sure numeric columns exist
    if len(numeric_cols) == 0:
        st.error("No numeric columns available for trend analysis.")
        st.stop()

    # Select variable to analyze
    target = st.selectbox("Select variable for trend analysis:", numeric_cols)

    df_trend = df_pivot[["Timestamp", target]].dropna()

    # Convert timestamp into numeric form
    df_trend["ts_num"] = df_trend["Timestamp"].astype(np.int64) // 10**9

    # Linear regression
    model = LinearRegression()
    model.fit(df_trend[["ts_num"]], df_trend[target])

    slope = model.coef_[0]
    intercept = model.intercept_

    # Forecast next 24 hours (optional)
    future_seconds = df_trend["ts_num"].max() + 24 * 3600
    forecast_value = model.predict([[future_seconds]])[0]

    # Create trend line
    df_trend["Trend"] = model.predict(df_trend[["ts_num"]])

    # Trend interpretation
    if slope > 0:
        trend_text = f"📈 **Increasing trend** detected (slope = {slope:.4f})"
    elif slope < 0:
        trend_text = f"📉 **Decreasing trend** detected (slope = {slope:.4f})"
    else:
        trend_text = "➖ **Stable / No significant trend** detected"

    st.info(trend_text)

    # Plot
    fig = px.line(df_trend, x="Timestamp", y=[target, "Trend"],
                  title=f"Trend Analysis for {target}",
                  labels={"value": "Value", "Timestamp": "Time"})

    st.plotly_chart(fig, use_container_width=True)

    # Forecast box
    st.success(f"🔮 **Forecast for next 24 hours:** {forecast_value:.2f} {target}")


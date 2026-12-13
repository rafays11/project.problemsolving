import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Global GDP Growth Predictor",
    page_icon="🌍",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# Load data and trained models
@st.cache_data
def load_data():
    return pd.read_csv(BASE / "country_year.csv")

@st.cache_resource
def load_models():
    return joblib.load(BASE / "models.joblib")

df = load_data()
bundle = load_models()

models = bundle["models"]
features = list(bundle["features"])
model_name = bundle["model_name"]

# Dashboard heading
st.title("Global GDP Growth Predictor")

st.markdown(
    "Predict next-year GDP growth using "
    "six macroeconomic indicators and machine learning."
)

st.divider()

# Dataset overview
c1, c2, c3, c4 = st.columns(4)

c1.metric("Economies", df["Country Code"].nunique())
c2.metric("Observations", len(df))
c3.metric("Economic Features", len(features))
c4.metric("Selected Model", model_name)

# Sidebar
st.sidebar.header("Forecast Settings")

countries = sorted(df["Country Name"].dropna().unique())

country = st.sidebar.selectbox(
    "Select Country",
    countries,
    index=countries.index("Pakistan")
    if "Pakistan" in countries else 0
)

years = sorted(models.keys())

year = st.sidebar.selectbox(
    "Select Input Year",
    years,
    index=years.index(2023)
    if 2023 in years else 0
)

target_year = year + 1

st.sidebar.info(
    f"Input Year: {year}\n\n"
    f"Forecast Year: {target_year}"
)

# Select country-year observation
selected = df[
    (df["Country Name"] == country) &
    (df["Year"] == year)
]

st.header(f"{country}: GDP Growth Forecast")

if selected.empty:
    st.warning("No data available for this country and year.")

else:
    X = selected[features].apply(
        pd.to_numeric, errors="coerce"
    )

    available = int(X.notna().sum(axis=1).iloc[0])

    st.progress(available / len(features))
    st.caption(
        f"{available} out of {len(features)} "
        "economic indicators available"
    )

    # Check prediction eligibility
    baseline_available = (
        X[["Exports", "GCF_Growth"]]
        .notna().sum(axis=1).iloc[0]
    )

    if available < 4 or baseline_available < 1:

        st.warning(
            "Insufficient economic data for a "
            "reliable prediction."
        )

    else:

        model = models[year]
        prediction = float(model.predict(X)[0])

        actual = selected["GDP_Next"].iloc[0]
        current = selected["GDP_Growth"].iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            f"GDP Growth ({year})",
            f"{current:.2f}%"
            if pd.notna(current) else "Unavailable"
        )

        col2.metric(
            f"Predicted GDP Growth ({target_year})",
            f"{prediction:.2f}%"
        )

        col3.metric(
            f"Actual GDP Growth ({target_year})",
            f"{actual:.2f}%"
            if pd.notna(actual) else "Unavailable"
        )

        if pd.notna(actual):
            error = abs(actual - prediction)

            st.info(
                f"Absolute prediction error: "
                f"{error:.2f} percentage points"
            )

        if available < len(features):
            st.caption(
                "Missing predictors are handled "
                "by the trained model's imputation pipeline."
            )

        if year < 2023:
            st.caption(
                "Historical simulation using earlier "
                "training observations. Model selection "
                "was performed retrospectively."
            )

    # Display economic indicators
    st.divider()
    st.subheader(f"Economic Indicators — {year}")

    labels = {
        "Exports": "Exports (% of GDP)",
        "Imports": "Imports (% of GDP)",
        "GCF_Growth": "Investment Growth (%)",
        "FDI": "FDI (% of GDP)",
        "Inflation": "Inflation (%)",
        "Unemployment": "Unemployment (%)"
    }

    cols = st.columns(3)

    for i, feature in enumerate(features):

        value = selected[feature].iloc[0]

        cols[i % 3].metric(
            labels.get(feature, feature),
            f"{value:.2f}%"
            if pd.notna(value) else "Missing"
        )

# Historical GDP growth
st.divider()
st.subheader("Historical GDP Growth")

history = df[
    df["Country Name"] == country
][["Year", "GDP_Growth"]].sort_values("Year")

st.line_chart(
    history.set_index("Year")["GDP_Growth"]
)

# Model evaluation
st.divider()
st.subheader("Machine Learning Performance")

m1, m2, m3 = st.columns(3)

m1.metric("Test MAE", "2.3584")
m2.metric("Test RMSE", "3.8764")
m3.metric("Test R²", "0.0082")

st.caption(
    "Evaluation results are based on the 2024 "
    "held-out test sample."
)

st.warning(
    "GDP growth is difficult to forecast. "
    "The selected model has limited predictive power, "
    "and its estimates should be interpreted cautiously."
)

st.divider()

st.caption(
    "Data Source: World Bank — "
    "World Development Indicators | 2016–2025"
)

st.caption(
    "Problem Solving with Data Science — "
    "Academic Research Project"
)
# Research Analytics

st.divider()
st.header("Research Analytics")

tab1, tab2, tab3, tab4 = st.tabs([
    "Model Comparison",
    "Feature Importance",
    "Actual vs Predicted",
    "Rolling Evaluation"
])

with tab1:
    st.subheader("Machine Learning Model Comparison")

    results = pd.read_csv(BASE / "test_results.csv")

    st.dataframe(results, hide_index=True)

with tab2:
    st.subheader("Economic Feature Importance")

    importance = pd.read_csv(BASE / "feature_importance.csv")

    st.dataframe(importance, hide_index=True)

with tab3:
    st.subheader("Actual vs Predicted GDP Growth")

    predictions = pd.read_csv(BASE / "test_predictions.csv")

    st.dataframe(predictions, hide_index=True)

with tab4:
    st.subheader("Rolling Forecast Evaluation")

    rolling = pd.read_csv(BASE / "rolling_results.csv")

    st.dataframe(rolling, hide_index=True)

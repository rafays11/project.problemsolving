import streamlit as st
import pandas as pd
import joblib
import altair as alt
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Global GDP Growth Predictor",
    page_icon="🌍",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# ==========================================
# DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F5F7FA;
    color: #172B4D;
}

[data-testid="stSidebar"] {
    background-color: #E8EEF6;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #DCE3ED;
    border-radius: 10px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    font-size: 27px;
    color: #17365D;
}

h1, h2, h3 {
    color: #17365D;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
}

.stDownloadButton button {
    background-color: #17365D;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA AND MODELS
# ==========================================

@st.cache_data
def load_csv(filename):
    return pd.read_csv(BASE / filename)


@st.cache_resource
def load_models():
    return joblib.load(BASE / "models.joblib")


df = load_csv("country_year.csv")
bundle = load_models()

models = bundle["models"]
features = list(bundle["features"])
model_name = bundle["model_name"]

test_results = load_csv("test_results.csv")
validation_results = load_csv("validation_results.csv")
importance = load_csv("feature_importance.csv")
predictions = load_csv("test_predictions.csv")
rolling = load_csv("rolling_results.csv")
improvement = load_csv("feature_improvement.csv")
overfitting = load_csv("overfitting_results.csv")

labels = {
    "Exports": "Exports (% of GDP)",
    "Imports": "Imports (% of GDP)",
    "GCF_Growth": "Investment Growth (%)",
    "FDI": "FDI (% of GDP)",
    "Inflation": "Inflation (%)",
    "Unemployment": "Unemployment (%)"
}

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_value(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def prepare_input(data):

    return data[features].apply(
        pd.to_numeric,
        errors="coerce"
    )


def eligible(X):

    if X.empty:
        return False

    available = X.notna().sum(axis=1).iloc[0]

    baseline = X[
        ["Exports", "GCF_Growth"]
    ].notna().sum(axis=1).iloc[0]

    return available >= 4 and baseline >= 1


def forecast(country_name, input_year):

    row = df[
        (df["Country Name"] == country_name) &
        (df["Year"] == input_year)
    ]

    if row.empty:
        return None

    X = prepare_input(row)

    if not eligible(X):
        return None

    return float(models[input_year].predict(X)[0])


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("GDP Forecasting")

st.sidebar.caption(
    "Problem Solving with Data Science"
)

st.sidebar.divider()

countries = sorted(
    df["Country Name"].dropna().unique()
)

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

st.sidebar.divider()

st.sidebar.markdown(
    f"**Selected Model:** {model_name}"
)

st.sidebar.markdown(
    "**Data Source:** World Bank WDI"
)

st.sidebar.markdown(
    "**Period:** 2016–2025"
)

# ==========================================
# MAIN HEADING
# ==========================================

st.title("Global GDP Growth Predictor")

st.markdown(
    "An interactive machine learning dashboard "
    "for forecasting next-year GDP growth "
    "using macroeconomic indicators."
)

st.caption(
    "Academic Research Project | "
    "Problem Solving with Data Science"
)

st.divider()

c1, c2, c3 = st.columns(3)

c1.metric(
    "Economies",
    df["Country Code"].nunique()
)

c2.metric(
    "Country-Year Observations",
    f"{len(df):,}"
)

c3.metric(
    "Economic Predictors",
    len(features)
)

st.caption(
    f"Selected forecasting algorithm: {model_name}"
)

st.divider()

# ==========================================
# MAIN DASHBOARD TABS
# ==========================================

overview, comparison, scenario, analytics, data_tab, methodology = st.tabs([
    "GDP Forecast",
    "Country Comparison",
    "What-If Analysis",
    "Research Analytics",
    "Dataset",
    "Methodology"
])

selected = df[
    (df["Country Name"] == country) &
    (df["Year"] == year)
]

# ==========================================
# TAB 1: GDP FORECAST
# ==========================================

with overview:

    st.header(
        f"{country} — GDP Growth Forecast"
    )

    if selected.empty:

        st.warning(
            "No observations are available "
            "for this country and year."
        )

    else:

        X = prepare_input(selected)

        available = int(
            X.notna().sum(axis=1).iloc[0]
        )

        st.progress(
            available / len(features)
        )

        st.caption(
            f"{available} out of {len(features)} "
            "economic indicators available"
        )

        if eligible(X):

            prediction = float(
                models[year].predict(X)[0]
            )

            current = selected[
                "GDP_Growth"
            ].iloc[0]

            actual = selected[
                "GDP_Next"
            ].iloc[0]

            a, b, c = st.columns(3)

            a.metric(
                f"GDP Growth ({year})",
                format_value(current)
            )

            b.metric(
                f"Forecast ({target_year})",
                format_value(prediction)
            )

            c.metric(
                f"Actual ({target_year})",
                format_value(actual)
            )

            if pd.notna(actual):

                error = abs(actual - prediction)

                st.info(
                    f"Absolute prediction error: "
                    f"{error:.2f} percentage points"
                )

            else:

                st.info(
                    "Actual GDP growth for the "
                    "forecast year is unavailable "
                    "in the current dataset."
                )

            if available < len(features):

                st.caption(
                    "Missing predictors are handled "
                    "by the trained imputation pipeline."
                )

            if year < 2023:

                st.caption(
                    "Historical simulation using earlier "
                    "training observations. Model selection "
                    "was performed retrospectively."
                )

            forecast_table = pd.DataFrame([{
                "Country": country,
                "Input Year": year,
                "Forecast Year": target_year,
                "Predicted GDP Growth": prediction,
                "Actual GDP Growth": actual
            }])

            st.download_button(
                "Download Country Forecast",
                forecast_table.to_csv(index=False),
                file_name="country_forecast.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                "Insufficient economic indicators "
                "for prediction."
            )

        st.divider()

        st.subheader(
            f"Economic Indicators — {year}"
        )

        cols = st.columns(3)

        for i, feature in enumerate(features):

            value = selected[feature].iloc[0]

            cols[i % 3].metric(
                labels.get(feature, feature),
                format_value(value)
            )

    st.divider()

    st.subheader("Historical GDP Growth")

    history = df[
        df["Country Name"] == country
    ][["Year", "GDP_Growth"]].sort_values("Year")

    st.line_chart(
        history.set_index("Year")["GDP_Growth"],
        color="#17365D"
    )

    st.caption(
        "Annual GDP growth rate (%)"
    )

    st.warning(
        "The forecasting model has limited predictive "
        "power. Predictions should be interpreted "
        "as model estimates, not guaranteed outcomes."
    )

# ==========================================
# TAB 2: COUNTRY COMPARISON
# ==========================================

with comparison:

    st.header("Compare Economies")

    default_countries = [
        c for c in [
            "Pakistan",
            "India",
            "Bangladesh"
        ]
        if c in countries
    ]

    selected_countries = st.multiselect(
        "Choose Countries",
        countries,
        default=default_countries,
        max_selections=10
    )

    if selected_countries:

        compare_data = []

        for name in selected_countries:

            predicted_value = forecast(name, year)

            row = df[
                (df["Country Name"] == name) &
                (df["Year"] == year)
            ]

            actual_value = (
                row["GDP_Next"].iloc[0]
                if not row.empty
                else float("nan")
            )

            compare_data.append({
                "Country": name,
                "Predicted GDP Growth": predicted_value,
                "Actual GDP Growth": actual_value
            })

        comparison_df = pd.DataFrame(compare_data)

        st.subheader(
            f"GDP Growth Comparison — {target_year}"
        )

        st.dataframe(
            comparison_df.round(2),
            hide_index=True
        )

        plot_data = comparison_df.dropna(
            subset=["Predicted GDP Growth"]
        )

        if not plot_data.empty:

            st.bar_chart(
                plot_data.set_index("Country")[
                    [
                        "Predicted GDP Growth",
                        "Actual GDP Growth"
                    ]
                ],
                color=["#17365D", "#73A9AD"]
            )

        else:

            st.warning(
                "No eligible forecasts are available."
            )

        st.subheader("Historical Growth Comparison")

        country_history = df[
            df["Country Name"].isin(
                selected_countries
            )
        ]

        historical_comparison = (
            country_history.pivot_table(
                index="Year",
                columns="Country Name",
                values="GDP_Growth"
            )
        )

        st.line_chart(historical_comparison)

        st.download_button(
            "Download Country Comparison",
            comparison_df.to_csv(index=False),
            file_name="country_comparison.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Select countries to compare their forecasts."
        )

# ==========================================
# TAB 3: WHAT-IF ANALYSIS
# ==========================================

with scenario:

    st.header("Interactive What-If Analysis")

    st.markdown(
        f"Explore how changing economic indicators "
        f"could change the model's forecast for "
        f"**{country} in {target_year}**."
    )

    st.caption(
        "Changes are measured in percentage points."
    )

    if not selected.empty and eligible(
        prepare_input(selected)
    ):

        original_X = prepare_input(selected)

        original_prediction = float(
            models[year].predict(original_X)[0]
        )

        scenario_X = original_X.copy()

        with st.form("scenario_form"):

            cols = st.columns(2)

            for i, feature in enumerate(features):

                current_value = original_X[
                    feature
                ].iloc[0]

                with cols[i % 2]:

                    if pd.isna(current_value):

                        st.caption(
                            f"{labels.get(feature, feature)}: "
                            "Missing — retained for imputation"
                        )

                    else:

                        st.caption(
                            f"Current value: "
                            f"{current_value:.2f}%"
                        )

                        change = st.number_input(
                            f"Change in {labels.get(feature, feature)}",
                            min_value=-20.0,
                            max_value=20.0,
                            value=0.0,
                            step=0.5,
                            key=f"scenario_{country}_{year}_{feature}"
                        )

                        new_value = (
                            float(current_value) + change
                        )

                        scenario_X[feature] = new_value

            submitted = st.form_submit_button(
                "Run Scenario Analysis"
            )

        if submitted:

            invalid = False

            for feature in [
                "Exports",
                "Imports",
                "Unemployment"
            ]:

                value = scenario_X[feature].iloc[0]

                if pd.notna(value) and value < 0:

                    invalid = True

            unemployment = scenario_X[
                "Unemployment"
            ].iloc[0]

            if (
                pd.notna(unemployment)
                and unemployment > 100
            ):

                invalid = True

            if invalid:

                st.error(
                    "Enter economically valid values. "
                    "Exports, imports and unemployment "
                    "cannot be negative, and unemployment "
                    "cannot exceed 100%."
                )

            else:

                scenario_prediction = float(
                    models[year].predict(scenario_X)[0]
                )

                difference = (
                    scenario_prediction
                    - original_prediction
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Original Forecast",
                    format_value(original_prediction)
                )

                b.metric(
                    "Scenario Forecast",
                    format_value(scenario_prediction)
                )

                c.metric(
                    "Change in Forecast",
                    f"{difference:+.2f} pp"
                )

                scenario_table = pd.DataFrame({
                    "Feature": [
                        labels.get(f, f)
                        for f in features
                    ],
                    "Original Value": [
                        original_X[f].iloc[0]
                        for f in features
                    ],
                    "Scenario Value": [
                        scenario_X[f].iloc[0]
                        for f in features
                    ]
                })

                st.dataframe(
                    scenario_table.round(2),
                    hide_index=True
                )

                scenario_chart = pd.DataFrame({
                    "Scenario": [
                        "Original Forecast",
                        "Modified Forecast"
                    ],
                    "GDP Growth": [
                        original_prediction,
                        scenario_prediction
                    ]
                })

                st.bar_chart(
                    scenario_chart.set_index(
                        "Scenario"
                    ),
                    color="#17365D"
                )

        st.warning(
            "This is a predictive sensitivity exercise, "
            "not a causal policy simulation. Changes "
            "in a predictor do not establish its causal "
            "effect on GDP growth. Large changes may "
            "also produce unrealistic scenarios."
        )

    else:

        st.warning(
            "Choose a country and year with sufficient "
            "economic data to run scenario analysis."
        )

# ==========================================
# TAB 4: RESEARCH ANALYTICS
# ==========================================

with analytics:

    st.header("Machine Learning Results")

    best = test_results[
        (test_results["Model"] == "Random Forest") &
        (test_results["Feature Set"] == "6 Features")
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Test MAE",
        f"{best['MAE']:.4f}"
    )

    b.metric(
        "Test RMSE",
        f"{best['RMSE']:.4f}"
    )

    c.metric(
        "Test R²",
        f"{best['R2']:.4f}"
    )

    st.caption(
        "Held-out test year: 2024"
    )

    st.info(
        "Random Forest with six features was selected "
        "using validation RMSE. Its out-of-sample "
        "predictive power remains limited."
    )

    model_tab, importance_tab, prediction_tab, rolling_tab, feature_tab, overfit_tab = st.tabs([
        "Models",
        "Importance",
        "Predictions",
        "Rolling",
        "Feature Expansion",
        "Overfitting"
    ])

    # --------------------------------------
    # MODEL COMPARISON
    # --------------------------------------

    with model_tab:

        st.subheader("Model Performance Comparison")

        evaluation_type = st.radio(
            "Select Evaluation Sample",
            ["Validation", "Test"],
            horizontal=True
        )

        results = (
            validation_results.copy()
            if evaluation_type == "Validation"
            else test_results.copy()
        )

        results["Model Label"] = (
            results["Model"]
            + " — "
            + results["Feature Set"]
        )

        results = results.sort_values("RMSE")

        st.dataframe(
            results[
                [
                    "Model",
                    "Feature Set",
                    "MAE",
                    "RMSE",
                    "R2"
                ]
            ].round(4),
            hide_index=True
        )

        for metric in ["RMSE", "MAE", "R2"]:

            st.subheader(
                "R² Comparison"
                if metric == "R2"
                else f"{metric} Comparison"
            )

            chart = alt.Chart(results).mark_bar(
                color="#17365D"
            ).encode(
                x=alt.X(
                    f"{metric}:Q",
                    title=metric
                ),
                y=alt.Y(
                    "Model Label:N",
                    sort="-x",
                    title=None
                ),
                tooltip=[
                    "Model",
                    "Feature Set",
                    metric
                ]
            ).properties(height=280)

            st.altair_chart(
                chart,
                use_container_width=True
            )

        st.caption(
            "Lower MAE and RMSE indicate smaller "
            "forecasting errors. Higher R² is preferred."
        )

    # --------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------

    with importance_tab:

        st.subheader("Permutation Feature Importance")

        imp = importance.copy()

        imp["Economic Indicator"] = (
            imp["Feature"].map(labels)
            .fillna(imp["Feature"])
        )

        chart = alt.Chart(imp).mark_bar(
            color="#17365D"
        ).encode(
            x=alt.X(
                "Importance:Q",
                title="Permutation Importance"
            ),
            y=alt.Y(
                "Economic Indicator:N",
                sort="-x",
                title=None
            ),
            tooltip=[
                "Economic Indicator",
                "Importance"
            ]
        ).properties(height=300)

        st.altair_chart(
            chart,
            use_container_width=True
        )

        st.dataframe(
            imp.round(4),
            hide_index=True
        )

        st.info(
            "Imports ranked first in the saved "
            "permutation importance results, followed "
            "by exports and investment growth."
        )

        st.caption(
            "Feature importance measures predictive "
            "contribution, not causal relationships."
        )

    # --------------------------------------
    # ACTUAL VS PREDICTED
    # --------------------------------------

    with prediction_tab:

        st.subheader(
            "Actual vs Predicted GDP Growth — 2024"
        )

        pred = predictions.copy()

        pred["Residual"] = (
            pred["Actual_GDP_Growth"]
            - pred["Predicted_GDP_Growth"]
        )

        pred["Absolute_Error"] = (
            pred["Residual"].abs()
        )

        lower = float(min(
            pred["Actual_GDP_Growth"].min(),
            pred["Predicted_GDP_Growth"].min()
        ))

        upper = float(max(
            pred["Actual_GDP_Growth"].max(),
            pred["Predicted_GDP_Growth"].max()
        ))

        points = alt.Chart(
            pred
        ).mark_circle(
            size=65,
            color="#17365D",
            opacity=0.65
        ).encode(
            x=alt.X(
                "Actual_GDP_Growth:Q",
                title="Actual GDP Growth (%)",
                scale=alt.Scale(
                    domain=[lower, upper]
                )
            ),
            y=alt.Y(
                "Predicted_GDP_Growth:Q",
                title="Predicted GDP Growth (%)",
                scale=alt.Scale(
                    domain=[lower, upper]
                )
            ),
            tooltip=[
                "Country Name",
                "Actual_GDP_Growth",
                "Predicted_GDP_Growth",
                "Absolute_Error"
            ]
        )

        diagonal = pd.DataFrame({
            "Actual_GDP_Growth": [lower, upper],
            "Predicted_GDP_Growth": [lower, upper]
        })

        reference = alt.Chart(
            diagonal
        ).mark_line(
            color="#D97706",
            strokeDash=[5, 5]
        ).encode(
            x="Actual_GDP_Growth:Q",
            y="Predicted_GDP_Growth:Q"
        )

        st.altair_chart(
            (points + reference).properties(
                height=420
            ),
            use_container_width=True
        )

        st.caption(
            "Points near the diagonal reference line "
            "represent more accurate predictions."
        )

        st.subheader("Residual Distribution")

        residual_chart = alt.Chart(
            pred
        ).mark_bar(
            color="#3B729F"
        ).encode(
            x=alt.X(
                "Residual:Q",
                bin=alt.Bin(maxbins=25),
                title="Actual minus Predicted GDP Growth"
            ),
            y=alt.Y(
                "count():Q",
                title="Number of Economies"
            )
        ).properties(height=280)

        st.altair_chart(
            residual_chart,
            use_container_width=True
        )

        st.subheader("Country-Level Prediction Results")

        search_country = st.selectbox(
            "Filter Test Results",
            ["All Countries"] + sorted(
                pred["Country Name"].dropna().unique()
            )
        )

        filtered = (
            pred
            if search_country == "All Countries"
            else pred[
                pred["Country Name"]
                == search_country
            ]
        )

        st.dataframe(
            filtered.round(3),
            hide_index=True
        )

        st.download_button(
            "Download Test Predictions",
            filtered.to_csv(index=False),
            file_name="test_predictions.csv",
            mime="text/csv"
        )

    # --------------------------------------
    # ROLLING EVALUATION
    # --------------------------------------

    with rolling_tab:

        st.subheader(
            "Rolling Forecast Performance"
        )

        st.line_chart(
            rolling.set_index("Year")[
                ["RMSE", "MAE"]
            ],
            color=["#17365D", "#D97706"]
        )

        st.subheader("R² Across Forecast Years")

        st.line_chart(
            rolling.set_index("Year")["R2"],
            color="#17365D"
        )

        st.dataframe(
            rolling.round(4),
            hide_index=True
        )

        st.info(
            "Forecasting errors were higher during "
            "2020 and 2021. The pandemic and subsequent "
            "economic disruption may help explain "
            "these results."
        )

    # --------------------------------------
    # TWO VS SIX FEATURES
    # --------------------------------------

    with feature_tab:

        st.subheader(
            "Does Adding More Features Improve Prediction?"
        )

        st.bar_chart(
            improvement.set_index("Model")[
                ["2 Features", "6 Features"]
            ],
            color=["#A0AEC0", "#17365D"]
        )

        st.caption(
            "Comparison based on validation RMSE."
        )

        st.dataframe(
            improvement.round(4),
            hide_index=True
        )

        st.metric(
            "Random Forest RMSE Improvement",
            "6.81%"
        )

        st.info(
            "Adding four economic predictors improved "
            "Random Forest's validation RMSE, but "
            "did not improve every model."
        )

    # --------------------------------------
    # OVERFITTING ANALYSIS
    # --------------------------------------

    with overfit_tab:

        st.subheader(
            "Training vs Validation Performance"
        )

        st.bar_chart(
            overfitting.set_index("Model")[
                [
                    "Training RMSE",
                    "Validation RMSE"
                ]
            ],
            color=["#73A9AD", "#17365D"]
        )

        st.dataframe(
            overfitting.round(4),
            hide_index=True
        )

        st.warning(
            "XGBoost has the largest training-validation "
            "RMSE gap, suggesting possible overfitting. "
            "Changes in economic conditions across "
            "years may also contribute to this gap."
        )

# ==========================================
# TAB 5: DATASET
# ==========================================

with data_tab:

    st.header("Dataset Overview")

    st.markdown(
        "The dataset contains annual macroeconomic "
        "indicators obtained from the World Bank's "
        "World Development Indicators."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Economies",
        df["Country Code"].nunique()
    )

    b.metric(
        "Observations",
        f"{len(df):,}"
    )

    c.metric(
        "Time Period",
        "2016–2025"
    )

    # Missing values

    st.subheader("Missing Values Analysis")

    columns_to_check = features + ["GDP_Growth"]

    missing = pd.DataFrame({
        "Variable": columns_to_check,
        "Missing Values": [
            df[f].isna().sum()
            for f in columns_to_check
        ],
        "Missing Percentage": [
            df[f].isna().mean() * 100
            for f in columns_to_check
        ]
    })

    st.bar_chart(
        missing.set_index("Variable")[
            "Missing Percentage"
        ],
        color="#D97706"
    )

    st.dataframe(
        missing.round(2),
        hide_index=True
    )

    # Descriptive statistics

    st.subheader("Descriptive Statistics")

    st.dataframe(
        df[columns_to_check].describe().round(2)
    )

    # ======================================
    # CORRELATION MATRIX - FIXED
    # No matplotlib dependency required
    # ======================================

    st.subheader("Correlation Matrix")

    corr = df[columns_to_check].corr()

    st.dataframe(corr.round(3))

    # Correlation heatmap using Altair

    corr_long = (
        corr.rename_axis("Variable 1")
        .reset_index()
        .melt(
            id_vars="Variable 1",
            var_name="Variable 2",
            value_name="Correlation"
        )
    )

    heatmap = alt.Chart(
        corr_long
    ).mark_rect().encode(
        x=alt.X(
            "Variable 1:N",
            title=None
        ),
        y=alt.Y(
            "Variable 2:N",
            title=None
        ),
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(
                domain=[-1, 0, 1],
                range=[
                    "#B91C1C",
                    "#FFFFFF",
                    "#17365D"
                ]
            )
        ),
        tooltip=[
            "Variable 1",
            "Variable 2",
            alt.Tooltip(
                "Correlation:Q",
                format=".3f"
            )
        ]
    )

    heatmap_text = alt.Chart(
        corr_long
    ).mark_text(
        fontSize=11
    ).encode(
        x="Variable 1:N",
        y="Variable 2:N",
        text=alt.Text(
            "Correlation:Q",
            format=".2f"
        ),
        color=alt.condition(
            "abs(datum.Correlation) > 0.6",
            alt.value("white"),
            alt.value("#172B4D")
        )
    )

    st.altair_chart(
        (heatmap + heatmap_text).properties(
            height=400
        ),
        use_container_width=True
    )

    st.caption(
        "Correlation measures linear association, "
        "not causality. Each pair uses available observations."
    )

    # Explore dataset

    st.subheader("Explore Dataset")

    data_country = st.selectbox(
        "Filter Dataset by Country",
        ["All Countries"] + countries
    )

    data_view = (
        df
        if data_country == "All Countries"
        else df[
            df["Country Name"] == data_country
        ]
    )

    st.dataframe(
        data_view.round(3),
        hide_index=True
    )

    st.download_button(
        "Download Dataset",
        data_view.to_csv(index=False),
        file_name="GDP_dataset.csv",
        mime="text/csv"
    )

# ==========================================
# TAB 6: RESEARCH METHODOLOGY
# ==========================================

with methodology:

    st.header("Research Methodology")

    st.subheader("Research Objective")

    st.markdown("""
    This project examines whether machine learning
    models can forecast next-year GDP growth using
    macroeconomic indicators.

    It also evaluates whether expanding the feature
    set from two to six economic indicators improves
    forecasting performance.
    """)

    st.subheader("Economic Variables")

    variables = pd.DataFrame({
        "Variable": [
            "Exports",
            "Gross Capital Formation",
            "Foreign Direct Investment",
            "Imports",
            "Inflation",
            "Unemployment",
            "Next-Year GDP Growth"
        ],
        "Measurement": [
            "% of GDP",
            "Annual growth (%)",
            "% of GDP",
            "% of GDP",
            "Annual consumer price growth (%)",
            "% of labour force",
            "Annual GDP growth (%)"
        ],
        "Role": [
            "Predictor",
            "Predictor",
            "Predictor",
            "Predictor",
            "Predictor",
            "Predictor",
            "Target"
        ]
    })

    st.dataframe(
        variables,
        hide_index=True
    )

    st.subheader("Research Workflow")

    st.markdown("""
    1. Data collection from the World Bank.
    2. Data cleaning and panel data construction.
    3. Exploratory data analysis.
    4. Additional feature integration.
    5. Next-year target construction.
    6. Missing-data treatment.
    7. Chronological data splitting.
    8. Machine learning model training.
    9. Validation and testing.
    10. Interactive forecasting dashboard.
    """)

    st.subheader("Chronological Data Split")

    split_data = pd.DataFrame({
        "Sample": [
            "Training",
            "Validation",
            "Testing"
        ],
        "Target Years": [
            "2017–2022",
            "2023",
            "2024"
        ],
        "Observations": [
            1040,
            172,
            169
        ]
    })

    st.dataframe(
        split_data,
        hide_index=True
    )

    st.bar_chart(
        split_data.set_index("Sample")[
            "Observations"
        ],
        color="#17365D"
    )

    st.subheader("Missing Values Treatment")

    st.markdown("""
    - At least four of the six economic indicators
      must be available.
    - At least one original predictor must be available.
    - Remaining missing predictors are handled
      through median imputation.
    - Imputation is fitted using the respective
      training sample.
    """)

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - **Dummy Regressor:** Benchmark model.
    - **Linear Regression:** Linear prediction model.
    - **Random Forest:** Ensemble of decision trees.
    - **XGBoost:** Sequential boosted decision trees.
    """)

    st.subheader("Evaluation Metrics")

    st.markdown("""
    **MAE:** Average absolute prediction error.

    **RMSE:** Prediction error that gives greater
    weight to large errors.

    **R-squared:** Measures predictive performance
    relative to the evaluation sample mean.
    """)

    st.subheader("Key Research Findings")

    st.markdown("""
    - Random Forest with six predictors achieved
      the lowest validation RMSE.
    - Additional features improved Random Forest's
      validation RMSE by approximately 6.81%.
    - Imports ranked highest in the saved
      permutation feature importance results.
    - XGBoost showed the largest training-validation
      RMSE gap.
    - Forecasting errors were relatively high
      during the pandemic period.
    - Overall out-of-sample predictive power
      remains limited.
    """)

    st.subheader("Research Limitations")

    st.markdown("""
    - Missing macroeconomic observations.
    - Limited time coverage.
    - Difficulty predicting unexpected economic shocks.
    - Low out-of-sample R-squared.
    - Potential revisions in historical economic data.
    - Predictive relationships do not establish causality.
    - Historical simulations are not fully real-time forecasts.
    - What-if analysis does not estimate causal policy effects.
    """)

    st.subheader("Data Source")

    st.markdown(
        "[World Bank — World Development Indicators]"
        "(https://databank.worldbank.org/source/"
        "world-development-indicators)"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Global GDP Growth Predictor | "
    "Problem Solving with Data Science"
)

st.caption(
    "Academic Research Project | "
    "Information Technology University"
)

st.caption(
    "Designed for educational and research purposes."
)

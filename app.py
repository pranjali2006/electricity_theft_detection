
import streamlit as st
import pandas as pd
import numpy as np
import joblib


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="GridGuard AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #14213D;
}

.sub-title {
    color: #64748B;
    font-size: 15px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #14213D;
    margin-top: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_data = joblib.load("xgboost_theft_model.pkl")

    return model_data


try:

    model_data = load_model()

    model = model_data["model"]
    threshold = float(model_data["threshold"])
    features = list(model_data["features"])

except Exception as e:

    st.error("Unable to load the trained model.")
    st.write("Check the model file and its saved format.")
    st.exception(e)
    st.stop()


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.markdown("# ⚡ GRIDGUARD AI")

st.sidebar.caption("Electricity Theft Detection System")

st.sidebar.divider()

input_mode = st.sidebar.radio(
    "SELECT INPUT METHOD",
    ["CSV Upload", "Manual Entry"]
)

if input_mode == "CSV Upload":

    page = st.sidebar.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Predictions",
            "Dataset",
            "About Project"
        ]
    )

else:

    page = "Manual Entry"

st.sidebar.divider()

st.sidebar.markdown("### Model Information")

st.sidebar.success("XGBoost Model Loaded")

st.sidebar.write("Algorithm: XGBoost")
st.sidebar.write("Status: Active")
st.sidebar.write(f"Threshold: {threshold:.4f}")

st.sidebar.divider()

st.sidebar.caption("Machine Learning Project")


# ==========================================
# 5. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    'Electricity Theft Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Smart Meter Analytics | Consumer Risk Monitoring | XGBoost'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 6. MANUAL ENTRY
# ==========================================

if input_mode == "Manual Entry":

    st.markdown("## Manual Consumer Prediction")

    st.write(
        "Enter the engineered consumption features "
        "of an individual consumer."
    )

    st.info(
        "Enter values calculated using the same feature "
        "engineering process used during model training."
    )

    with st.form("manual_prediction_form"):

        consumer_id = st.text_input(
            "Consumer ID",
            value="CONSUMER_001"
        )

        st.markdown("### Consumption Features")

        manual_values = {}

        columns = st.columns(3)

        for i, feature in enumerate(features):

            with columns[i % 3]:

                manual_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.4f",
                    key=f"manual_{i}"
                )

        submitted = st.form_submit_button(
            "Predict Electricity Theft",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [manual_values],
            columns=features
        )

        probability = model.predict_proba(
            input_df
        )[0][1]

        prediction = int(probability >= threshold)

        st.divider()

        st.markdown("### Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Theft Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            if prediction == 1:

                st.error("Potential Theft")

            else:

                st.success("Normal Consumer")

        result = pd.DataFrame({

            "Consumer ID": [consumer_id],

            "Theft Probability (%)": [
                round(probability * 100, 2)
            ],

            "Prediction": [prediction],

            "Status": [
                "Potential Theft" if prediction == 1
                else "Normal"
            ]

        })

        st.dataframe(
            result,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction",
            result.to_csv(index=False),
            "manual_prediction.csv",
            "text/csv"
        )

        st.warning(
            "A potential theft prediction is an alert "
            "for further investigation, not proof of theft."
        )


# ==========================================
# 7. CSV UPLOAD
# ==========================================

elif input_mode == "CSV Upload":

    uploaded_file = st.file_uploader(
        "Upload Engineered Consumer Dataset",
        type=["csv"]
    )

    if uploaded_file is None:

        st.info(
            "Upload your engineered CSV dataset "
            "to start electricity theft analysis."
        )

        st.markdown("### How to use the application")

        col1, col2, col3 = st.columns(3)

        col1.markdown("### 01. Upload")
        col1.write("Upload your engineered consumer CSV.")

        col2.markdown("### 02. Analyze")
        col2.write("Get predictions from the trained XGBoost model.")

        col3.markdown("### 03. Download")
        col3.write("View and download prediction results.")

        st.stop()

    # ======================================
    # 8. READ AND VALIDATE DATA
    # ======================================

    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:

            st.error("The uploaded dataset is empty.")
            st.stop()

        missing_features = [
            col for col in features
            if col not in df.columns
        ]

        if missing_features:

            st.error(
                "Some required model features are missing:"
            )

            st.write(missing_features)

            st.stop()

        X_new = df[features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        X_new = X_new.replace(
            [np.inf, -np.inf],
            np.nan
        )

        if X_new.isnull().all().any():

            st.error(
                "At least one feature contains no valid numeric values."
            )

            st.stop()

        # ==================================
        # 9. PREDICTIONS
        # ==================================

        probabilities = model.predict_proba(
            X_new
        )[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        if "CONS_NO" in df.columns:

            consumer_ids = df["CONS_NO"]

        else:

            consumer_ids = range(1, len(df) + 1)

        results = pd.DataFrame({

            "Consumer ID": consumer_ids,

            "Theft Probability (%)": (
                probabilities * 100
            ).round(2),

            "Prediction": predictions

        })

        results["Status"] = results["Prediction"].map({

            0: "Normal",
            1: "Potential Theft"

        })

        # ==================================
        # 10. SUMMARY VALUES
        # ==================================

        total = len(results)

        normal = int((predictions == 0).sum())

        theft = int((predictions == 1).sum())

        theft_percentage = (theft / total) * 100

        # ==================================
        # 11. DASHBOARD
        # ==================================

        if page == "Dashboard":

            st.markdown(
                '<div class="section-title">'
                'Dashboard Overview'
                '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Consumer electricity theft analysis."
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Consumers",
                f"{total:,}"
            )

            c2.metric(
                "Normal Consumers",
                f"{normal:,}"
            )

            c3.metric(
                "Potential Theft",
                f"{theft:,}"
            )

            c4.metric(
                "Theft Alert Rate",
                f"{theft_percentage:.2f}%"
            )

            st.divider()

            left, right = st.columns(2)

            with left:

                st.markdown("### Consumer Classification")

                chart_data = pd.DataFrame({

                    "Consumers": [normal, theft]

                }, index=["Normal", "Potential Theft"])

                st.bar_chart(chart_data)

            with right:

                st.markdown(
                    "### Theft Probability Distribution"
                )

                counts, bin_edges = np.histogram(
                    probabilities * 100,
                    bins=10,
                    range=(0, 100)
                )

                labels = [
                    f"{int(bin_edges[i])}-{int(bin_edges[i+1])}%"
                    for i in range(len(counts))
                ]

                distribution = pd.DataFrame({

                    "Consumers": counts

                }, index=labels)

                st.bar_chart(distribution)

            st.divider()

            st.markdown("### Highest Risk Consumers")

            top_risk = results.sort_values(
                "Theft Probability (%)",
                ascending=False
            ).head(10)

            st.dataframe(
                top_risk,
                use_container_width=True,
                hide_index=True
            )

        # ==================================
        # 12. PREDICTIONS PAGE
        # ==================================

        elif page == "Predictions":

            st.markdown("## Consumer Predictions")

            search = st.text_input(
                "Search Consumer ID"
            )

            status_filter = st.selectbox(
                "Filter by Status",
                [
                    "All",
                    "Normal",
                    "Potential Theft"
                ]
            )

            filtered = results.copy()

            if search:

                filtered = filtered[
                    filtered["Consumer ID"].astype(str).str.contains(
                        search,
                        case=False,
                        na=False
                    )
                ]

            if status_filter != "All":

                filtered = filtered[
                    filtered["Status"] == status_filter
                ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

            st.write(
                f"Showing {len(filtered)} consumers."
            )

            st.download_button(
                "Download Filtered Results",
                filtered.to_csv(index=False),
                "filtered_predictions.csv",
                "text/csv"
            )

        # ==================================
        # 13. DATASET PAGE
        # ==================================

        elif page == "Dataset":

            st.markdown("## Dataset Information")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Rows",
                f"{df.shape[0]:,}"
            )

            c2.metric(
                "Columns",
                f"{df.shape[1]:,}"
            )

            c3.metric(
                "Missing Cells",
                f"{df.isnull().sum().sum():,}"
            )

            st.markdown("### Dataset Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            st.markdown("### Missing Values")

            missing = df.isnull().sum()

            missing = missing[missing > 0]

            if len(missing) > 0:

                st.dataframe(
                    missing.rename("Missing Values")
                )

            else:

                st.success("No missing values found.")

        # ==================================
        # 14. ABOUT PROJECT
        # ==================================

        elif page == "About Project":

            st.markdown("## About the Project")

            st.write(
                "Electricity Theft Detection is a Machine "
                "Learning project that analyzes consumer "
                "electricity consumption patterns to identify "
                "potential irregularities."
            )

            st.markdown("### Algorithm Used")

            st.write("XGBoost Classifier")

            st.markdown("### Model Evaluation")

            st.write("Accuracy: 77.69%")
            st.write("Precision: 21.79%")
            st.write("Recall: 62.83%")
            st.write("F1 Score: 32.30%")
            st.write("ROC-AUC: 79.29%")
            st.write("PR-AUC: 34.08%")

            st.caption(
                "These are the original test-set metrics "
                "at the default 0.5 threshold, not live "
                "metrics for the uploaded dataset."
            )

            st.markdown("### Dataset")

            st.write(
                "SGCC Electricity Theft Detection Dataset (China)."
            )

            st.warning(
                "Model predictions indicate potential theft "
                "and require further investigation."
            )

        # ==================================
        # 15. DOWNLOAD COMPLETE REPORT
        # ==================================

        st.divider()

        st.download_button(
            "Download Complete Prediction Report",
            results.to_csv(index=False),
            "electricity_theft_predictions.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(
            "An error occurred while processing the dataset."
        )

        st.exception(e)

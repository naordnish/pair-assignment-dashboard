import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------
# PAGE CONFIG & COLOUR PALETTE
# ------------------------------------------
st.set_page_config(
    page_title="10-Year CHD Risk Dashboard",
    page_icon="❤️",
    layout="wide"
)

# Consistent, purposeful colour palette: Red = CHD / High Risk, Neutral Grey = No CHD
COLOR_CHD = "#D9534F"
COLOR_NO_CHD = "#8C96A0"

# ------------------------------------------
# LOAD DATA (FROM TASK 2 & TASK 4 EXPORTS)
# ------------------------------------------
@st.cache_data
def load_data():
    desc = pd.read_csv("data/framingham_descriptive.csv")
    metrics = pd.read_csv("data/task4_metrics.csv")
    cm = pd.read_csv("data/task4_confusion_matrix.csv")
    drivers = pd.read_csv("data/task4_drivers.csv")
    return desc, metrics, cm, drivers

desc_df, metrics_df, cm_df, drivers_df = load_data()

# Map readable labels for charts and filters
desc_df["CHD_Label"] = desc_df["TenYearCHD"].map({0: "No CHD", 1: "CHD"})
desc_df["Smoker_Label"] = desc_df["currentSmoker"].map({0: "Non-Smoker", 1: "Smoker"})
desc_df["Sex_Label"] = desc_df["Sex"].str.title()

# ------------------------------------------
# HEADLINE TITLE (STATES MAIN FINDING)
# ------------------------------------------
st.title("10-Year CHD Risk Rises Sharply After Age 50, Driven by Age, Smoking, and Blood Pressure")
st.caption(
    "Stakeholder: State Public Health Officer | Framingham Heart Study (n = 4,240) | "
    "Use the sidebar filters to explore high-risk groups for clinic screening."
)

# ------------------------------------------
# SIDEBAR INTERACTIVE FILTERS
# ------------------------------------------
st.sidebar.header("Filter Population (Descriptive View)")

sex_options = sorted(desc_df["Sex_Label"].unique())
selected_sex = st.sidebar.multiselect("Sex", sex_options, default=sex_options)

age_order = ["30-39", "40-49", "50-59", "60-70"]
selected_ages = st.sidebar.multiselect("Age Group", age_order, default=age_order)

smoker_options = ["Non-Smoker", "Smoker"]
selected_smokers = st.sidebar.multiselect("Smoking Status", smoker_options, default=smoker_options)

filtered_df = desc_df[
    (desc_df["Sex_Label"].isin(selected_sex)) &
    (desc_df["age_group"].isin(selected_ages)) &
    (desc_df["Smoker_Label"].isin(selected_smokers))
]

# ------------------------------------------
# TWO-PAGE LAYOUT (DESCRIPTIVE & PREDICTIVE)
# ------------------------------------------
tab1, tab2 = st.tabs(["📊 Descriptive View", "🎯 Predictive View"])

# ==========================================
# PAGE 1: DESCRIPTIVE VIEW
# ==========================================
with tab1:
    if filtered_df.empty:
        st.warning("No patients match the selected filters. Please select at least one option in each filter.")
    else:
        # 4 KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        chd_rate = filtered_df["TenYearCHD"].mean() * 100
        hyp_rate = filtered_df["prevalentHyp"].mean() * 100
        avg_age = filtered_df["age"].mean()

        k1.metric("Patients in Selection", f"{len(filtered_df):,}")
        k2.metric("10-Year CHD Rate", f"{chd_rate:.1f}%")
        k3.metric("Hypertensive Share", f"{hyp_rate:.1f}%")
        k4.metric("Average Age", f"{avg_age:.1f} yrs")

        st.divider()

        # Row 1: Chart 1 (Bar Chart) & Chart 2 (Box Plot)
        c1, c2 = st.columns(2)

        with c1:
            age_summary = (
                filtered_df.groupby("age_group", observed=False)["TenYearCHD"]
                .mean()
                .mul(100)
                .reindex([a for a in age_order if a in filtered_df["age_group"].unique()])
                .reset_index()
            )
            fig_age = px.bar(
                age_summary,
                x="age_group",
                y="TenYearCHD",
                text=age_summary["TenYearCHD"].map(lambda v: f"{v:.1f}%"),
                title="10-Year CHD Rate Climbs Steadily Across Age Groups",
                labels={"age_group": "Age Group (Years)", "TenYearCHD": "CHD Rate (%)"},
                color_discrete_sequence=[COLOR_CHD]
            )
            fig_age.update_traces(textposition="outside")
            fig_age.update_yaxes(range=[0, max(age_summary["TenYearCHD"].max() * 1.2, 10)])
            st.plotly_chart(fig_age, use_container_width=True)

        with c2:
            fig_bp = px.box(
                filtered_df,
                x="CHD_Label",
                y="sysBP",
                color="CHD_Label",
                color_discrete_map={"No CHD": COLOR_NO_CHD, "CHD": COLOR_CHD},
                title="CHD Cases Show Higher Systolic Blood Pressure",
                labels={"CHD_Label": "10-Year Outcome", "sysBP": "Systolic BP (mmHg)"}
            )
            fig_bp.update_layout(showlegend=False)
            st.plotly_chart(fig_bp, use_container_width=True)

        # Row 2: Chart 3 (Grouped Bar Chart) & Chart 4 (Scatter Plot)
        c3, c4 = st.columns(2)

        with c3:
            sex_smoke = (
                filtered_df.groupby(["Sex_Label", "Smoker_Label"], as_index=False)["TenYearCHD"]
                .mean()
            )
            sex_smoke["CHD_Rate"] = sex_smoke["TenYearCHD"] * 100
            fig_group = px.bar(
                sex_smoke,
                x="Sex_Label",
                y="CHD_Rate",
                color="Smoker_Label",
                barmode="group",
                text=sex_smoke["CHD_Rate"].map(lambda v: f"{v:.1f}%"),
                title="Male Smokers Have the Highest 10-Year CHD Rate (20.3%)",
                labels={"Sex_Label": "Sex", "CHD_Rate": "CHD Rate (%)", "Smoker_Label": "Smoking Status"},
                color_discrete_map={"Non-Smoker": COLOR_NO_CHD, "Smoker": COLOR_CHD}
            )
            fig_group.update_traces(textposition="outside")
            fig_group.update_yaxes(range=[0, max(sex_smoke["CHD_Rate"].max() * 1.25, 10)])
            st.plotly_chart(fig_group, use_container_width=True)

        with c4:
            fig_scatter = px.scatter(
                filtered_df,
                x="age",
                y="sysBP",
                color="CHD_Label",
                opacity=0.6,
                color_discrete_map={"No CHD": COLOR_NO_CHD, "CHD": COLOR_CHD},
                title="Age vs. Systolic BP: CHD Cases Cluster in Upper-Right",
                labels={"age": "Age (Years)", "sysBP": "Systolic BP (mmHg)", "CHD_Label": "Outcome"}
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

# ==========================================
# PAGE 2: PREDICTIVE VIEW (TASK 4 RESULTS)
# ==========================================
with tab2:
    st.subheader("Screening Model: Balanced Logistic Regression (70/30 Stratified Test Set, n = 1,272)")

    lr_row = metrics_df[metrics_df["Model"] == "Logistic Regression (Balanced)"].iloc[0]
    base_row = metrics_df[metrics_df["Model"] == "Majority Baseline"].iloc[0]

    # Model KPI Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Positive-Class Recall (Headline KPI)", f"{lr_row['Recall']*100:.1f}%", f"+{(lr_row['Recall']-base_row['Recall'])*100:.1f}% vs baseline")
    m2.metric("F1-Score", f"{lr_row['F1']:.3f}", f"+{lr_row['F1']-base_row['F1']:.3f} vs baseline")
    m3.metric("Precision", f"{lr_row['Precision']*100:.1f}%")
    m4.metric("ROC-AUC", f"{lr_row['ROC_AUC']:.3f}")

    st.divider()

    p1, p2 = st.columns(2)

    with p1:
        # Confusion Matrix Heatmap
        z_vals = cm_df[["Pred_No_CHD", "Pred_CHD"]].values
        fig_cm = go.Figure(data=go.Heatmap(
            z=z_vals,
            x=["Predicted: No CHD", "Predicted: CHD"],
            y=["Actual: No CHD", "Actual: CHD"],
            text=z_vals,
            texttemplate="%{text}",
            textfont={"size": 18},
            colorscale="Blues",
            showscale=False
        ))
        fig_cm.update_layout(
            title="Test-Set Confusion Matrix (118 of 193 CHD Cases Caught)",
            yaxis_autorange="reversed"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with p2:
        # Key Drivers Horizontal Bar Chart
        drv_sorted = drivers_df.sort_values("Coefficient", ascending=True)
        fig_drv = px.bar(
            drv_sorted,
            x="Coefficient",
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={"Increases risk": COLOR_CHD, "Decreases risk": "#4A90E2"},
            title="Key Risk Drivers (Standardized Coefficients)",
            labels={"Coefficient": "Standardized Coefficient", "Feature": "Check-Up Indicator"}
        )
        fig_drv.add_vline(x=0, line_color="black", line_width=1)
        fig_drv.update_layout(showlegend=False)
        st.plotly_chart(fig_drv, use_container_width=True)

    st.info(
        "**Clinic Trade-Off:** The majority baseline reaches 84.8% accuracy by predicting 'No CHD' for everyone, "
        "catching 0% of true cases. Balanced logistic regression catches 61.1% of future CHD cases (118 of 193) "
        "and clears 728 low-risk people, at the cost of 351 false alarms (~3 in 4 flagged people). "
        "Use this model as a **screening aid** to prioritise follow-up checks, not as a clinical diagnosis."
    )

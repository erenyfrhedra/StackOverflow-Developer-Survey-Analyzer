import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from io import BytesIO
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Developer Survey Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Stack Overflow Developer Survey Analyzer")
st.caption("Explore, clean, analyze, visualize and preprocess your dataset.")

# ---------------- LOAD DATA ----------------
if "data" not in st.session_state:
    st.session_state.data = None

if "original_data" not in st.session_state:
    st.session_state.original_data = None

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

def load_file(file):
    if file.name.lower().endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin1")
    return pd.read_excel(file)

if uploaded_file is not None:
    file_key = (uploaded_file.name, uploaded_file.size)

    if st.session_state.get("loaded_file_key") != file_key:
        try:
            new_data = load_file(uploaded_file)

            st.session_state.data = new_data.copy()
            st.session_state.original_data = new_data.copy()
            st.session_state.loaded_file_key = file_key

            st.session_state.pop("preprocessed_data", None)

        except Exception as e:
            st.error(f"Could not read the file: {e}")

elif st.session_state.data is None:
    default_file = Path("cleaned_survey.xlsx")

    if default_file.exists():
        try:
            default_data = pd.read_excel(default_file)

            st.session_state.data = default_data.copy()
            st.session_state.original_data = default_data.copy()

        except Exception as e:
            st.error(f"Could not load the default dataset: {e}")

elif st.session_state.data is None:
    default_file = Path("cleaned_survey.xlsx")
    if default_file.exists():
        try:
            default_data = pd.read_excel(default_file)
            st.session_state.data = default_data.copy()
            st.session_state.original_data = default_data.copy()
        except Exception as e:
            st.error(f"Could not load the default dataset: {e}")

if st.session_state.data is None:
    st.info(
        "Upload a CSV or Excel file from the sidebar, "
        "or place cleaned_survey.xlsx in the same folder as app.py."
    )
    st.stop()

df = st.session_state.data

# ---------------- SIDEBAR NAVIGATION ----------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Dashboard",
        "Data Explorer",
        "Data Cleaning",
        "EDA",
        "Visualization",
        "Data Preprocessing",
        "Export & Download"
    ]
)

# ---------------- HELPER FUNCTIONS ----------------
def get_excel_file(data):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        data.to_excel(writer, index=False, sheet_name="Cleaned Data")
    return output.getvalue()

def get_missing_report(data):
    report = pd.DataFrame({
        "Data Type": data.dtypes.astype(str),
        "Missing Values": data.isnull().sum(),
        "Missing Percentage": (data.isnull().mean() * 100).round(2),
        "Unique Values": data.nunique()
    })
    return report

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.header("Dataset Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Data Types")
    type_report = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })
    st.dataframe(type_report, use_container_width=True)

    st.subheader("Missing Values")
    missing_report = get_missing_report(df)
    st.dataframe(missing_report, use_container_width=True)

    missing_columns = missing_report[
        missing_report["Missing Values"] > 0
    ].sort_values("Missing Values", ascending=False)

    if not missing_columns.empty:
        fig = px.bar(
            missing_columns,
            x=missing_columns.index,
            y="Missing Values",
            title="Missing Values by Column"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values found!")

# ---------------- DATA EXPLORER ----------------
elif page == "Data Explorer":

    st.header("Data Explorer")

    st.write(f"Dataset shape: **{df.shape[0]} rows × {df.shape[1]} columns**")

    selected_columns = st.multiselect(
        "Select columns to display",
        df.columns.tolist(),
        default=df.columns.tolist()
    )

    if selected_columns:
        st.dataframe(df[selected_columns], use_container_width=True)

    st.subheader("First Rows")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Last Rows")
    st.dataframe(df.tail(), use_container_width=True)

    st.subheader("Numerical Columns")
    st.write(numeric_cols if numeric_cols else "No numerical columns found.")

    st.subheader("Categorical Columns")
    st.write(
        categorical_cols if categorical_cols
        else "No categorical columns found."
    )

# ---------------- DATA CLEANING ----------------
elif page == "Data Cleaning":

    st.header("Data Cleaning")
    st.write("Choose your cleaning options, then click Apply Cleaning.")

    numeric_strategy = st.selectbox(
        "Missing numerical values strategy",
        ["Keep missing values", "Mean", "Median", "Drop rows"]
    )

    categorical_strategy = st.selectbox(
        "Missing categorical values strategy",
        ["Keep missing values", "Mode", "Fill with Not reported", "Drop rows"]
    )

    remove_duplicates = st.checkbox("Remove duplicate rows", value=True)

    st.subheader("Outlier Handling (IQR)")

    outlier_action = st.selectbox(
        "Choose an outlier action",
        ["Do nothing", "Remove outlier rows", "Cap outliers"]
    )

    outlier_columns = st.multiselect(
        "Select numerical columns for IQR",
        numeric_cols
    )

    if st.button("Apply Cleaning", type="primary"):

        cleaned = df.copy()

        # Numerical missing values
        if numeric_strategy == "Drop rows":
            cleaned = cleaned.dropna(subset=numeric_cols)

        elif numeric_strategy in ["Mean", "Median"]:
            for col in numeric_cols:
                if numeric_strategy == "Mean":
                    value = cleaned[col].mean()
                else:
                    value = cleaned[col].median()

                if pd.notna(value):
                    cleaned[col] = cleaned[col].fillna(value)

        # Categorical missing values
        if categorical_strategy == "Drop rows":
            cleaned = cleaned.dropna(subset=categorical_cols)

        elif categorical_strategy == "Mode":
            for col in categorical_cols:
                mode_values = cleaned[col].mode()
                if not mode_values.empty:
                    cleaned[col] = cleaned[col].fillna(mode_values[0])

        elif categorical_strategy == "Fill with Not reported":
            cleaned[categorical_cols] = cleaned[
                categorical_cols
            ].fillna("Not reported")

        # Duplicates
        if remove_duplicates:
            cleaned = cleaned.drop_duplicates()

        # IQR outliers
        for col in outlier_columns:
            if col not in cleaned.columns:
                continue

            q1 = cleaned[col].quantile(0.25)
            q3 = cleaned[col].quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            if outlier_action == "Remove outlier rows":
                cleaned = cleaned[
                    cleaned[col].between(lower, upper)
                ]

            elif outlier_action == "Cap outliers":
                cleaned[col] = cleaned[col].clip(lower, upper)

        st.session_state.data = cleaned.reset_index(drop=True)

        st.success("Cleaning completed successfully!")

        st.write("New dataset shape:", st.session_state.data.shape)
        st.write(
            "Remaining missing values:",
            int(st.session_state.data.isnull().sum().sum())
        )

        st.dataframe(st.session_state.data.head(), use_container_width=True)

# ---------------- EDA ----------------
elif page == "EDA":

    st.header("Exploratory Data Analysis")

    if numeric_cols:
        st.subheader("Numerical Descriptive Statistics")
        st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

        selected_num = st.selectbox(
            "Choose a numerical column for statistics",
            numeric_cols
        )

        series = df[selected_num].dropna()

        if not series.empty:
            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Mean", f"{series.mean():,.2f}")
            c2.metric("Median", f"{series.median():,.2f}")

            mode_values = series.mode()
            mode_value = mode_values.iloc[0] if not mode_values.empty else np.nan

            c3.metric("Mode", f"{mode_value:,.2f}")
            c4.metric("Standard Deviation", f"{series.std():,.2f}")

    if categorical_cols:
        st.subheader("Categorical Frequency Distribution")

        selected_cat = st.selectbox(
            "Choose a categorical column",
            categorical_cols
        )

        frequency = df[selected_cat].fillna("Missing").value_counts().head(15)

        frequency_df = frequency.reset_index()
        frequency_df.columns = [selected_cat, "Count"]

        st.dataframe(frequency_df, use_container_width=True)

        fig = px.bar(
            frequency_df,
            x=selected_cat,
            y="Count",
            title=f"Top Categories in {selected_cat}"
        )
        st.plotly_chart(fig, use_container_width=True)

    if len(numeric_cols) >= 2:
        st.subheader("Correlation Matrix")

        correlation = df[numeric_cols].corr()

        fig = px.imshow(
            correlation,
            text_auto=True,
            aspect="auto",
            title="Numerical Features Correlation"
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------- VISUALIZATION ----------------
elif page == "Visualization":

    st.header("Data Visualization")

    chart_type = st.selectbox(
        "Choose chart type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap"
        ]
    )

    if chart_type == "Histogram":

        if numeric_cols:
            column = st.selectbox("Select numerical column", numeric_cols)
            fig = px.histogram(df, x=column, title=f"Distribution of {column}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No numerical columns available.")

    elif chart_type in ["Bar Chart", "Pie Chart"]:

        available_cols = categorical_cols + numeric_cols

        if available_cols:
            column = st.selectbox("Select column", available_cols)
            counts = df[column].fillna("Missing").astype(str).value_counts().head(15)

            chart_df = counts.reset_index()
            chart_df.columns = [column, "Count"]

            if chart_type == "Bar Chart":
                fig = px.bar(chart_df, x=column, y="Count")
            else:
                fig = px.pie(chart_df, names=column, values="Count")

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No columns available.")

    elif chart_type == "Box Plot":

        if numeric_cols:
            column = st.selectbox("Select numerical column", numeric_cols)
            fig = px.box(df, y=column, title=f"Box Plot of {column}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No numerical columns available.")

    elif chart_type == "Scatter Plot":

        if len(numeric_cols) >= 2:
            x_col = st.selectbox("X-axis", numeric_cols)
            y_options = [c for c in numeric_cols if c != x_col]
            y_col = st.selectbox("Y-axis", y_options)

            fig = px.scatter(df, x=x_col, y=y_col)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("At least two numerical columns are required.")

    elif chart_type == "Line Chart":

        if numeric_cols:
            x_col = st.selectbox("X-axis", df.columns.tolist())
            y_col = st.selectbox("Y-axis", numeric_cols)

            fig = px.line(df, x=x_col, y=y_col)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No numerical columns available.")

    elif chart_type == "Correlation Heatmap":

        if len(numeric_cols) >= 2:
            fig = px.imshow(
                df[numeric_cols].corr(),
                text_auto=True,
                aspect="auto"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("At least two numerical columns are required.")

# ---------------- DATA PREPROCESSING ----------------
elif page == "Data Preprocessing":

    st.header("Data Preprocessing")

    st.write("Create an encoded and scaled copy of your current dataset.")

    preprocessing_df = df.copy()

    selected_numeric = st.multiselect(
        "Numerical columns to scale",
        numeric_cols
    )

    scaling_method = st.selectbox(
        "Scaling method",
        ["No Scaling", "StandardScaler", "MinMaxScaler"]
    )

    selected_categorical = st.multiselect(
        "Categorical columns to encode",
        categorical_cols
    )

    encoding_method = st.selectbox(
        "Encoding method",
        ["No Encoding", "Label Encoding", "One-Hot Encoding"]
    )

    if st.button("Run Preprocessing", type="primary"):

        # Fill missing numerical values before scaling
        for col in selected_numeric:
            preprocessing_df[col] = preprocessing_df[col].fillna(
                preprocessing_df[col].median()
            )

        # Scaling
        if selected_numeric and scaling_method == "StandardScaler":
            scaler = StandardScaler()
            preprocessing_df[selected_numeric] = scaler.fit_transform(
                preprocessing_df[selected_numeric]
            )

        elif selected_numeric and scaling_method == "MinMaxScaler":
            scaler = MinMaxScaler()
            preprocessing_df[selected_numeric] = scaler.fit_transform(
                preprocessing_df[selected_numeric]
            )

        # Encoding
        if encoding_method == "Label Encoding":
            for col in selected_categorical:
                preprocessing_df[col] = preprocessing_df[col].fillna(
                    "Missing"
                ).astype(str)

                encoder = LabelEncoder()
                preprocessing_df[col] = encoder.fit_transform(
                    preprocessing_df[col]
                )

        elif encoding_method == "One-Hot Encoding":
            for col in selected_categorical:
                preprocessing_df[col] = preprocessing_df[col].fillna(
                    "Missing"
                )

            preprocessing_df = pd.get_dummies(
                preprocessing_df,
                columns=selected_categorical,
                dtype=int
            )

        st.session_state.preprocessed_data = preprocessing_df

        st.success("Preprocessing completed!")
        st.write("Processed dataset shape:", preprocessing_df.shape)
        st.dataframe(preprocessing_df.head(), use_container_width=True)

    if "preprocessed_data" in st.session_state:
        st.subheader("Processed Data Preview")
        st.dataframe(
            st.session_state.preprocessed_data.head(),
            use_container_width=True
        )

# ---------------- EXPORT & DOWNLOAD ----------------
elif page == "Export & Download":

    st.header("Export & Download")

    st.subheader("Current Dataset")
    st.write(f"{df.shape[0]} rows × {df.shape[1]} columns")

    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="cleaned_survey.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Excel",
        data=get_excel_file(df),
        file_name="cleaned_survey.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.subheader("Data Quality Report")

    quality_report = get_missing_report(df)
    st.dataframe(quality_report, use_container_width=True)

    st.download_button(
        "Download Data Quality Report",
        data=quality_report.to_csv().encode("utf-8-sig"),
        file_name="data_quality_report.csv",
        mime="text/csv"
    )

    report_text = f"""
STACK OVERFLOW DEVELOPER SURVEY
DATA ANALYSIS REPORT

Dataset Rows: {df.shape[0]}
Dataset Columns: {df.shape[1]}
Duplicate Rows: {df.duplicated().sum()}
Total Missing Values: {df.isnull().sum().sum()}

NUMERICAL SUMMARY
{df.describe().to_string()}

DATA QUALITY REPORT
{quality_report.to_string()}
"""

    st.download_button(
        "Download Analysis Report",
        data=report_text,
        file_name="analysis_report.txt",
        mime="text/plain"
    )

st.sidebar.divider()
st.sidebar.caption("Stack Overflow Developer Survey Analyzer")
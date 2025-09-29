# app.py
# --------------------------------------------
# Page 1: Upload CSV -> clean -> flag anomalies -> SMOTE -> download input.csv
# --------------------------------------------
# requirements.txt (suggested):
#   streamlit
#   pandas
#   numpy
#   scikit-learn
#   imbalanced-learn

import sys
import io
import subprocess
import numpy as np
import pandas as pd
import streamlit as st

# ensure imbalanced-learn
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "imbalanced-learn", "-q"])
        from imblearn.over_sampling import SMOTE
    except Exception as e:
        st.error(f"Failed to install imbalanced-learn: {e}")
        st.stop()

st.set_page_config(page_title="Prepare & SMOTE → input.csv", layout="wide")
st.title("Prepare & SMOTE → input.csv")

with st.sidebar:
    st.header("Read Options")
    delimiter_choice = st.selectbox(
        "Delimiter",
        ["Auto (detect)", "Comma (,)", "Semicolon (;)", "Tab (\\t)", "Whitespace"]
    )
    has_header = st.checkbox("File has header row", value=False)

    st.header("Processing Options")
    threshold = st.number_input(
        "Flag if any value > +T or < -T",
        min_value=0.0, value=1.0, step=0.1
    )
    random_state = st.number_input("Random state", min_value=0, value=42, step=1)
    preview_rows = st.slider("Preview rows", 10, 500, 50, step=10)

uploaded = st.file_uploader("Upload your CSV file", type=["csv", "txt"])

def _pick_read_params(choice: str):
    if choice == "Comma (,)":
        return {"sep": ",", "delim_whitespace": False, "engine": "python"}
    if choice == "Semicolon (;)":
        return {"sep": ";", "delim_whitespace": False, "engine": "python"}
    if choice == "Tab (\\t)":
        return {"sep": "\t", "delim_whitespace": False, "engine": "python"}
    if choice == "Whitespace":
        return {"sep": None, "delim_whitespace": True, "engine": "python"}
    return {"sep": None, "delim_whitespace": False, "engine": "python"}  # Auto

def _to_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    obj_cols = df.columns[df.dtypes == "object"]
    for c in obj_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _fillna_by_row_mean(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(lambda row: row.fillna(row.mean()), axis=1)

def _flag_category(df_num: pd.DataFrame, T: float) -> pd.Series:
    return ((df_num.gt(T)) | (df_num.lt(-T))).any(axis=1).astype(int)

if uploaded is not None:
    # read
    params = _pick_read_params(delimiter_choice)
    header = 0 if has_header else None
    try:
        df = pd.read_csv(uploaded, header=header, **params)
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        st.stop()

    st.subheader("Raw Data (preview)")
    st.dataframe(df.head(preview_rows))

    # numeric & fill
    df = _to_numeric_df(df)
    df = _fillna_by_row_mean(df)

    # flag category
    features_for_flag = df.drop(columns=["category"], errors="ignore")
    features_for_flag = _to_numeric_df(features_for_flag)
    category = _flag_category(features_for_flag, threshold)

    df = df.drop(columns=["category"], errors="ignore")
    df["category"] = category

    # sorted preview
    st.subheader("Cleaned & Flagged (sorted by category desc)")
    st.dataframe(df.sort_values("category", ascending=False).head(preview_rows))

    # counts
    st.subheader("Category counts (0=normal, 1=anomaly)")
    counts = df["category"].value_counts().sort_index()
    st.dataframe(pd.DataFrame({"category": counts.index.astype(int), "count": counts.values}))
    try:
        st.bar_chart(counts)
    except Exception:
        pass

    # SMOTE
    st.subheader("SMOTE Resampling")
    X = df.drop(columns=["category"])
    y = df["category"]

    values, class_counts = np.unique(y, return_counts=True)
    if len(values) < 2 or class_counts.min() == 0:
        st.warning("SMOTE skipped: need at least two classes with samples.")
        X_res, y_res = X, y
    else:
        minority_count = class_counts.min()
        k_neighbors = max(1, min(5, int(minority_count) - 1))
        if k_neighbors < 1:
            st.warning("SMOTE skipped: not enough minority samples for k_neighbors.")
            X_res, y_res = X, y
        else:
            try:
                X_res, y_res = SMOTE(random_state=random_state, k_neighbors=k_neighbors).fit_resample(X, y)
            except Exception as e:
                st.warning(f"SMOTE skipped due to error: {e}")
                X_res, y_res = X, y

    st.write("Class distribution after SMOTE:")
    st.dataframe(pd.Series(y_res).value_counts().rename("count"))

    df_resampled = pd.concat([X_res, y_res.rename("category")], axis=1)
    try:
        df_resampled.to_csv("input.csv", index=False)
        st.success("Saved 'input.csv' on the server.")
    except Exception:
        pass

    st.download_button(
        "⬇️ Download resampled CSV (input.csv)",
        data=df_resampled.to_csv(index=False).encode("utf-8"),
        file_name="input.csv",
        mime="text/csv",
    )
else:
    st.info("Upload a CSV to start. This page will produce an 'input.csv' you can use on the next page.")

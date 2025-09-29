# pages/1_Anomaly_Detection.py
# -------------------------------------------------------------------
# Page 2: Upload input.csv + output.csv → load model/scaler (local) →
#          predict, threshold, metrics, IDs, severity tables, downloads
# NOTE: This version aligns output.csv features to the *training* feature
#       columns from input.csv and DOES NOT drop 'c1' so the scaler sees
#       the expected 365 features (matching your Colab workflow).
# -------------------------------------------------------------------
import os
import io
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score
)
import tensorflow as tf

st.set_page_config(page_title="Anomaly Detection (Autoencoder)", layout="wide")
st.title("Anomaly Detection (Autoencoder)")

# ---------- Cached loaders ----------
@st.cache_resource(show_spinner=False)
def load_model_cached():
    keras_path = "Model.keras"
    h5_path = "Model.h5"
    if os.path.exists(keras_path):
        return tf.keras.models.load_model(keras_path)
    if os.path.exists(h5_path):
        return tf.keras.models.load_model(
            h5_path, custom_objects={'mae': tf.keras.losses.MeanAbsoluteError()}
        )
    raise FileNotFoundError(
        "Model file not found. Put 'Model.keras' or 'Model.h5' in the app folder."
    )

@st.cache_resource(show_spinner=False)
def load_scaler_cached():
    if os.path.exists("scaler.joblib"):
        return joblib.load("scaler.joblib")
    if os.path.exists("scaler.pkl"):
        with open("scaler.pkl", "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError(
        "Scaler not found. Put 'scaler.joblib' or 'scaler.pkl' in the app folder."
    )

# ---------- Helpers ----------
def read_like_yours(file, has_header=False):
    """Mimic your Colab reading: header=None → add_prefix('c')."""
    header = 0 if has_header else None
    df = pd.read_csv(file, header=header)
    if header is None:
        df = df.add_prefix('c')
    return df

def detect_binary_label_column(df: pd.DataFrame):
    """
    Heuristic:
      - Prefer 'category' if strictly binary {0,1}
      - Else 'c0' if strictly binary
      - Else first strictly-binary column
      - Else None
    """
    if 'category' in df.columns:
        vals = set(pd.Series(df['category']).dropna().unique().tolist())
        if vals.issubset({0, 1}):
            return 'category'
    if 'c0' in df.columns:
        vals = set(pd.Series(df['c0']).dropna().unique().tolist())
        if vals.issubset({0, 1}):
            return 'c0'
    for c in df.columns:
        vals = pd.Series(df[c]).dropna().unique()
        if len(vals) > 0 and set(vals).issubset({0, 1}):
            return c
    return None

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Upload Files")
    has_header_input = st.checkbox("input.csv has header row", value=False)
    has_header_output = st.checkbox("output.csv has header row", value=False)

col1, col2 = st.columns(2)
with col1:
    input_file = st.file_uploader("Upload input.csv (training/resampled)", type=["csv"], key="input_csv")
with col2:
    output_file = st.file_uploader("Upload output.csv (to score)", type=["csv"], key="output_csv")

with st.sidebar:
    st.header("Threshold")
    thresh_mode = st.radio("Method", ["95th percentile (recommended)", "Mean + 2*Std"], index=0)
    percentile_val = st.slider("Percentile", 80, 99, 95) if thresh_mode.startswith("95th") else None

run = st.button("🚀 Run Anomaly Detection", type="primary", use_container_width=True)

if run:
    if input_file is None or output_file is None:
        st.error("Please upload both input.csv and output.csv.")
        st.stop()

    # Load model & scaler
    try:
        with st.spinner("Loading model & scaler..."):
            model = load_model_cached()
            scaler = load_scaler_cached()
    except Exception as e:
        st.error(str(e))
        st.stop()

    # Read files
    try:
        df_in = read_like_yours(input_file, has_header=has_header_input)
        df_out = read_like_yours(output_file, has_header=has_header_output)
    except Exception as e:
        st.error(f"Failed to read CSVs: {e}")
        st.stop()

    st.subheader("Preview: input.csv")
    st.dataframe(df_in.head(20), use_container_width=True)
    st.subheader("Preview: output.csv")
    st.dataframe(df_out.head(20), use_container_width=True)

    # ---- Detect label columns ----
    label_col_in = detect_binary_label_column(df_in)
    if label_col_in is None:
        st.error("Could not detect a binary label column in input.csv (e.g., 'category' or 'c0').")
        st.stop()

    # For output: ID and (optional) true label
    id_col_out = 'c0' if 'c0' in df_out.columns else df_out.columns[0]
    if 'c1' in df_out.columns and set(pd.Series(df_out['c1']).dropna().unique()).issubset({0, 1}):
        label_col_out = 'c1'  # matches your Colab assumption
    else:
        label_col_out = detect_binary_label_column(df_out)
        if label_col_out == id_col_out:
            label_col_out = None  # avoid collision

    # ---- Build training (normal) set from input.csv ----
    try:
        # Drop ONLY the label column; keep every other column (including c1)
        X_in = df_in.drop(columns=[label_col_in], errors="ignore")
        y_in = df_in[label_col_in]
        train_feature_cols = X_in.columns.tolist()  # preserve training feature ORDER

        # Normal-only for thresholding
        normal_train = X_in.loc[y_in == 0].values
        if normal_train.size == 0:
            st.error("No normal (0) samples in input.csv to set a threshold.")
            st.stop()
    except Exception as e:
        st.error(f"Error preparing input.csv features: {e}")
        st.stop()

    # Scale training normal data
    try:
        if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != normal_train.shape[1]:
            st.error(
                f"Feature mismatch on input.csv: scaler expects {scaler.n_features_in_} "
                f"but got {normal_train.shape[1]}."
            )
            st.stop()
        normal_scaled = scaler.transform(normal_train)
    except Exception as e:
        st.error(f"Scaling error on input.csv normal data: {e}")
        st.stop()

    # Predict on training normal & compute threshold
    try:
        normal_pred = model.predict(normal_scaled, verbose=0)
        train_err = np.mean(np.abs(normal_scaled - normal_pred), axis=1)  # row-wise MAE
        if thresh_mode.startswith("95th"):
            threshold = float(np.percentile(train_err, percentile_val))
        else:
            threshold = float(train_err.mean() + 2.0 * train_err.std())
    except Exception as e:
        st.error(f"Model error while computing threshold: {e}")
        st.stop()

    st.success(f"Anomaly threshold = {threshold:.6f}")
    st.caption(
        f"Scaler expects {getattr(scaler, 'n_features_in_', 'unknown')} features; "
        f"training feature count = {len(train_feature_cols)}"
    )

    # ---- Prepare output.csv features (ALIGN EXACTLY TO TRAINING COLUMNS) ----
    try:
        # Verify all training feature columns exist in output.csv
        missing = [c for c in train_feature_cols if c not in df_out.columns]
        if missing:
            raise ValueError(
                f"output.csv is missing expected training feature columns: {missing[:10]}"
                + (" ..." if len(missing) > 10 else "")
            )

        # Select features in EXACT same order as training
        df_out_features = df_out[train_feature_cols]

        # Final shape check vs scaler
        if hasattr(scaler, "n_features_in_") and df_out_features.shape[1] != scaler.n_features_in_:
            raise ValueError(
                f"Feature mismatch on output.csv: scaler expects {scaler.n_features_in_} "
                f"but got {df_out_features.shape[1]} after alignment."
            )

        out_scaled = scaler.transform(df_out_features.values)
    except Exception as e:
        st.error(f"Error preparing output.csv features: {e}")
        st.stop()

    # ---- Predict reconstruction & classify ----
    try:
        out_pred = model.predict(out_scaled, verbose=0)
        recon_err = np.mean(np.abs(out_scaled - out_pred), axis=1)
        pred_labels = (recon_err > threshold).astype(int)
    except Exception as e:
        st.error(f"Model prediction error: {e}")
        st.stop()

    # Attach predictions to full output.csv
    df_out_result = df_out.copy()
    df_out_result["reconstruction_error"] = recon_err
    df_out_result["predicted_anomaly"] = pred_labels

    # ---- Metrics (if we have true labels) ----
    if label_col_out is not None:
        true_labels = (df_out[label_col_out].astype(int) > 0).astype(int)
        cm = confusion_matrix(true_labels, pred_labels)
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = 0

        accuracy = accuracy_score(true_labels, pred_labels)
        precision = precision_score(true_labels, pred_labels, zero_division=0)
        recall = recall_score(true_labels, pred_labels, zero_division=0)
        f1 = f1_score(true_labels, pred_labels, zero_division=0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        st.subheader("Metrics")
        mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
        mcol1.metric("Accuracy", f"{accuracy:.4f}")
        mcol2.metric("Precision", f"{precision:.4f}")
        mcol3.metric("Recall", f"{recall:.4f}")
        mcol4.metric("F1-score", f"{f1:.4f}")
        mcol5.metric("Specificity", f"{specificity:.4f}")

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Anomaly']).plot(ax=ax)
        ax.set_title("Confusion Matrix (output.csv)")
        st.pyplot(fig)

        # Download CM PNG
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
        st.download_button(
            "⬇️ Download Confusion Matrix (PNG)",
            data=buf.getvalue(),
            file_name="confusion_matrix_df1.png",
            mime="image/png",
        )

        # IDs by classification
        st.subheader("IDs by Classification")
        ids = df_out[id_col_out]
        tl_series = pd.Series(true_labels.values, index=ids)
        pl_series = pd.Series(pred_labels, index=ids)

        tn_ids = tl_series[(tl_series == 0) & (pl_series == 0)].index.tolist()
        fp_ids = tl_series[(tl_series == 0) & (pl_series == 1)].index.tolist()
        tp_ids = tl_series[(tl_series == 1) & (pl_series == 1)].index.tolist()
        fn_ids = tl_series[(tl_series == 1) & (pl_series == 0)].index.tolist()

        st.write(f"**True Negatives ({len(tn_ids)}):** {tn_ids[:50]}{' ...' if len(tn_ids) > 50 else ''}")
        st.write(f"**False Positives ({len(fp_ids)}):** {fp_ids[:50]}{' ...' if len(fp_ids) > 50 else ''}")
        st.write(f"**True Positives ({len(tp_ids)}):** {tp_ids[:50]}{' ...' if len(tp_ids) > 50 else ''}")
        st.write(f"**False Negatives ({len(fn_ids)}):** {fn_ids[:50]}{' ...' if len(fn_ids) > 50 else ''}")

        # ---- Severity tables (TP & FN) similar to your script ----
        def count_out_of_range(row, id_col):
            vals = row.drop(id_col, errors="ignore")
            return ((vals > 1) | (vals < -1)).sum()

        # Columns to drop for severity counting (don’t count labels/preds/extras)
        drop_for_count = []
        for c in ['c366', label_col_out, 'reconstruction_error', 'predicted_anomaly']:
            if c in df_out_result.columns:
                drop_for_count.append(c)

        tp_data = df_out_result[df_out_result[id_col_out].isin(tp_ids)].drop(columns=drop_for_count, errors="ignore")
        fn_data = df_out_result[df_out_result[id_col_out].isin(fn_ids)].drop(columns=drop_for_count, errors="ignore")

        tp_counts = tp_data.apply(lambda r: count_out_of_range(r, id_col_out), axis=1)
        fn_counts = fn_data.apply(lambda r: count_out_of_range(r, id_col_out), axis=1)

        tp_results = pd.DataFrame({id_col_out: tp_data[id_col_out], 'out_of_range_count': tp_counts})
        fn_results = pd.DataFrame({id_col_out: fn_data[id_col_out], 'out_of_range_count': fn_counts})

        # Severity thresholds based on % of feature count actually used
        total_features = len(train_feature_cols)  # scaler/features length (e.g., 365)
        low_th = int(0.10 * total_features)
        med_th = int(0.20 * total_features)
        high_th = int(0.50 * total_features)

        bins = [-np.inf, low_th, med_th, high_th, np.inf]
        labels = ['Low', 'Medium', 'High', 'Critical']

        combined_results = pd.concat([tp_results, fn_results], ignore_index=True)
        combined_results['anomaly_severity_percentage'] = pd.cut(
            combined_results['out_of_range_count'], bins=bins, labels=labels, right=False
        )

        st.subheader("Severity (TP & FN)")
        st.dataframe(combined_results, use_container_width=True)
        st.download_button(
            "⬇️ Download Severity Table (CSV)",
            data=combined_results.to_csv(index=False).encode("utf-8"),
            file_name="severity_tp_fn.csv",
            mime="text/csv",
        )

    else:
        st.info("No true label column detected in output.csv, so metrics are skipped. Predictions are still produced.")

    # ---- Show & Download predictions ----
    st.subheader("Predictions on output.csv")
    st.dataframe(df_out_result.head(100), use_container_width=True)
    st.download_button(
        "⬇️ Download Predictions (CSV)",
        data=df_out_result.to_csv(index=False).encode("utf-8"),
        file_name="output_with_predictions.csv",
        mime="text/csv",
    )

else:
    st.info("Upload **input.csv** and **output.csv**, then click **Run Anomaly Detection**.")

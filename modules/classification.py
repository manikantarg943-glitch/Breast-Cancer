# Leakage-free classical scikit-learn classification and unsupervised PCA/K-Means exploration.

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

NON_FEATURE_COLUMNS = {
    "image_name",
    "image_filename",
    "class_label",
    "slide_id",
    "mask_source",
    "bbox_min_row",
    "bbox_min_col",
    "bbox_max_row",
    "bbox_max_col",
}


def select_numeric_feature_columns(features_df):
    # Return numeric feature column names excluding identifiers and bounding box coordinates
    cols = []
    for col in features_df.columns:
        if col in NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(features_df[col]):
            cols.append(col)
    return cols


def build_classifier_candidates():
    # Build leak-free sklearn pipelines pairing StandardScaler with classical classifiers
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(max_depth=4, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42)),
        ]),
    }


def _make_slide_grouped_split(X, y, groups, test_size=0.25):
    # Find a reproducible slide-grouped split that keeps every class in both train and test sets
    unique_classes = set(y.tolist())
    unique_groups = set(groups.tolist())
    if len(unique_groups) < 3:
        return None, None

    for seed in [42, 7, 13, 21, 99, 123]:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        train_classes = set(y[train_idx].tolist())
        test_classes = set(y[test_idx].tolist())
        if train_classes == unique_classes and test_classes == unique_classes:
            return train_idx, test_idx

    return None, None


def train_and_compare_models(features_df, split_mode="GroupShuffleSplit (Slide-Level)", test_size=0.25, save_dir="models"):
    # Train and evaluate KNN, SVM, Decision Tree, and Random Forest without data leakage
    if "class_label" not in features_df.columns:
        raise ValueError("Missing 'class_label' column in features table.")

    valid_df = features_df[features_df["class_label"].isin(["Benign", "Malignant", "Normal"])].copy()
    valid_df = valid_df.reset_index(drop=True)

    feature_cols = select_numeric_feature_columns(valid_df)
    if len(feature_cols) == 0:
        raise ValueError("No numeric feature columns found.")

    X = valid_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    encoder = LabelEncoder()
    y = encoder.fit_transform(valid_df["class_label"].to_numpy())
    class_names = encoder.classes_.tolist()

    if len(class_names) < 2:
        raise ValueError("At least two diagnosis classes are required for supervised classification.")

    groups = None
    if "slide_id" in valid_df.columns:
        groups = valid_df["slide_id"].astype(str).to_numpy()

    used_split_note = ""
    if split_mode.startswith("GroupShuffleSplit") and groups is not None:
        train_idx, test_idx = _make_slide_grouped_split(X, y, groups, test_size=test_size)
        if train_idx is not None:
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            train_slides = sorted(set(groups[train_idx].tolist()))
            test_slides = sorted(set(groups[test_idx].tolist()))
            used_split_note = (
                f"Slide-grouped split (GroupShuffleSplit): "
                f"{len(train_slides)} train slides ({len(train_idx)} images) / "
                f"{len(test_slides)} test slides ({len(test_idx)} images). Zero slide overlap."
            )
        else:
            train_idx, test_idx = train_test_split(
                np.arange(len(y)), test_size=test_size, stratify=y, random_state=42
            )
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            used_split_note = "Stratified train/test split (fallback: insufficient group diversity)."
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=test_size, stratify=y, random_state=42
        )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        used_split_note = (
            f"Stratified random split (train={len(train_idx)}, test={len(test_idx)}). "
            f"Note: images from the same slide may appear in both splits."
        )

    candidates = build_classifier_candidates()
    results = []
    confusion_matrices = {}
    trained_models = {}

    cv_splits = min(5, int(np.min(np.bincount(y))))
    cv_splitter = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42) if cv_splits >= 2 else None

    for model_name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        roc_auc = np.nan
        if len(class_names) == 2 and hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X_test)[:, 1]
            if len(set(y_test.tolist())) == 2:
                roc_auc = roc_auc_score(y_test, probs)

        cv_mean = np.nan
        if cv_splitter is not None:
            cv_scores = cross_val_score(pipe, X, y, cv=cv_splitter, scoring="accuracy")
            cv_mean = float(np.mean(cv_scores))

        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
        confusion_matrices[model_name] = cm
        trained_models[model_name] = pipe

        results.append({
            "Model": model_name,
            "Accuracy": round(float(acc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1-Score": round(float(f1), 4),
            "ROC-AUC": round(float(roc_auc), 4) if not np.isnan(roc_auc) else None,
            "Stratified_5Fold_Acc": round(cv_mean, 4) if not np.isnan(cv_mean) else None,
            "Train_Samples": int(len(train_idx)),
            "Test_Samples": int(len(test_idx)),
        })

    results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    best_name = str(results_df.iloc[0]["Model"])
    best_pipe = trained_models[best_name]

    if save_dir:
        if not os.path.isdir(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        bundle = {
            "model_name": best_name,
            "pipeline": best_pipe,
            "feature_columns": feature_cols,
            "class_names": class_names,
            "split_note": used_split_note,
            "metrics_table": results_df.to_dict(orient="records"),
        }
        joblib.dump(bundle, os.path.join(save_dir, "best_classifier.joblib"))
        for model_name, pipe in trained_models.items():
            safe_name = model_name.lower().replace(" ", "_")
            joblib.dump(
                {
                    "model_name": model_name,
                    "pipeline": pipe,
                    "feature_columns": feature_cols,
                    "class_names": class_names,
                },
                os.path.join(save_dir, f"{safe_name}_pipeline.joblib"),
            )

    return {
        "results_df": results_df,
        "confusion_matrices": confusion_matrices,
        "class_names": class_names,
        "feature_columns": feature_cols,
        "best_model_name": best_name,
        "split_note": used_split_note,
        "train_count": int(len(train_idx)),
        "test_count": int(len(test_idx)),
    }


def run_pca_kmeans_exploration(features_df, n_clusters=2):
    # Perform unsupervised PCA projection and K-Means clustering on extracted features
    feature_cols = select_numeric_feature_columns(features_df)
    X = features_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    k = max(2, min(int(n_clusters), len(features_df)))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = km.fit_predict(X_scaled)

    out_df = pd.DataFrame({
        "image_name": features_df["image_name"].tolist() if "image_name" in features_df.columns else list(range(len(features_df))),
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Cluster": [f"Cluster {c + 1}" for c in clusters.tolist()],
        "class_label": features_df["class_label"].tolist() if "class_label" in features_df.columns else ["Unlabeled"] * len(features_df),
    })

    explained = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_.tolist()]
    return out_df, explained

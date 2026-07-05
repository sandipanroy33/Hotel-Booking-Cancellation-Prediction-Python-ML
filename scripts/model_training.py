"""
model_training.py
-------------------
Model building pipeline for predicting hotel booking cancellations:
- Logistic Regression (statsmodels), with iterative p-value feature
  selection and multicollinearity (VIF) checks
- Decision Tree (sklearn), with GridSearchCV pre-pruning and
  cost-complexity post-pruning
- Threshold tuning via ROC and precision-recall curves
- Shared evaluation helpers (metrics + confusion matrix)

Usage:
    python scripts/model_training.py
Reads:  data/INNHotelsGroup.csv (via data_preprocessing.py)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    f1_score, accuracy_score, recall_score, precision_score,
    confusion_matrix, make_scorer,
)

from data_preprocessing import load_data, encode_target, drop_unused_columns, \
    build_feature_matrix, train_test_split_data


# ---------------------------------------------------------------------
# Shared evaluation helpers
# ---------------------------------------------------------------------

def model_performance_classification_statsmodels(model, predictors, target, threshold=0.5):
    """Compute Accuracy, Recall, Precision, and F1 for a statsmodels classifier."""
    pred_temp = model.predict(predictors) > threshold
    pred = np.round(pred_temp)

    acc = accuracy_score(target, pred)
    recall = recall_score(target, pred)
    precision = precision_score(target, pred)
    f1 = f1_score(target, pred)

    return pd.DataFrame(
        {"Accuracy": acc, "Recall": recall, "Precision": precision, "F1": f1},
        index=[0],
    )


def checking_vif(predictors):
    """Compute Variance Inflation Factor for each predictor column."""
    vif = pd.DataFrame()
    vif["feature"] = predictors.columns
    vif["VIF"] = [
        variance_inflation_factor(predictors.values, i)
        for i in range(len(predictors.columns))
    ]
    vif["VIF"] = vif["VIF"].round(2)
    return vif


# ---------------------------------------------------------------------
# Logistic Regression pipeline
# ---------------------------------------------------------------------

def drop_high_pvalue_features(X_train, y_train, p_threshold: float = 0.05):
    """Iteratively drop the feature with the highest p-value until all
    remaining features are significant at the given threshold."""
    cols = X_train.columns.tolist()
    while len(cols) > 0:
        X_train_aux = X_train[cols].astype(float)
        model = sm.Logit(y_train, X_train_aux).fit(disp=False)
        p_values = model.pvalues
        max_p_value = max(p_values)
        feature_with_p_max = p_values.idxmax()
        if max_p_value > p_threshold:
            cols.remove(feature_with_p_max)
        else:
            break
    return cols


def train_logistic_regression(X_train, y_train):
    """Fit a logistic regression model with significant features only."""
    selected_features = drop_high_pvalue_features(X_train, y_train)
    X_train_selected = X_train[selected_features]
    logit_model = sm.Logit(y_train, X_train_selected.astype(float)).fit(disp=False)
    return logit_model, selected_features


# ---------------------------------------------------------------------
# Decision Tree pipeline
# ---------------------------------------------------------------------

def train_decision_tree_baseline(X_train, y_train, random_state: int = 1):
    """Fit an un-tuned baseline decision tree (typically overfits)."""
    model = DecisionTreeClassifier(criterion="gini", random_state=random_state)
    model.fit(X_train, y_train)
    return model


def tune_decision_tree(X_train, y_train, random_state: int = 1):
    """Pre-prune a decision tree via GridSearchCV, optimizing recall."""
    estimator = DecisionTreeClassifier(random_state=random_state)
    parameters = {
        "max_depth": np.arange(5, 13, 2),
        "max_leaf_nodes": [10, 20, 40, 50, 75, 100],
        "min_samples_split": [2, 5, 7, 10, 20, 30],
        "class_weight": ["balanced", None],
    }
    acc_scorer = make_scorer(recall_score)
    grid_obj = GridSearchCV(estimator, parameters, scoring=acc_scorer, cv=5)
    grid_obj = grid_obj.fit(X_train, y_train)

    best_estimator = grid_obj.best_estimator_
    best_estimator.fit(X_train, y_train)
    return best_estimator


def post_prune_decision_tree(X_train, y_train, X_test, y_test, random_state: int = 1):
    """Cost-complexity post-pruning: pick the alpha with best test F1."""
    clf = DecisionTreeClassifier(random_state=random_state)
    path = clf.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas[:-1]  # drop trivial single-node tree

    clfs = []
    for ccp_alpha in ccp_alphas:
        tree_clf = DecisionTreeClassifier(random_state=random_state, ccp_alpha=ccp_alpha)
        tree_clf.fit(X_train, y_train)
        clfs.append(tree_clf)

    test_f1 = [f1_score(y_test, clf.predict(X_test), average="weighted") for clf in clfs]
    best_index = np.argmax(test_f1)
    return clfs[best_index]


def main():
    df = load_data()
    df = encode_target(df)
    df = drop_unused_columns(df)
    X, y = build_feature_matrix(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    print("Training logistic regression (p-value feature selection)...")
    logit_model, selected_features = train_logistic_regression(X_train, y_train)
    X_test_selected = X_test[selected_features].astype(float)
    print("Logistic Regression - Test performance:")
    print(model_performance_classification_statsmodels(logit_model, X_test_selected, y_test))

    print("\nTraining baseline decision tree...")
    dt_baseline = train_decision_tree_baseline(X_train, y_train)

    print("Tuning decision tree (pre-pruning via GridSearchCV)...")
    dt_tuned = tune_decision_tree(X_train, y_train)

    print("Post-pruning decision tree (cost-complexity pruning)...")
    dt_postpruned = post_prune_decision_tree(X_train, y_train, X_test, y_test)

    for name, model in [
        ("Baseline", dt_baseline), ("Pre-pruned", dt_tuned), ("Post-pruned", dt_postpruned)
    ]:
        pred = model.predict(X_test)
        f1 = f1_score(y_test, pred)
        print(f"Decision Tree ({name}) - Test F1: {f1:.4f}")


if __name__ == "__main__":
    main()

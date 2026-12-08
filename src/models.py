"""Model and hyper-parameter-grid definitions (Task 3, Yug Sahani).

Every candidate is a Pipeline(prep -> clf). The preprocessing for each model family
comes from Task 2 (C.PREPROCESSOR_FOR); a few extra candidates use the "pca" variant
to test whether PCA helps.

    from src.models import MODEL_SPECS, build_pipeline, make_search

    search = make_search("lr_l2")          # unfitted GridSearchCV / RandomizedSearchCV
    search.fit(X_train, y_train)

Model selection: highest mean CV F2 (recall counts twice as much as precision);
ties broken by ROC-AUC (see select_best).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config as C
from src.preprocessing import build_preprocessor

RS = C.RANDOM_STATE
CLASS_WEIGHTS = [None, "balanced"]

# ---------------------------------------------------------------- scoring
SCORING = {
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "f2": make_scorer(fbeta_score, beta=2),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "accuracy": "accuracy",
}
METRICS = list(SCORING)


def cv_splitter(seed: int = RS) -> StratifiedKFold:
    """The validation scheme used for every search: stratified 5-fold on the training set."""
    return StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=seed)


def select_best(cv_results: dict) -> int:
    """refit= callable for the searches: best mean F2, ties broken by mean ROC-AUC."""
    f2 = np.round(np.asarray(cv_results["mean_test_f2"]), 10)
    auc = np.asarray(cv_results["mean_test_roc_auc"])
    tied = np.flatnonzero(f2 == f2.max())
    return int(tied[np.argmax(auc[tied])])


# ---------------------------------------------------------------- candidates
@dataclass
class ModelSpec:
    label: str                     # name shown in tables and figures
    family: str                    # key of C.PREPROCESSOR_FOR (or "dummy")
    prep: str                      # build_preprocessor variant
    estimator: object              # unfitted classifier
    grid: dict = field(default_factory=dict)   # keys without the "clf__" prefix
    n_iter: int | None = None      # None -> GridSearchCV, else RandomizedSearchCV

    def pipeline(self) -> Pipeline:
        return Pipeline([("prep", build_preprocessor(self.prep)), ("clf", self.estimator)])


def _lr(**kw):
    return LogisticRegression(max_iter=5000, random_state=RS, **kw)


def _svc(kernel):
    return SVC(kernel=kernel, probability=True, random_state=RS)


C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
P = C.PREPROCESSOR_FOR

MODEL_SPECS: dict[str, ModelSpec] = {
    "dummy": ModelSpec(
        "Dummy (majority)", "dummy", "none",
        DummyClassifier(strategy="most_frequent")),
    "lr_l2": ModelSpec(
        "Logistic Regression L2", "logistic_regression", P["logistic_regression"], _lr(),
        {"C": C_GRID, "class_weight": CLASS_WEIGHTS}),
    "lr_l1": ModelSpec(
        "Logistic Regression L1", "logistic_regression", P["logistic_regression"],
        _lr(l1_ratio=1, solver="liblinear"),
        {"C": C_GRID, "class_weight": CLASS_WEIGHTS}),
    "naive_bayes": ModelSpec(
        "Gaussian Naive Bayes", "naive_bayes", P["naive_bayes"], GaussianNB(),
        {"var_smoothing": np.logspace(-12, 0, 13)}),
    "lda": ModelSpec(
        "LDA", "lda", P["lda"], LinearDiscriminantAnalysis(solver="lsqr"),
        {"shrinkage": [None, "auto", 0.01, 0.1, 0.3, 0.5, 0.7, 0.9]}),
    "decision_tree": ModelSpec(
        "Decision Tree", "decision_tree", P["decision_tree"],
        DecisionTreeClassifier(random_state=RS),
        {"max_depth": [2, 3, 4, 5, 6, 8, None], "min_samples_leaf": [1, 3, 5, 10],
         "criterion": ["gini", "entropy"], "class_weight": CLASS_WEIGHTS}),
    "random_forest": ModelSpec(
        "Random Forest", "random_forest", P["random_forest"],
        RandomForestClassifier(random_state=RS, n_jobs=1),
        {"n_estimators": [200, 400, 800], "max_depth": [None, 5, 8, 12],
         "max_features": ["sqrt", "log2", 0.3, 0.5], "min_samples_leaf": [1, 2, 4],
         "class_weight": [None, "balanced", "balanced_subsample"]},
        n_iter=40),
    "gradient_boosting": ModelSpec(
        "Gradient Boosting", "gradient_boosting", P["gradient_boosting"],
        GradientBoostingClassifier(random_state=RS),
        {"n_estimators": [100, 200, 400, 800], "learning_rate": [0.01, 0.03, 0.1, 0.3],
         "max_depth": [1, 2, 3, 4], "subsample": [0.6, 0.8, 1.0]},
        n_iter=40),
    "svc_linear": ModelSpec(
        "SVC linear", "svc", P["svc"], _svc("linear"),
        {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3], "class_weight": CLASS_WEIGHTS}),
    "svc_rbf": ModelSpec(
        "SVC RBF", "svc", P["svc"], _svc("rbf"),
        {"C": [0.3, 1, 3, 10, 30, 100], "gamma": ["scale", 0.003, 0.01, 0.03, 0.1],
         "class_weight": CLASS_WEIGHTS}),
    # ---- the same model families on PCA inputs (power transform -> PCA 95% variance)
    "naive_bayes_pca": ModelSpec(
        "Gaussian NB + PCA", "naive_bayes", "pca", GaussianNB(),
        {"var_smoothing": np.logspace(-12, 0, 13)}),
    "lr_l2_pca": ModelSpec(
        "Logistic Regression L2 + PCA", "logistic_regression", "pca", _lr(),
        {"C": C_GRID, "class_weight": CLASS_WEIGHTS}),
    "svc_rbf_pca": ModelSpec(
        "SVC RBF + PCA", "svc", "pca", _svc("rbf"),
        {"C": [0.3, 1, 3, 10, 30, 100], "gamma": ["scale", 0.003, 0.01, 0.03, 0.1],
         "class_weight": CLASS_WEIGHTS}),
}


def build_pipeline(name: str) -> Pipeline:
    """Unfitted Pipeline(prep -> clf) with the default hyper-parameters of candidate `name`."""
    return MODEL_SPECS[name].pipeline()


def make_search(name: str, n_jobs: int = -1):
    """Unfitted hyper-parameter search for candidate `name` (stratified 5-fold, refit on F2)."""
    spec = MODEL_SPECS[name]
    grid = {f"clf__{k}": v for k, v in spec.grid.items()}
    common = dict(scoring=SCORING, refit=select_best, cv=cv_splitter(), n_jobs=n_jobs,
                  return_train_score=False, error_score="raise")
    if spec.n_iter is None:
        return GridSearchCV(spec.pipeline(), grid or [{}], **common)
    return RandomizedSearchCV(spec.pipeline(), grid, n_iter=spec.n_iter, random_state=RS, **common)

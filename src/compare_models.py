"""Compare several models with stratified 5-fold CV on the training set."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
RESULTS_PATH = Path("results/model_comparison.csv")

TARGET = "low_yield_risk"
CATEGORICAL = ["region", "soil_type", "crop", "weather_condition"]
NUMERIC = ["rainfall_mm", "temperature_c", "days_to_harvest",
           "fertilizer_used", "irrigation_used"]
SEED = 42
SCORING = {"accuracy": "accuracy", "precision": "precision",
           "recall": "recall", "f1": "f1"}


def build_preprocessor():
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("cat", categorical, CATEGORICAL),
                              ("num", numeric, NUMERIC)])


MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    "Linear SVM": LinearSVC(max_iter=5000, random_state=SEED),
    "KNN": KNeighborsClassifier(),
}


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X_train, y_train = train.drop(columns=TARGET), train[TARGET]
    X_test, y_test = test.drop(columns=TARGET), test[TARGET]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    for name, model in MODELS.items():
        print(f"Running {name} ...")
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", model)])

        # Cross-validation on the TRAINING set only
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)

        # Fit on the full training set, score once on the test set
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        row = {"model": name}
        for metric in SCORING:
            scores = cv_res[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = scores.mean()
            row[f"cv_{metric}_std"] = scores.std()   # NumPy std: divides by n
        row["test_accuracy"] = accuracy_score(y_test, pred)
        row["test_precision"] = precision_score(y_test, pred)
        row["test_recall"] = recall_score(y_test, pred)
        row["test_f1"] = f1_score(y_test, pred)
        rows.append(row)

    results = pd.DataFrame(rows).round(4)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(results.to_string(index=False))
    print(f"\nSaved to {RESULTS_PATH}")
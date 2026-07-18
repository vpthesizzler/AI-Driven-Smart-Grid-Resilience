import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)


# =====================================================
# PATH CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "time_series_60min_singleindex.csv"
)

OUTPUT_DIR = os.path.join(
BASE_DIR,
"results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# 1. LOAD DATA
# =====================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["utc_timestamp"] = pd.to_datetime(
    df["utc_timestamp"]
)

df = df.sort_values("utc_timestamp")


# =====================================================
# 2. SELECT GRID NODE
# =====================================================

country = "AT"

load_col = f"{country}_load_actual_entsoe_transparency"
wind_col = f"{country}_wind_onshore_generation_actual"
solar_col = f"{country}_solar_generation_actual"
price_col = f"{country}_price_day_ahead"


grid = df[
    [
        "utc_timestamp",
        load_col,
        wind_col,
        solar_col,
        price_col
    ]
].dropna()


grid.columns = [
    "time",
    "load",
    "wind",
    "solar",
    "price"
]


grid = grid.reset_index(drop=True)


# =====================================================
# 3. DIGITAL TWIN SCENARIO SIMULATION
# =====================================================

n = len(grid)

grid["scenario"] = "Normal"

grid.loc[
    :int(n * 0.2),
    "scenario"
] = "Renewable Drop"

grid.loc[
    int(n * 0.2):int(n * 0.4),
    "scenario"
] = "Demand Surge"

grid.loc[
    int(n * 0.4):int(n * 0.6),
    "scenario"
] = "Outage"

grid.loc[
    int(n * 0.6):,
    "scenario"
] = "Compound Event"



# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

grid["load_lag1"] = grid["load"].shift(1)
grid["wind_lag1"] = grid["wind"].shift(1)
grid["solar_lag1"] = grid["solar"].shift(1)
grid["price_lag1"] = grid["price"].shift(1)


grid["load_roll"] = (
    grid["load"]
    .rolling(24)
    .mean()
)

grid["wind_roll"] = (
    grid["wind"]
    .rolling(24)
    .mean()
)

grid["price_roll"] = (
    grid["price"]
    .rolling(24)
    .mean()
)


grid["future_load"] = (
    grid["load"]
    .shift(-3)
)

grid["future_price"] = (
    grid["price"]
    .shift(-3)
)


load_threshold = grid["load"].quantile(0.90)
price_threshold = grid["price"].quantile(0.90)


grid["stress"] = (
    (grid["future_load"] > load_threshold)
    |
    (grid["future_price"] > price_threshold)
).astype(int)


grid = grid.dropna()



# =====================================================
# 5. FEATURES AND TARGET
# =====================================================

features = [

    "load",
    "wind",
    "solar",
    "price",

    "load_lag1",
    "wind_lag1",
    "solar_lag1",
    "price_lag1",

    "load_roll",
    "wind_roll",
    "price_roll"

]


X = grid[features]

y = grid["stress"]

scenarios = grid["scenario"]



# =====================================================
# 6. CENTRALIZED TRAINING
# =====================================================

X_train, X_test, y_train, y_test, sc_train, sc_test = train_test_split(

    X,
    y,
    scenarios,

    test_size=0.2,

    random_state=42,

    stratify=y

)


rf = RandomForestClassifier(
    n_estimators=120,
    random_state=42
)


xgb = XGBClassifier(
    eval_metric="logloss",
    random_state=42
)


rf.fit(
    X_train,
    y_train
)


xgb.fit(
    X_train,
    y_train
)


rf_probability = (
    rf.predict_proba(X_test)[:,1]
)


xgb_probability = (
    xgb.predict_proba(X_test)[:,1]
)


central_probability = (
    rf_probability +
    xgb_probability
) / 2


central_prediction = (
    central_probability > 0.5
).astype(int)



# =====================================================
# 7. FEDERATED LEARNING SIMULATION
# =====================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


fed_probabilities = []

fed_labels = []


for train_index, test_index in kf.split(X):

    X_train_client = X.iloc[train_index]
    X_test_client = X.iloc[test_index]

    y_train_client = y.iloc[train_index]
    y_test_client = y.iloc[test_index]


    client_rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )


    client_xgb = XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )


    client_rf.fit(
        X_train_client,
        y_train_client
    )


    client_xgb.fit(
        X_train_client,
        y_train_client
    )


    probability = (

        client_rf.predict_proba(X_test_client)[:,1]

        +

        client_xgb.predict_proba(X_test_client)[:,1]

    ) / 2


    fed_probabilities.append(probability)

    fed_labels.append(
        y_test_client.values
    )



fed_probability = np.concatenate(
    fed_probabilities
)


fed_true = np.concatenate(
    fed_labels
)


fed_prediction = (
    fed_probability > 0.5
).astype(int)



# =====================================================
# 8. RESULTS
# =====================================================

results = pd.DataFrame({

    "Model":[
        "Centralized",
        "Federated"
    ],

    "Accuracy":[

        accuracy_score(
            y_test,
            central_prediction
        ),

        accuracy_score(
            fed_true,
            fed_prediction
        )

    ],


    "F1 Score":[

        f1_score(
            y_test,
            central_prediction
        ),

        f1_score(
            fed_true,
            fed_prediction
        )

    ],


    "ROC-AUC":[

        roc_auc_score(
            y_test,
            central_probability
        ),

        roc_auc_score(
            fed_true,
            fed_probability
        )

    ]

})


results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "results_summary.csv"
    ),
    index=False
)


print(results)



# =====================================================
# 9. PERFORMANCE PLOT
# =====================================================

metrics = [
    "Accuracy",
    "F1 Score",
    "ROC-AUC"
]


x = np.arange(
    len(metrics)
)


plt.figure()


plt.bar(
    x-0.2,
    results.iloc[0,1:],
    width=0.4,
    label="Centralized"
)


plt.bar(
    x+0.2,
    results.iloc[1,1:],
    width=0.4,
    label="Federated"
)


plt.xticks(
    x,
    metrics
)


plt.title(
    "Centralized vs Federated Performance"
)


plt.legend()


plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "performance_comparison.png"
    )
)


plt.close()



# =====================================================
# 10. CONFUSION MATRICES
# =====================================================

ConfusionMatrixDisplay(
    confusion_matrix(
        y_test,
        central_prediction
    )
).plot()


plt.title(
    "Centralized Confusion Matrix"
)


plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "cm_centralized.png"
    )
)


plt.close()



ConfusionMatrixDisplay(
    confusion_matrix(
        fed_true,
        fed_prediction
    )
).plot()


plt.title(
    "Federated Confusion Matrix"
)


plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "cm_federated.png"
    )
)


plt.close()



# =====================================================
# 11. ROC CURVE
# =====================================================

fpr_c, tpr_c, _ = roc_curve(
    y_test,
    central_probability
)


fpr_f, tpr_f, _ = roc_curve(
    fed_true,
    fed_probability
)


plt.figure()


plt.plot(
    fpr_c,
    tpr_c,
    label="Centralized"
)


plt.plot(
    fpr_f,
    tpr_f,
    label="Federated"
)


plt.plot(
    [0,1],
    [0,1],
    "--"
)


plt.title(
    "ROC Curve Comparison"
)


plt.legend()


plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "roc_curves.png"
    )
)


plt.close()



print(
    "All results saved successfully."
)

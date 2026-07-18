# AI-Driven Smart Grid Resilience Using Federated Learning and Digital Twin Simulation

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest%20%7C%20XGBoost-orange)
![Federated Learning](https://img.shields.io/badge/Federated%20Learning-Simulation-green)
![Smart Grid](https://img.shields.io/badge/Application-Smart%20Grid-red)

## Overview

This repository contains the implementation of an AI-driven smart grid resilience framework combining:

- Digital Twin-based disturbance simulation
- Federated Learning simulation
- Ensemble Machine Learning
- Renewable energy and demand forecasting indicators

The framework evaluates grid stress conditions using operational power system data containing electricity demand, renewable generation and electricity price signals.

The objective is to develop a privacy-preserving AI framework capable of identifying potential grid stress events while maintaining distributed learning capability.

---

# Methodology

The proposed framework consists of four major stages:

## 1. Data Processing

Operational power system data is obtained from the Open Power System Data (OPSD) time-series dataset.

Selected variables include:

- Electricity demand
- Wind generation
- Solar generation
- Day-ahead electricity price

Data preprocessing includes:

- Timestamp conversion
- Missing value removal
- Temporal sorting

---

## 2. Digital Twin Simulation

A digital twin layer is introduced to simulate grid disturbance scenarios.

Four operating conditions are considered:

- Normal operation
- Renewable generation drop
- Demand surge
- Equipment outage
- Compound stress events

These scenarios represent possible future grid operating conditions.

---

## 3. Feature Engineering

Temporal features are generated to capture grid behaviour:

- Lag features
- Rolling average features
- Future load variation
- Future price variation

The generated features are used to classify grid stress events.

---

## 4. AI Models

Two ensemble learning models are implemented:

### Random Forest

A tree-based classifier used for robust nonlinear pattern detection.

### XGBoost

A gradient boosting model used for high-performance classification.

The final prediction probability is obtained through ensemble averaging.

---

# Federated Learning Simulation

A federated learning simulation is implemented by partitioning the dataset into five distributed subsets representing simulated clients.

Each client independently trains local Random Forest and XGBoost models using its allocated data partition.

The predictions from all simulated clients are aggregated to evaluate distributed learning performance against the centralised model.

This simulation demonstrates the potential of privacy-preserving distributed intelligence for smart grid resilience applications without requiring raw operational data exchange.

---

# Repository Structure

![Workflow](results/workflow.png)


---

# Results

The framework evaluates:

- Accuracy
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Scenario-based resilience performance

Generated outputs include:

- Centralised vs Federated performance comparison
- Scenario-wise F1 evaluation
- Confusion matrices
- ROC curves
- Grid variable visualisation

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib

---

# Research Contribution

This work demonstrates a privacy-preserving AI approach for smart grid resilience assessment by integrating:

- Digital Twin simulation for grid disturbance modelling
- Federated learning for distributed intelligence
- Ensemble machine learning for stress event detection

The framework supports future intelligent energy systems requiring secure and adaptive decision-making.

---

# Experimental Results

## Centralised vs Federated Performance

The framework compares centralised machine learning with federated learning simulation using accuracy, F1-score and ROC-AUC metrics.

![Performance Comparison](results/performance_comparison.png)


## Scenario-Based Resilience Evaluation

The digital twin simulation evaluates model performance under different grid disturbance scenarios.

![Scenario F1 Score](results/scenario_f1.png)


## ROC Curve Analysis

ROC curves demonstrate classification performance under centralised and federated learning configurations.

![ROC Curves](results/roc_curves.png)


## Confusion Matrix Analysis

### Centralised Model

![Centralised Confusion Matrix](results/cm_centralized.png)


### Federated Model

![Federated Confusion Matrix](results/cm_federated.png)


## Grid Operational Variables

Example visualisation of load, renewable generation and electricity price behaviour.

![Grid Variables](results/timeseries_sample.png)



# Author

Vrushabh Patil

Research Area:
Artificial Intelligence Applications in Smart Grids,
Federated Learning,
Renewable Energy Systems,
Grid Resilience



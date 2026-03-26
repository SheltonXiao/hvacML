# hvacML: Machine Learning Framework for HVAC Energy Efficiency

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**hvacML** is an expandable machine learning framework practice project created in 2022. Rather than being a hardcoded set of scripts, its primary design goal is providing a **highly extensible, object-oriented architecture** to standardize the pipeline of building, tuning, and evaluating any time-series energy model.

By encapsulating data preprocessing, hyperparameter autotuning, and standardized metric evaluation into abstract base classes (`BaseTrainer`), developers can easily inherit these capabilities to create and plug in entirely new predictive models—whether for equipment degradation, demand response, or anomaly detection. 

## Architectural Features

The true value of this framework lies in its structural design:
- **Extensible Base Architecture (`BaseTrainer`):** A unified object-oriented interface. If you need a new model, simply inherit from the base class, and you instantly gain access to the framework's training, tuning, and prediction pipeline.
- **AutoML Integration (`basemodel`):** Built-in hyperparameter optimization using **Optuna** that dynamically searches for the best parameters (e.g., LightGBM tree-depth, learning rate) without writing manual wrapper code.
- **Standardized Evaluation Metrics (`utils/metric.py`):** Out-of-the-box computation for industry-standard regression metrics: CVRMSE, RMSE, MAE, MAPE, R², and MSLE.
- **Robust Time-Series Preprocessing:** Focused utilities to handle complex timezone conversions, temporal aggregations, and sensor data alignment commonly found in IoT data engineering.

## Reference Implementations & Datasets

To demonstrate the extensibility of the architecture, the framework currently ships with two **reference implementations** (`LoadTrainer` and `COPTrainer`) alongside their corresponding benchmarking datasets (`data/`):

- **Example 1: Baseline Load Modeling (Simulation Data):** Uses standard EnergyPlus digital twin simulations (AlphaBuilding) to verify CalTRACK-compliant daily/hourly baseline integrations with OpenEEmeter.
- **Example 2: Equipment COP Prediction (IoT Data):** Uses anonymized, real-world chiller operational data from a commercial IoT Cloud Management System (CMS) to prove the architecture handles severe industrial noise when predicting equipment performance.

## Directory Structure

```text
energyefficiency/
├── hvacML/                  # Core Machine Learning Package
│   ├── trainer/             # Model training engines (load.py, cop.py, basemodel.py)
│   ├── preprocessing/       # Time-series data cleaning and anomaly detection
│   └── utils/               # Metric calculations and data formatting structures
├── scripts/                 # Execution scripts wrapper (dataProcessor.py)
├── example/                 # Example data generation and schema initialization
├── data/                    # Sample raw sensor datasets (.csv)
├── test_scripts.py          # Main entry point and usage demonstration
└── requirements.txt         # Project dependencies
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/sheltonXiao/hvacML.git
cd hvacML
```

2. Ensure you are using **Python 3.7**, as this project relies on specific library versions.
3. Install the required dependencies. It is recommended to use an isolated virtual environment (`venv` or `conda`):
```bash
pip install -r requirements.txt
```

*Note: The project dependencies include `eemeter==3.0.0`, `lightgbm`, `optuna`, `pandas`, `numpy`, and `scikit-learn`.*

## Quick Start

The included `test_scripts.py` file demonstrates how to initiate a pipeline to format data, train a model, and compute the evaluation metrics.

### 1. Predict Heating/Cooling Load (Baseline Modeling)

```python
from hvacML.trainer.load import LoadTrainer
from example.dataGenerator import load_data

# 1. Load and format sample weather, occupancy, and meter data
train, test = load_data()

# 2. Initialize the LoadTrainer with target metrics (e.g., CVRMSE)
model = LoadTrainer(metric_type=["cvrmse"])

# 3. Fit the model using the training set features (weather, target load, weights)
model.create_model(train.X, train.y, train.weight)

# 4. Predict and evaluate against the test data
# Returns metric results (re) and deviation tracking (sym)
re, sym = model.predict(test.X, test.y, test.weight, plot=True)

print("Evaluation Result:", re)
```

### 2. Optimize Chiller Efficiency (COP Modeling)

```python
from hvacML.trainer.cop import COPTrainer
from example.dataGenerator import cop_data

# 1. Load cleaned Chiller Sensor data
train, test = cop_data()

# 2. Initialize and Train the LightGBM model with internal Optuna tuning
model = COPTrainer(metric_type=["cvrmse"])
model.create_model(train.X, train.y)

# 3. Run predictions
re, sym = model.predict(test.X, test.y)

print("COP CVRMSE Result:", re)
```

## About This Project

This is a personal practice project developed to demonstrate my capabilities in machine learning and data engineering for energy management in 2022. 
If you find this interesting or have any questions about the implementation, I would love to connect. **Please feel free to contact me!**

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for more details.

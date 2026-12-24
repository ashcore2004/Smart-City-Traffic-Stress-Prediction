# Smart City Traffic Stress Index Prediction

**Machine learning and deep learning portfolio project · October 2026**

This project explores how traffic and driving conditions relate to a continuous stress index, then compares machine learning and deep learning approaches for predicting that target. It demonstrates a complete regression workflow, from data exploration to model evaluation and explainability.

## Results

[Open the executed notebook](Smart_city_stress_project_with_DL.ipynb) · [View all eight graphs](graphs/)

The original run used 50,000 rows, including 10,000 held out for testing.

| Model | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: |
| Tuned XGBoost | 4.878 | 3.905 | 0.910 |
| Neural network | 4.917 | 3.932 | 0.908 |

Five-fold cross-validation RMSE on the training data was 5.231 for Ridge, 4.887 for XGBoost and 4.925 for LightGBM. Tuning reduced the XGBoost score to 4.885.

The final example reloads both models and predicts a stress index of **70.40** with XGBoost and **71.29** with the neural network for the same foggy traffic scenario.

## Graphs

### Stress distribution

![Stress distribution](graphs/stress-distribution.png)

### Correlation matrix

![Correlation matrix](graphs/correlation-matrix.png)

### Stress by weather

![Stress by weather](graphs/stress-by-weather.png)

### Stress by driver experience

![Stress by driver experience](graphs/stress-by-driver-experience.png)

### ANN training and validation loss

![ANN training and validation loss](graphs/ann-training-and-validation-loss.png)

### Residual distribution

![Residual distribution](graphs/residual-distribution.png)

### Feature importance

![Feature importance](graphs/feature-importance.png)

### SHAP summary

![SHAP summary](graphs/shap-summary.png)

## Project workflow

1. Inspect data types, missing values, descriptive statistics and feature distributions.
2. Explore relationships between the stress index and traffic-related features.
3. Split the dataset into training and held-out test sets (80/20; random seed 42).
4. Standardize numerical features, one-hot encode weather, and ordinal-encode driver experience.
5. Compare Ridge Regression, XGBoost and LightGBM with five-fold cross-validation.
6. Tune XGBoost through randomized hyperparameter search.
7. Train a feed-forward neural network and compare it with tuned XGBoost on the same test data.
8. Review residuals, feature importance and SHAP explainability; save model artifacts.

## Dataset

The notebook expects a CSV named `smart_city_traffic_stress_dataset.csv` with these columns:

| Feature | Type |
| --- | --- |
| traffic_density | Numerical |
| horn_events_per_min | Numerical |
| avg_speed | Numerical |
| signal_wait_time | Numerical |
| road_quality_score | Numerical |
| weather_condition | Categorical |
| driver_experience_level | Ordinal |
| stress_index | Continuous target |

The original project used a roughly 50,000-record dataset. The dataset file is not included in this repository; use the original project CSV or a properly licensed equivalent with the same schema. The exact original download URL is not available in the saved project files.

## Models and evaluation

| Model | Approach |
| --- | --- |
| Ridge Regression | Regularized linear baseline |
| XGBoost | Gradient-boosted trees; randomized hyperparameter search |
| LightGBM | Efficient gradient boosting |
| Artificial Neural Network | Dense layers of 64, 32 and 16 units; ReLU, dropout and early stopping |

Cross-validation uses RMSE on the training split. The final evaluation reports RMSE, MAE and R² on the held-out test split. Lower RMSE/MAE and higher R² indicate better performance. The notebook generates the metric comparison rather than assuming that deep learning is automatically superior.

## Run locally

1. Create a Python environment and install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Place the original CSV in the repository root.
3. Open [Smart_city_stress_project_with_DL.ipynb](Smart_city_stress_project_with_DL.ipynb) in Jupyter Notebook or JupyterLab.
4. Run the cells in order. The notebook includes original package-installation cells; if dependencies are already installed, those cells can be skipped.
5. Review the printed metrics, loss curves, residual analysis and SHAP output.

The executed notebook includes the original outputs. Running it again requires the dataset. Training produces the model files locally.

## Technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, LightGBM, TensorFlow/Keras, SHAP and Jupyter.

## Scope

This is an exploratory academic regression project. Predictions estimate the dataset's stress-index target; they are not validated medical measurements or a deployed traffic-management system.

**Anshul Parve Sharma** · Data analytics portfolio

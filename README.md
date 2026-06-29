# California Housing Price Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)
![License](https://img.shields.io/badge/License-MIT-green)

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

This project develops an end-to-end machine learning pipeline for predicting California housing prices using the California Housing dataset. It demonstrates the complete supervised learning workflow, including exploratory data analysis, preprocessing, feature engineering, model comparison, hyperparameter optimization, and final evaluation using Scikit-learn. 

This project was originally developed for a university Data Mining course and later refined into a portfolio project through improvements to code organization, documentation, model evaluation, and overall reproducibility.

---

## Project Highlights

* End-to-end machine learning workflow
* Exploratory data analysis (EDA)
* Data preprocessing using Scikit-learn pipelines
* Feature engineering with custom transformers
* Comparison of multiple regression models
* Hyperparameter tuning using `GridSearchCV`
* Model evaluation on a held-out test set
* Feature importance analysis

---

## Dataset

This project uses the **California Housing** dataset, which contains demographic, geographic, and housing-related information collected from California census districts.

**Target variable**

* `median_house_value`

**Selected input features**

* Geographic coordinates
* Housing age
* Total rooms
* Total bedrooms
* Population
* Households
* Median income
* Ocean proximity

---

## Exploratory Data Analysis

The geographic distribution of the dataset reveals clear spatial patterns in housing prices. Higher-valued properties are concentrated along the California coast, while inland regions generally exhibit lower prices. Point size represents district population, and color indicates the `median house value`.

<p align="center">
  <img src="images/correlation_heatmap.png" width="700">
</p>

## Machine Learning Workflow

The notebook follows the typical workflow used in applied machine learning projects:

1. Dataset exploration
2. Exploratory data analysis
3. Data preprocessing
4. Feature engineering
5. Model training
6. Model comparison using cross-validation
7. Hyperparameter optimization
8. Final evaluation on the test set
9. Feature importance analysis

---

## Models Evaluated

The following regression models were compared:

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor

Based on cross-validation performance, **Random Forest Regressor** was selected for hyperparameter tuning using `GridSearchCV`.

---

## Results

### Model Comparison

The tuned Random Forest model achieved the lowest cross-validation and test `RMSE`, demonstrating the best balance between predictive accuracy and generalization.

### Final Model Performance

The final model shows strong agreement between actual and predicted house values.

<p align="center">
  <img src="images/actual_vs_predicted.png" width="700">
</p>


### Feature Importance

`median_income` is the most influential predictor, followed by geographic location and engineered density-related features.

<p align="center">
  <img src="images/feature_importance.png" width="700">
</p>



---

## Repository Structure

```text
.
├── images/
├── notebooks/
│   └── california_housing_prediction.ipynb
├── src/
│   └── preprocessing.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Fatemeh-DA/california-housing-price-analysis.git
```

Create a virtual environment (recommended):

```bash
python -m venv .venv
```

Activate the environment and install the required packages:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the notebook from top to bottom to reproduce the analysis and results.

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

---

## Key Findings

* `median_income` is the strongest predictor of housing prices.
* Feature engineering improved the representation of housing density and occupancy.
* Linear Regression underfit the data.
* Decision Tree exhibited substantial overfitting.
* **Random Forest achieved the best predictive performance and generalization.**
* Hyperparameter tuning further improved model performance.

---

## Limitations

* The dataset contains capped house values around $500,000, which affects prediction performance for expensive properties.
* The model was trained on housing data from California and may not generalize to other geographic regions without retraining.

---

## Acknowledgments

This project was originally developed for a university Data Mining course and later refactored into a portfolio project to improve code quality, documentation, evaluation, and repository organization.

---

## Future Improvements

Potential extensions include:

* Experimenting with gradient boosting models (e.g., XGBoost or LightGBM)
* Performing more extensive feature selection
* Applying model explainability techniques such as SHAP
* Packaging the preprocessing pipeline and trained model for deployment

---

## License

This project is released under the MIT License.

# Used Car Price Prediction Using Machine Learning

## 1. Project Overview

This project develops machine learning regression models to predict used-car prices using vehicle characteristics. The analysis combines data from nine UK car manufacturers: Audi, BMW, Ford, Hyundai, Mercedes, Skoda, Toyota, Vauxhall and Volkswagen.

The main objective is to investigate how vehicle features influence predicted prices and compare different regression algorithms to identify the best-performing model.

## 2. Dataset

The project uses a collection of UK used-car listing datasets.

The nine selected manufacturer datasets were combined into one dataset containing 97,442 records after data cleaning.

The features include:

- Manufacturer
- Model
- Year
- Transmission
- Mileage
- Fuel type
- Tax
- Miles per gallon (MPG)
- Engine size

The target variable is the advertised car price.

## 3. Data Preparation

The following preprocessing activities were performed:

- Combined the nine manufacturer datasets.
- Standardised the Hyundai tax column name.
- Removed duplicate records.
- Removed invalid manufacturing years and zero engine-size records.
- Cleaned leading and trailing spaces from text values.
- Separated the dataset into training, validation and test sets.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.

## 4. Machine Learning Models

Five regression algorithms were implemented and compared:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest Regression
5. Gradient Boosting Regression

The models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and R².

## 5. Model Results

Random Forest achieved the best validation performance among the five tested models.

Final Random Forest test results:

| Metric | Result |
|---|---:|
| MAE | £1,166.99 |
| RMSE | £2,065.83 |
| R² | 0.9553 |

The results indicate strong predictive performance on the held-out test dataset.

## 6. Tools and Technologies

- Python 3
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 7. Project Files

- `regression2_reviewed.ipynb` – Complete notebook containing the data preparation, exploratory analysis, model training, evaluation and visualisations.
- `README.md` – Project overview and instructions.

## 8. How to Run the Project

1. Download or clone this repository.
2. Install the required Python libraries.
3. Place the nine selected CSV datasets in the same folder as the notebook.
4. Open Jupyter Notebook.
5. Run `regression2_reviewed.ipynb` from beginning to end.

Install the required libraries using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn notebook
```

## 9. Limitations

The model is based on the supplied used-car listing data and estimates advertised prices rather than confirmed transaction prices. Its performance on future listings or other markets requires further testing.

## 10. References

- Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324
- scikit-learn documentation: https://scikit-learn.org/stable/
- pandas documentation: https://pandas.pydata.org/docs/
- Dataset: Aditya Desai, 100,000 UK Used Car Data set, Kaggle: https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes

### Loading the Model and Making a Prediction

First, download `car_price_model.joblib` from the [GitHub Release](https://github.com/ltodojr/used-car-price-prediction/releases/tag/v1.0.0) and place it in your working directory.

Install the required libraries:

```bash
pip install -r requirements.txt
```

Load the saved model and make a prediction:

```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("car_price_model.joblib")

# Enter the details of a car
car = pd.DataFrame([{
    "model": "3 Series",
    "year": 2018,
    "transmission": "Automatic",
    "mileage": 45000,
    "fuelType": "Petrol",
    "tax": 150,
    "mpg": 55.4,
    "engineSize": 2.0,
    "manufacturer": "BMW"
}])

# Predict the used-car price
predicted_price = model.predict(car)

print(f"Estimated car price: £{predicted_price[0]:,.2f}")
```

The example values are illustrative. Replace them with the characteristics of the car you want to evaluate.

The saved pipeline automatically applies the fitted preprocessing steps before prediction. **There is no need to retrain the model.**

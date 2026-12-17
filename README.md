# Sales Prediction Using Machine Learning

A Machine Learning-based web application that predicts sales using different business and environmental factors. The application is developed using Python, Scikit-learn, Pandas, and Flask.

Users can enter product, store, pricing, discount, marketing, and other details to receive predicted sales through a simple web dashboard.

## 1. Project Overview

Sales prediction helps businesses estimate future sales based on different factors. This project uses machine learning regression algorithms to analyze input features and predict sales values.

The system trains and compares multiple regression models and selects the best-performing model based on Root Mean Squared Error (RMSE).

The trained model is integrated into a Flask web application where users can enter values and obtain sales predictions.

## 2. Objectives

- Develop a machine learning model for sales prediction.
- Generate and analyze a sales dataset.
- Train and compare multiple regression algorithms.
- Identify the best-performing regression model.
- Build a web application using Flask.
- Provide an interactive dashboard for sales prediction.
- Display model performance metrics and visualizations.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Joblib | Saving and loading trained models |
| Flask | Web application backend |
| HTML | Web page structure |
| CSS | Dashboard styling |

## 4. Machine Learning Algorithms

The following regression algorithms are implemented and compared:

1. Linear Regression
2. Ridge Regression
3. Random Forest Regression
4. Gradient Boosting Regression

The best model is selected based on the lowest RMSE.

**Selected model: Gradient Boosting Regression**

## 5. Dataset Details

The project uses a generated sales dataset containing 5,000 records.

The dataset includes features such as:

- Product category
- Store
- Unit price
- Discount percentage
- Marketing spend
- Temperature
- Month
- Day of the week
- Promotion status
- Holiday status
- Sales (target variable)

The dataset is generated using the project's data-generation script.

**Note:** The dataset is synthetic. Model performance on this dataset does not establish equivalent performance on real-world retail data.

## 6. Project Structure

```text
sales_prediction/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   └── sales_data.csv
│
├── models/
│   └── best_model.joblib
│
├── reports/
│   ├── metrics.json
│   ├── actual_vs_predicted.png
│   ├── model_comparison.png
│   └── feature_importance.png
│
├── src/
│   ├── generate_data.py
│   └── train.py
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
└── requirements.txt
```

## 7. Requirements

Before starting, install:

- Python 3
- pip
- Git (optional, for cloning the repository)
- A web browser

Check Python installation:

```bash
python3 --version
```

Check pip:

```bash
pip3 --version
```

## 8. How to Download the Project

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Sales-Prediction.git
```

Navigate into the project folder:

```bash
cd Sales-Prediction
```

Replace `YOUR_USERNAME` with your GitHub username.

Alternatively, download the repository as a ZIP file from GitHub and extract it.

## 9. Installation and Setup

### Step 1: Create a virtual environment

macOS / Linux:

```bash
python3 -m venv venv
```

Windows:

```bash
python -m venv venv
```

### Step 2: Activate the virtual environment

macOS / Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

## 10. Generate the Dataset

Run:

```bash
python src/generate_data.py
```

This generates the sales dataset and saves it inside the `data/` directory.

Expected output:

```text
Saved 5000 rows -> data/sales_data.csv
```

## 11. Train the Machine Learning Models

Run:

```bash
python src/train.py
```

The training script:

1. Loads the generated dataset.
2. Prepares the input features and target variable.
3. Splits the dataset into training and testing sets.
4. Trains four regression algorithms.
5. Evaluates the models.
6. Performs 5-fold cross-validation.
7. Selects the best model based on RMSE.
8. Saves the trained model and evaluation reports.

The trained model and reports are saved in the `models/` and `reports/` directories.

## 12. Start the Flask Web Application

After generating the dataset and training the model, run:

```bash
python app.py
```

Expected output should indicate that the Flask development server is running.

Open the following URL in your web browser:

**http://127.0.0.1:5000**

The Sales Prediction dashboard will open.

To stop the Flask server, press:

```text
CTRL + C
```

## 13. How to Use the Application

1. Open the dashboard in your browser.
2. Select a product category.
3. Enter the store number.
4. Enter the unit price.
5. Enter the discount percentage.
6. Enter the marketing spend.
7. Enter the temperature.
8. Select the month.
9. Select the day of the week.
10. Choose whether a promotion is active.
11. Choose whether the date is a holiday.
12. Click the **Predict** button.

The application displays the predicted sales value.

## 14. Model Performance

The following results were obtained during the project's training run:

| Algorithm | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1457.68 | 2270.08 | 0.935 |
| Ridge Regression | 1458.32 | 2271.43 | 0.935 |
| Random Forest | 922.52 | 1499.23 | 0.971 |
| Gradient Boosting | 838.99 | 1320.73 | 0.978 |

**Best Model: Gradient Boosting Regression**

Additional evaluation:

- Test R²: 0.978
- Test MAE: 838.99
- Test RMSE: 1320.73
- 5-fold Cross-validation R²: 0.978

These are results from the project's synthetic dataset and should not be interpreted as verified real-world sales prediction performance.

## 15. Visualizations

The project generates the following evaluation visualizations:

- Actual vs Predicted Sales
- Model Comparison
- Feature Importance

They are saved in the `reports/` directory.

When the Flask application is running, they can be viewed at:

```text
http://127.0.0.1:5000/reports/actual_vs_predicted.png
http://127.0.0.1:5000/reports/model_comparison.png
http://127.0.0.1:5000/reports/feature_importance.png
```

## 16. Running the Project Again

Whenever you want to run the project again:

```bash
cd Sales-Prediction
source venv/bin/activate
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

If you want to regenerate the data and retrain the models:

```bash
python src/generate_data.py
python src/train.py
python app.py
```

## 17. Future Enhancements

- Integrate real-world retail sales datasets.
- Add time-series forecasting.
- Develop monthly and yearly sales reports.
- Add interactive data visualization.
- Support sales prediction for multiple stores.
- Improve model evaluation using unseen real-world test data.
- Deploy the application online.

## 18. Author

**Madhavan V**  
AI & Data Science

## 19. License

This project is available for educational and academic purposes. Add a separate license file if you want to specify formal reuse permissions.

---

**Thank you for visiting the Sales Prediction project!**

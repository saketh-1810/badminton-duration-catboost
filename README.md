# Badminton Match Duration Predictor

A Machine Learning project that predicts how long a badminton match is likely to last, based on player information and match details.

## About the Project

This project uses historical badminton match data to estimate the duration of an upcoming match.

It considers factors such as:
- The two players competing.
- Player rankings and ratings.
- Player age and past performance.
- Previous match durations.
- Head-to-head match history.
- Tournament level and match round.

A **CatBoost Regression model** learns patterns from historical matches and uses them to predict the duration of a new match.

The project also includes a Flask web application where users can enter match details and get a prediction through a simple interface.

## Project Objective

The main goal is to build a machine learning model that can estimate badminton match duration using information available before a match starts.

This can be useful for:
- Tournament scheduling.
- Estimating match completion times.
- Planning court availability.
- Understanding factors that influence match duration.

## Dataset

The project uses three datasets:

| Dataset | Description |
|---|---|
| `matches.xlsx` | Historical match results, scores, dates and durations. |
| `players.xlsx` | Player information, including names, birth dates and rankings. |
| `tournaments.xlsx` | Tournament details and information. |

After preprocessing and filtering, **158,419 valid BWF21 matches** were used for model development.

The data was cleaned and combined to create useful features for predicting match duration.

## How Does It Work?

The project follows these main steps:

1. **Data Collection:** Load historical match, player and tournament datasets.
2. **Data Preprocessing:** Remove invalid records, handle missing values and select relevant matches.
3. **Feature Engineering:** Create additional information such as player age, rating differences, previous performance, recent match workload and head-to-head statistics.
4. **Model Training:** Train a CatBoost regression model using historical match information.
5. **Model Evaluation:** Measure how close the predicted durations are to actual match durations.
6. **Web Application:** Use Flask to connect the trained model to an interactive interface.

### Machine Learning Model

The project uses **CatBoost Regression**, a gradient-boosting algorithm that builds multiple decision trees sequentially to improve prediction accuracy.

It was selected because it performs well on structured, tabular datasets and can learn complex relationships between different match features.

### Model Performance

The trained model achieved the following results:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 8.42 minutes |
| R² Score | 0.328 |

**What do these results mean?**

- **MAE of 8.42 minutes:** On average, the model's predictions differ from actual match durations by approximately 8.42 minutes.
- **R² Score of 0.328:** The model explains approximately 32.8% of the variation in match duration in the evaluated dataset.

These results show that the model identifies useful patterns in match duration, although there is still room for improvement.

## Web Application

The project includes a Flask-based web application.

Users can:
- Search and select two badminton players.
- Enter or select match details.
- View player information such as age and ranking.
- Get an estimated match duration.
- View prediction-related information through the interface.

The application communicates with the trained CatBoost model through Flask API endpoints.

## Project Structure

```text
Badminton-Match-Duration-Predictor/
│
├── 1.py
│   └── Data preprocessing, feature engineering,
│       model development and evaluation.
│
├── train_and_export.py
│   └── Trains the model and saves the trained
│       model and supporting lookup data.
│
├── app.py
│   └── Flask backend that handles user requests
│       and generates predictions.
│
├── templates/
│   └── index.html
│       └── Frontend interface of the application.
│
├── artifacts/
│   ├── catboost_duration.cbm
│   │   └── Saved trained CatBoost model.
│   │
│   └── lookup.pkl
│       └── Saved player and match-related
│           information used by the application.
│
├── matches.xlsx
├── players.xlsx
├── tournaments.xlsx
│
├── requirements.txt
│   └── Required Python libraries.
│
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/saketh-1810/badminton-duration-catboost.git
```

### 2. Open the project folder

```bash
cd badminton-duration-catboost
```

### 3. Install the required libraries

Make sure Python is installed, then run:

```bash
pip install -r requirements.txt
```

### 4. Start the Flask application

```bash
python app.py
```

### 5. Open the application

Visit the following address in your browser:

```text
http://127.0.0.1:5000
```

You can now enter the match details and generate a duration prediction.

**Note:** The saved model and lookup files inside the `artifacts` folder are required to run the application. You do not need to retrain the model every time you start Flask.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas & NumPy | Data processing and numerical operations |
| CatBoost | Machine Learning model |
| Scikit-learn | Model evaluation and preprocessing utilities |
| Flask | Backend and API development |
| HTML, CSS & JavaScript | Frontend development |
| Pickle | Saving supporting lookup data |

## Future Improvements

- Improve prediction accuracy by exploring additional match-related features.
- Experiment with other regression algorithms and compare their performance.
- Include more recent badminton match data.
- Improve the model's ability to handle players with limited historical match records.
- Add prediction uncertainty or a possible duration range alongside the estimated duration.

---

*This project was developed to explore how Machine Learning can be applied to sports analytics and badminton match-duration estimation.*

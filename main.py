
import pandas as pd
import requests
import zipfile
from io import BytesIO
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def load_data():

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    z = zipfile.ZipFile(BytesIO(response.content))

    data = pd.read_csv(z.open("student-mat.csv"), sep=";")

    return data


def plot_data(data):

    # Distribution of final grades
    plt.figure(figsize=(8, 5))
    plt.hist(data["G3"], bins=15, edgecolor="black")
    plt.title("Distribution of Final Grades")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig("grade_distribution.png")
    plt.close()

    # Study time and average final grade
    study_grades = data.groupby("studytime")["G3"].mean()

    plt.figure(figsize=(8, 5))
    study_grades.plot(kind="bar")
    plt.title("Study Time vs Final Grade")
    plt.xlabel("Study Time")
    plt.ylabel("Average Final Grade")
    plt.tight_layout()
    plt.savefig("study_time_grades.png")
    plt.close()

    # Previous grade and final grade
    plt.figure(figsize=(8, 5))
    plt.scatter(data["G2"], data["G3"])
    plt.title("G2 Grade vs Final Grade")
    plt.xlabel("Second Period Grade (G2)")
    plt.ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig("g2_vs_g3.png")
    plt.close()


def prepare_data(data):

    X = data.drop("G3", axis=1)
    y = data["G3"]

    print("\nFeatures shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y


def create_preprocessor(X):

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first"
                ),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

    return preprocessor


def train_model(X_train, y_train, X_test, y_test):

    preprocessor = create_preprocessor(X_train)

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nLinear Regression Evaluation:")
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
    print("R2 Score:", r2_score(y_test, predictions))

    return model, predictions


def train_random_forest(X_train, y_train, X_test, y_test):

    preprocessor = create_preprocessor(X_train)

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nRandom Forest Evaluation:")
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
    print("R2 Score:", r2_score(y_test, predictions))

    return model, predictions


def compare_models(y_test, lr_predictions, rf_predictions):

    results = {
        "Model": ["Linear Regression", "Random Forest"],
        "MAE": [
            mean_absolute_error(y_test, lr_predictions),
            mean_absolute_error(y_test, rf_predictions)
        ],
        "RMSE": [
            mean_squared_error(y_test, lr_predictions) ** 0.5,
            mean_squared_error(y_test, rf_predictions) ** 0.5
        ],
        "R2 Score": [
            r2_score(y_test, lr_predictions),
            r2_score(y_test, rf_predictions)
        ]
    }

    results_df = pd.DataFrame(results)

    print("\nModel Comparison:")
    print(results_df.round(3))

    return results_df


def plot_predictions(y_test, predictions):

    plt.figure(figsize=(8, 5))

    plt.scatter(y_test, predictions)

    plt.plot(
        [0, 20],
        [0, 20],
        color="red",
        linestyle="--"
    )

    plt.title("Actual vs Predicted Grades")
    plt.xlabel("Actual Grades")
    plt.ylabel("Predicted Grades")

    plt.xlim(0, 20)
    plt.ylim(0, 20)

    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png")
    plt.close()


def select_best_model(comparison):

    best_model = comparison.loc[comparison["MAE"].idxmin()]

    print("\nBest Performing Model:")
    print(best_model["Model"])
    print("MAE:", round(best_model["MAE"], 3))

    return best_model["Model"]


def plot_feature_importance(model):

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": regressor.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTop 10 Important Features:")
    print(importance.head(10))

    plt.figure(figsize=(10, 6))

    plt.barh(
        importance.head(10)["Feature"],
        importance.head(10)["Importance"]
    )

    plt.title("Top 10 Important Features")
    plt.xlabel("Importance")
    plt.ylabel("Feature")

    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()

    return importance


def predict_new_student(model, X):

    new_student = X.iloc[[0]].copy()

    print("\nEnter Student Information:")

    age = int(input("Age: "))
    studytime = int(input("Study time (1-4): "))
    absences = int(input("Number of absences: "))
    G1 = float(input("First period grade (G1): "))
    G2 = float(input("Second period grade (G2): "))

    new_student.loc[:, "age"] = age
    new_student.loc[:, "studytime"] = studytime
    new_student.loc[:, "absences"] = absences
    new_student.loc[:, "G1"] = G1
    new_student.loc[:, "G2"] = G2

    prediction = model.predict(new_student)

    print(
        "\nPredicted Final Grade (G3):",
        round(prediction[0], 2)
    )


def main():

    data = load_data()

    print("Student Performance Dataset")
    print("Number of students:", len(data))
    print("Number of columns:", len(data.columns))

    print("\nFirst 5 rows:")
    print(data.head())

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nDuplicate rows:")
    print(data.duplicated().sum())

    print("\nGrade range check:")
    print("Minimum G1:", data["G1"].min())
    print("Maximum G1:", data["G1"].max())
    print("Minimum G2:", data["G2"].min())
    print("Maximum G2:", data["G2"].max())
    print("Minimum G3:", data["G3"].min())
    print("Maximum G3:", data["G3"].max())

    print("\nInvalid grades:")

    invalid_grades = data[
        (data["G1"] < 0) | (data["G1"] > 20) |
        (data["G2"] < 0) | (data["G2"] > 20) |
        (data["G3"] < 0) | (data["G3"] > 20)
    ]

    print(len(invalid_grades))

    print("\nNegative absences:")
    print((data["absences"] < 0).sum())

    print("\nBasic statistics:")
    print(data.describe())

    print("\nFinal grade distribution:")
    print(data["G3"].value_counts().sort_index())

    print("\nCorrelation with final grade:")
    print(
        data.corr(numeric_only=True)["G3"]
        .sort_values(ascending=False)
    )

    print("\nStudy time and final grade:")
    print(data.groupby("studytime")["G3"].mean())

    print("\nAbsences and final grade:")
    print(data.groupby("absences")["G3"].mean().head(10))

    print("\nAverage grade by internet access:")
    print(data.groupby("internet")["G3"].mean())

    print("\nAverage grade by school support:")
    print(data.groupby("schoolsup")["G3"].mean())

    print("\nAverage grade by family support:")
    print(data.groupby("famsup")["G3"].mean())

    print("\nAverage grade by extra classes:")
    print(data.groupby("paid")["G3"].mean())

    print("\nAverage grade by gender:")
    print(data.groupby("sex")["G3"].mean())

    print("\nAverage grade by school:")
    print(data.groupby("school")["G3"].mean())

    print("\nCreating visualizations...")
    plot_data(data)
    print("Charts saved successfully.")

    # Prepare features and target
    X, y = prepare_data(data)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining data size:", X_train.shape)
    print("Testing data size:", X_test.shape)

    # Train Linear Regression
    model, predictions = train_model(
        X_train,
        y_train,
        X_test,
        y_test
    )

    # Train Random Forest
    rf_model, rf_predictions = train_random_forest(
        X_train,
        y_train,
        X_test,
        y_test
    )

    # Compare models
    comparison = compare_models(
        y_test,
        predictions,
        rf_predictions
    )

    # Select the best model
    best_model_name = select_best_model(comparison)

    if best_model_name == "Linear Regression":
        best_model = model
        best_predictions = predictions
    else:
        best_model = rf_model
        best_predictions = rf_predictions

    # Plot predictions from the best model
    plot_predictions(y_test, best_predictions)

    print("Best model prediction chart saved successfully.")

    # Analyze Random Forest feature importance
    plot_feature_importance(rf_model)

    # Predict for a new student
    predict_new_student(best_model, X)


if __name__ == "__main__":
    main()
    

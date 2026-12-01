
import pandas as pd
import requests
import zipfile
from io import BytesIO

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"

    r = requests.get(url)
    z = zipfile.ZipFile(BytesIO(r.content))

    data = pd.read_csv(z.open("student-mat.csv"), sep=";")
    return data

def main():
    data = load_data()

    print("Student Performance Dataset")
    print("Number of students:", len(data))
    print("Number of columns:", len(data.columns))

    print("\nFirst 5 rows:")
    print(data.head())

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nBasic statistics:")
    print(data.describe())

    print("\nFinal grade distribution:")
    print(data["G3"].value_counts().sort_index())

    print("\nCorrelation with final grade:")
    print(data.corr(numeric_only=True)["G3"].sort_values(ascending=False))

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

if __name__ == "__main__":
    main()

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

    print("\nAverage final grade:")
    print(data["G3"].mean())

if __name__ == "__main__":
    main()

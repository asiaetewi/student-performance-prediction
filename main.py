
import pandas as pd
import requests
import zipfile
from io import BytesIO
import matplotlib.pyplot as plt

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"

    r = requests.get(url)
    z = zipfile.ZipFile(BytesIO(r.content))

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
    plt.savefig("g2_vs_g3.png")
    plt.close()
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

    print("\nCreating visualizations...")
    plot_data(data)
    print("Charts saved successfully.")

if __name__ == "__main__":
    main()

# Importing requerred modules

# #8FA6A3 #8294A6 #A8A08C #7FA08A

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Importing real datset

df = pd.read_csv("Data/Real_Dataset.csv")
df["Mohalla / Locality"] = (
    df["Mohalla / Locality"].str.strip().str.lower().replace({"dohorra": "doharra"})
)

# Overview and Observation of the dataset

print("First Few lines of dataset\n")
print(df.head())
print()

print("Basic info of the data\n")
df.info()
print()

print("Basic Statistics\n")
print(df.describe())
print()

print("Duplicates in dataset",df.duplicated().sum())
print()

print("Dropping useless columns")
df = df.drop(columns=["Title","Description","resolved","resolved_days"]) 
print("Done...")
print()

# Analysis

categories    = df["Category"].value_counts()
areas         = df["Mohalla / Locality"].value_counts()
subcategaries = df["Subcategory"].value_counts()
issue_age     = df["Approximate Issue Age"].value_counts()

print(f"Categaries Details\n\n{categories}")
print()

print(f"Most reported categary is {categories.idxmax()} with total {categories.max()} reports.",
      f"\nAnd in {categories.idxmax()} most reported subcategary is {subcategaries.idxmax()}")
print()

print(f"Areas Details\n\n{areas}\n")
print(f"Most reported area is {areas.idxmax()} with total {areas.max()} reports")
print()

print(f"Issue ages Details\n\n{issue_age}\n")
print(f"Most reported issue age is {issue_age.idxmax()} with total {issue_age.max()} reports")
print()

# Graphs

df["Submission Time"] = pd.to_datetime(
    df["Submission Time"],
    format="%H:%M:%S"
)

upload_hours = df["Submission Time"].dt.hour

colors = [
    "#52796F",  # Green
    "#4D6A8A",  # Blue
    "#8A6F5A",  # Brown
    "#7A6B8F",  # Purple
    "#A07C5B",  # Warm Tan
    "#5C7F8A"   # Teal 
]


plt.figure(figsize=(7, 7))

plt.pie(
    categories.values,
    labels=categories.index,
    colors=colors,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.75,
    wedgeprops={
        "edgecolor": "white",
        "linewidth": 2
    }
)

centre = plt.Circle((0, 0), 0.57, fc="white")
plt.gca().add_artist(centre)

plt.title("Reports by Category", fontsize=16, pad=20)

plt.tight_layout()

plt.savefig("Graphs/Pipe_Chart_Categary.png")
plt.close()

plt.figure(figsize=(21,10))

sns.barplot(x=areas.index, y=areas.values, color="#8FA6A3")

plt.title("Reports by Locality")
plt.xlabel("Category")
plt.ylabel("Number of Reports")

plt.savefig("Graphs/Bar_Graph_Areas.png")
plt.close()

plt.figure(figsize=(13, 10))

sns.barplot(x=issue_age.index,y=issue_age.values,color="#A8A08C")

plt.title("Distribution of Issue Age", fontsize=16, pad=15)
plt.xlabel("Issue Age")
plt.ylabel("Number of Reports")

plt.tight_layout()

plt.savefig("Graphs/Bar_Graph_IssueAge.png")
plt.close()

plt.figure(figsize=(10, 5))

sns.histplot(
    upload_hours,
    bins=8,
    binrange=(0, 24),
    color="#52796F",
    edgecolor="white",
    linewidth=1.2
)

plt.title("Distribution of Report Submission Time", fontsize=16, pad=15)
plt.xlabel("Time of Day")
plt.ylabel("Number of Reports")

plt.xticks(
    [1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5],
    ["12-3 AM", "3-6 AM", "6-9 AM", "9 AM-12 PM",
     "12-3 PM", "3-6 PM", "6-9 PM", "9 PM-12 AM"]
)

plt.tight_layout()

plt.savefig("Graphs/Histogram_Time.png")
plt.close()


# Insights


g1 = df.groupby(["Category", "Mohalla / Locality"]).size()
print("\nCategory × Locality:\n", g1)
print("MAX:", g1.idxmax(), g1.max())
print("MIN:", g1.idxmin(), g1.min())


g2 = df.groupby(["Approximate Issue Age", "Category"]).size()
print("\nIssue Age × Category:\n", g2)


g3 = df.groupby(["Mohalla / Locality", "Approximate Issue Age"]).size()
print("\nLocality × Issue Age:\n", g3)


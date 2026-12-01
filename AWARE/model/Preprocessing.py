# Importing requered modules

import pandas as pd

# Importing dataset

df = pd.read_csv("Data/aware_synthetic_reports.csv")

# Dropping unecessery columns

df = df.drop(columns = ["Title","Description","Report ID","Submission Date","Submission Time","Research User ID"])

# Preprocessing

df["resolved"] = df["resolved"].map({"yes":1,"no":0})

df["Approximate Issue Age"] = df["Approximate Issue Age"].map({
    "today":0,
    "4-7_days": 5,
    "1-4_weeks": 21,
    "1-3_days" : 2,
    "more_than_1_month" : 30
})

df["Total_Days_of_Issue"] = df["Approximate Issue Age"] + df["resolved_days"]
df["Target"] = 0

for i, row in df.iterrows():
    if row["resolved_days"] == -1:
        df.loc[i , "Target"] = 1

    if row["Total_Days_of_Issue"] > 45 and row["resolved"] == 1:
        df.loc[i , "Target"] = 1

    if row["Total_Days_of_Issue"] <= 45 and row["resolved"] == 1:
        df.loc[i , "Target"] = 0

df = df.drop(columns = ["Total_Days_of_Issue","resolved","resolved_days"])

# Making everything lowerase

df.columns = df.columns.str.strip().str.lower()

for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip().str.lower()

#Saving data

df.to_csv("Data/processed_dataset.csv", index=False)

print(df.isna().sum())
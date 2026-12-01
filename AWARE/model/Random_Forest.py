# Importing requered modules

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

# Importing dataset

df = pd.read_csv("Data/processed_dataset.csv")

# Assigning label and feature

X = df.drop(columns = ["target"])
y = df["target"]

# Splitting training and testing data

x_train,x_test,y_train,y_test = train_test_split(X,y,random_state=42,test_size=0.2)

# Making preprocessor and pipeline

preprocessor = ColumnTransformer( transformers= [
    (
        'cat', OneHotEncoder(handle_unknown='ignore'),X.select_dtypes(include="object").columns
    ),
    (
        'num', StandardScaler(),X.select_dtypes(include="number").columns
    )
])

pre_pipeline = Pipeline([("preprocessor",preprocessor),
                         ("model",RandomForestClassifier(max_depth=3,n_estimators=300))])

pre_pipeline.fit(x_train,y_train)

# Dumping and loading pipeline

joblib.dump(pre_pipeline,"model/prediction_random_forest.pkl")
loaded_pipeline = joblib.load("model/prediction_random_forest.pkl")

# Testing model

y_pred = loaded_pipeline.predict(x_test)

accuracy = accuracy_score(y_test,y_pred)

Cross_Validation = cross_val_score(loaded_pipeline,X,y,cv=5)

print("Accuracy score",round(accuracy,2))
print()

print("Cross validation\n",Cross_Validation)
print("Average :",round(Cross_Validation.mean(),2))

# Feature importance

# Feature Importance

Features = loaded_pipeline.named_steps["preprocessor"].get_feature_names_out()

Importance = loaded_pipeline.named_steps["model"].feature_importances_

df_Importance = pd.DataFrame({
    "feature": Features,
    "Importance": Importance
})

df_Importance = df_Importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=df_Importance.head(15),
    x="Importance",
    y="feature",
    color="#6B7A8C"
)

plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.savefig("Graphs/Feature_Importance.png")
plt.close()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, OneHotEncoder
df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())
print(df.tail())
print("Shape of dataset:", df.shape)
print("\nDataset Information:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
age_median = df["Age"].median()
print("Age Median:", age_median)
df["Age"] = df["Age"].fillna(age_median)
print("Missing Age values:", df["Age"].isnull().sum())
age_mean = df["Age"].mean()
df["Age"] = df["Age"].fillna(age_mean)
age_median = df["Age"].median()
df["Age"] = df["Age"].fillna(age_median)
df["Age"] = df["Age"].fillna(df["Age"].median())
embarked_mode = df["Embarked"].mode()[0]
print("Embarked Mode:", embarked_mode)
df["Embarked"] = df["Embarked"].fillna(embarked_mode)
print("Missing Embarked values:", df["Embarked"].isnull().sum())
df = df.drop(columns=["Cabin"])
print(df.columns)
print("\nMissing values after cleaning:")
print(df.isnull().sum())
label_encoder = LabelEncoder()
df["Sex"] = label_encoder.fit_transform(df["Sex"])
print(df[["Sex"]].head())
print(label_encoder.classes_)
one_hot_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

embarked_encoded = one_hot_encoder.fit_transform(
    df[["Embarked"]]
)
embarked_df = pd.DataFrame(
    embarked_encoded,
    columns=one_hot_encoder.get_feature_names_out(["Embarked"]),
    index=df.index
)
print(embarked_df.head())
df = df.drop(columns=["Embarked"])
df = pd.concat([df, embarked_df], axis=1)
print(df.head())
plt.figure(figsize=(8, 5))
sns.histplot(
    df["Age"],
    bins=30,
    kde=True
)
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.show()
plt.figure(figsize=(8, 5))
sns.histplot(
    df["Age"],
    bins=30,
    kde=True
)
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.savefig("age_distribution.png")
plt.show()
print("\nFinal Dataset:")
print(df.head())
print("\nFinal Shape:")
print(df.shape)
print("\nData Types:")
print(df.dtypes)
print("\nFinal Missing Values:")
print(df.isnull().sum())
df.to_csv("titanic_cleaned.csv", index=False)
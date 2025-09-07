import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# LOADING THE DATA ON WHICH ANALYSIS BEING CARRIED OUT AND CONVERTING TO DATAFRAME FOR BETTER UNDERSTANDING
train=pd.read_csv("C:\\Users\\sanja\Downloads\\train.csv")
dframe=pd.DataFrame(train)

# CHECKING NUMBER OF NULL VALUES IN GIVEN DATASET
print(dframe.isnull().sum())

# REPLACING NULL VALUES BY MEAN OF TOTAL AGE 
dframe["Age"].fillna(dframe["Age"].mean(),inplace=True)
print(dframe)

dframe["Embarked"].fillna(dframe["Embarked"].mode()[0],inplace=True)

#DELETING CABIN_COLUMN SINCE IT CONTAINS TOO MANY NULL VALUES 
dframe.drop(columns=["Cabin"],inplace=True)

#ENSURING THE ABOUT ABOVE OPERATIONS 
print(dframe.isnull().sum())

#DROPPING THE VALUES THAT ARE BEING REPEATED MAY THROUGH TYPOERROR PERMANENTLY
print(dframe.drop_duplicates(inplace=True))

#VIEWING THE FINAL RESULTANT DATA
print(dframe.info())
print(dframe.describe()) 


#DATA VISUALIZATION
sns.countplot(x="Survived",data=dframe)
plt.title("Passenger_Survival_Count")
plt.show()


sns.countplot(x="Survived",hue="Pclass",data=dframe)
plt.title("Survival_By_Class")
plt.show()

sns.countplot(x="Survived",hue="Age",data=dframe)
plt.title("Survival_By_Age")
plt.show()

sns.countplot(x="Survived",hue="Sex",data=dframe)
plt.title("Survival_By_Sex")
plt.show()


sns.histplot(dframe["Age"],bins=30,kde=True)
plt.title("Age_Distribution")
plt.show() 

corr = dframe.corr(numeric_only=True)

# Plot the heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heat map Of Titanic-Dataset")
plt.tight_layout()
plt.show() 

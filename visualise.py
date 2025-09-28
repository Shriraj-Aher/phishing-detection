# visualise.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("phishing.csv")

# Distribution of target
sns.countplot(x="CLASS_LABEL", data=df, palette="Set2")
plt.title("Distribution of Phishing vs Legit URLs")
plt.show()

# Correlation heatmap (first 20 features for readability)
plt.figure(figsize=(12,8))
sns.heatmap(df.iloc[:,1:21].corr(), cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap (subset)")
plt.show()

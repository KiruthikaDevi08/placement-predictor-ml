import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
sns.set_style("whitegrid")
sns.set_palette("Set2")
plt.rcParams["figure.figsize"] = (8,5)
df = pd.read_csv("placement_data.csv")

print(df.head())
print(df.shape)


print(df.isnull().sum())


X = df.drop("Placement", axis=1)
y = df["Placement"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model_lr = LogisticRegression()
model_lr.fit(X_train, y_train)

y_pred_lr = model_lr.predict(X_test)
y_prob_lr = model_lr.predict_proba(X_test)[:, 1]

accuracy_lr = accuracy_score(y_test, y_pred_lr)
roc_auc_lr = roc_auc_score(y_test, y_prob_lr)
cm_lr = confusion_matrix(y_test, y_pred_lr)

print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_lr)
print("ROC-AUC:", roc_auc_lr)
print("Confusion Matrix:\n", cm_lr)


model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)
y_prob_rf = model_rf.predict_proba(X_test)[:, 1]

accuracy_rf = accuracy_score(y_test, y_pred_rf)
roc_auc_rf = roc_auc_score(y_test, y_prob_rf)

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_rf)
print("ROC-AUC:", roc_auc_rf)


print("\n--- Model Comparison ---")
print("Logistic Regression Accuracy:", accuracy_lr)
print("Random Forest Accuracy:", accuracy_rf)
print("Logistic Regression ROC-AUC:", roc_auc_lr)
print("Random Forest ROC-AUC:", roc_auc_rf)

feature_importance = pd.Series(model_rf.feature_importances_, index=X.columns)
feature_importance = feature_importance.sort_values(ascending=False)

plt.figure()
feature_importance.plot(
    kind='barh',
    color='teal',
    edgecolor='black'
)

plt.title("Feature Importance (Random Forest)", fontsize=14, weight='bold')
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()

sns.boxplot(
    x="Placement",
    y="CGPA",
    data=df,
    palette=["#FF6B6B", "#4ECDC4"]
)
plt.title("Impact of CGPA on Placement", fontsize=14, weight='bold')
plt.xlabel("Placement (0 = Not Placed, 1 = Placed)")
plt.ylabel("CGPA")
plt.show()

plt.figure()

sns.countplot(
    x="Internships",
    hue="Placement",
    data=df,
    palette="Set2"
)

plt.title("Internship Count vs Placement", fontsize=14, weight='bold')
plt.xlabel("Number of Internships")
plt.ylabel("Count")

plt.show()

sns.boxplot(x="Placement", y="Skills", data=df, palette="pastel")
sns.stripplot(x="Placement", y="Skills", data=df, color="black", alpha=0.5)
plt.title("Skills vs Placement (Detailed View)", fontsize=14, weight='bold')
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="YlGnBu",
    linewidths=0.5,
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap", fontsize=14, weight='bold')
plt.show()

sns.countplot(
    x="Placement",
    data=df,
    palette=["#FF6B6B", "#4ECDC4"]
)
plt.title("Placement Distribution", fontsize=14, weight='bold')
plt.show()
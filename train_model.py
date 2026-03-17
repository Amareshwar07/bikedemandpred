import pandas as pd

# dataset read cheyyadam
data = pd.read_csv("data/hour.csv")

# first 5 rows print cheyyadam
print(data.head())
# target variable
y = data["cnt"]

# features
X = data.drop(["cnt","instant","dteday","casual","registered"], axis=1)

print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.ensemble import RandomForestRegressor

# model create cheyyadam
model = RandomForestRegressor()

# model train cheyyadam
model.fit(X_train, y_train)

print("Model training completed")
from sklearn.metrics import r2_score

# predictions
predictions = model.predict(X_test)

# accuracy measure
score = r2_score(y_test, predictions)

print("Model Accuracy:", score)
import joblib

# save model
joblib.dump(model, "bike_model.pkl")

print("Model saved successfully")
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("data/hour.csv")

# remove non-numeric columns
data = data.drop(["instant","dteday"], axis=1)

# correlation heatmap
sns.heatmap(data.corr(), annot=True)
plt.show()
import matplotlib.pyplot as plt

feature_importance.sort_values(by="Importance").plot(
    x="Feature",
    y="Importance",
    kind="barh"
)

plt.title("Feature Importance")
plt.show()
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(),
    "Gradient Boosting": GradientBoostingRegressor()
}

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    score = r2_score(y_test, preds)

    print(name, "R2 Score:", score)
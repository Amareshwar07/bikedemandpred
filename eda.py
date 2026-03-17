import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("data/hour.csv")

# remove non-numeric columns
data = data.drop(["instant","dteday"], axis=1)

# correlation heatmap
sns.heatmap(data.corr(), annot=True)
plt.show()
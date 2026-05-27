import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score

df = pd.read_csv("data/heart.csv")

print(df.head())

print("\nShape of Dataset :")
print(df.shape)

print("\nMissing Values :")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)

df.drop(
    columns=["Unnamed: 0"],
    inplace=True,
    errors="ignore"
)

plt.figure(figsize=(14,10))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.show()

selected_features = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca",
    "thal"
]

X = df[selected_features]

y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

pre_pruning_params = {

    "criterion": ["gini", "entropy"],

    "max_depth": [3,5,7,9],

    "min_samples_split": [2,5,10],

    "min_samples_leaf": [1,2,4]
}

grid_search = GridSearchCV(

    DecisionTreeClassifier(),

    pre_pruning_params,

    cv=5
)

grid_search.fit(X_train, y_train)

pre_pruning_model = grid_search.best_estimator_

pre_pred = pre_pruning_model.predict(X_test)

pre_accuracy = accuracy_score(
    y_test,
    pre_pred
)

print("\nPre Pruning Accuracy :")
print(pre_accuracy)

print("\nBest Parameters :")
print(grid_search.best_params_)

dt = DecisionTreeClassifier(
    random_state=42
)

dt.fit(X_train, y_train)

path = dt.cost_complexity_pruning_path(
    X_train,
    y_train
)

ccp_alphas = path.ccp_alphas

models = []

for alpha in ccp_alphas:

    model = DecisionTreeClassifier(
        ccp_alpha=alpha
    )

    model.fit(X_train, y_train)

    models.append(model)

accuracy_scores = []

for model in models:

    y_pred = model.predict(X_test)

    score = accuracy_score(
        y_test,
        y_pred
    )

    accuracy_scores.append(score)

best_model_index = accuracy_scores.index(
    max(accuracy_scores)
)

post_pruning_model = models[best_model_index]

post_pred = post_pruning_model.predict(
    X_test
)

post_accuracy = accuracy_score(
    y_test,
    post_pred
)

print("\nPost Pruning Accuracy :")
print(post_accuracy)

pickle.dump(
    pre_pruning_model,
    open(
        "models/prepruning_model.pkl",
        "wb"
    )
)

pickle.dump(
    post_pruning_model,
    open(
        "models/postpruning_model.pkl",
        "wb"
    )
)

print("\nModels Saved Successfully")
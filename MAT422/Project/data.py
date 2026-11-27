from ucimlrepo import fetch_ucirepo 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

def table3(a,b,c):
    print(f"{a:^10}|{b:^10}|{c:^10}")


# fetch dataset 
heart_disease = fetch_ucirepo(id=45) 
  
# data (as pandas dataframes) 
features = heart_disease.data.features 
targets = heart_disease.data.targets
y = targets["num"]

print(targets)

# metadata 
print(heart_disease.metadata)
  
# variable information 
print(heart_disease.variables) 

fig = plt.figure(figsize=(6,4))
gs = fig.add_gridspec(3,5)
corrs = {}
i = 0
table3("name", "size", "corrcoef")
for name in features:
    feature = features[name]
    feature = feature.to_numpy() 
    filtered_y = y[~np.isnan(feature)]
    feature = feature[~np.isnan(feature)]
    X = np.column_stack([np.ones_like(feature),feature])
    beta, *_ = np.linalg.lstsq(X, filtered_y)
    predicted_y = X @ beta
    residuals = filtered_y - predicted_y
    rmse = np.sqrt(np.mean(residuals**2))
    corr = np.corrcoef(feature, filtered_y)[0,1]
    corrs[name] = corr
    table3(name, feature.size, corr)
    xpos = i % 5
    ypos = i // 5
    if ypos == 2:
        xpos += 1
    i += 1
    ax = fig.add_subplot(gs[ypos, xpos])
    ax.grid(True, alpha = 0.3)
    ax.scatter(feature,filtered_y,color="tab:blue")
    ax.plot(feature, predicted_y, "r")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Linear Regression for {name}")
    ax.annotate(f"RMSE: {rmse}", (np.min(feature),3.5))
plt.show()

print()

X = features.to_numpy()
print(X[:,0].size)
nans = np.ones(X[:,0].size)

for name in features:
    feature = features[name]
    feature = feature.to_numpy()
    nans += feature

classified_y = y > 0

filtered_y = classified_y[~np.isnan(nans)]
filtered_X = X[~np.isnan(nans)]

model = LogisticRegression(max_iter=1000000)
model.fit(filtered_X, filtered_y)
pred = model.predict(filtered_X)
proba = model.predict_proba(filtered_X)[:, 1]

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Training accuracy:", accuracy_score(filtered_y, pred))
print("Confusion matrix:")
print(confusion_matrix(filtered_y, pred))

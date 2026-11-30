from ucimlrepo import fetch_ucirepo 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score

def table3(a,b,c):
    print(f"{a:^10}|{b:^10}|{c:^10}")

def table7(a,b,c,d,e,f,g):
    print(f"{a:^10}|{b:^10}|{c:^10}|{d:^10}|{e:^10}|{f:^10}|{g:^10}")

rng = np.random.default_rng(514)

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
print(type(heart_disease.variables))

plt.hist(y.to_numpy().astype(np.int64), [-0.5,0.5,1.5,2.5,3.5,4.5], rwidth=0.8)
a = [0,0,0,0,0]
for y_ in y:
    a[int(y_)] += 1
print(a)
for i in range(5):
    plt.annotate(f"{a[i]}",(i,a[i]+0.5),ha="center")
plt.show()


fig = plt.figure(figsize=(6,4))
gs = fig.add_gridspec(3,2)
corrs = np.ones((14,14))
i = 0
j = 0
table3("name", "size", "RMSE")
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
    table3(name, feature.size, rmse)
    corrs[i,13] = corr
    corrs[13,i] = corr
    flag = heart_disease.variables["type"][i] != "Categorical"
    xpos = j % 2
    ypos = j // 2
    i += 1
    if not flag: continue
    j += 1
    ax = fig.add_subplot(gs[ypos, xpos])
    ax.grid(True, alpha = 0.3)
    ax.scatter(feature,filtered_y,color="tab:blue" if flag else "tab:red", alpha=0.2)
    ax.plot(feature, predicted_y, "r")
    if not flag: ax.set_facecolor("tab:orange")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Linear Regression for {name}")
    #ax.annotate(f"RMSE: {rmse}", (np.min(feature),3.5))
plt.show()

i = 0
for name0 in features:
    feature0 = features[name0]
    feature0 = feature0.to_numpy() 
    j = 0
    for name1 in features:
        feature1 = features[name1]
        feature1 = feature1.to_numpy() 
        index = ~np.isnan(feature0) & ~np.isnan(feature1)
        corr = np.corrcoef(feature1[index], feature0[index])[0,1]
        corrs[i,j] = corr
        j += 1
    i += 1

plt.imshow(corrs)
for i in range(14):
    for j in range(14):
        plt.text(j,i, f"{corrs[i,j]:.2f}", ha="center", va="center")
ticks = np.arange(0,14,1)
names = features.columns.tolist()
names.append("num")
print(names)
plt.xticks(ticks,labels=names)
plt.yticks(ticks,labels=names)
plt.show()

fix = np.arange(0,14,1,dtype=np.int64)
filter_b = heart_disease.variables["type"][fix] != "Categorical"
corrected_corrs = corrs[filter_b]
corrected_corrs = corrected_corrs.T[filter_b].T

plt.imshow(corrected_corrs)
for i in range(corrected_corrs[0].size):
    for j in range(corrected_corrs[0].size):
        plt.text(j,i, f"{corrected_corrs[i,j]:.2f}", ha="center", va="center")
ticks = np.arange(0,corrected_corrs[0].size,1)
names = features.columns.tolist()
names.append("num")
names = np.array(names)[filter_b]
plt.xticks(ticks,labels=names)
plt.yticks(ticks,labels=names)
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

prefiltered_y = classified_y[~np.isnan(nans)]
prefiltered_X = X[~np.isnan(nans)]

filter_a = np.linspace(0,1,prefiltered_X[:,0].size)

average_confusion = np.zeros((2,2))
confusions = []
average_accuracy = 0
average_precision = 0
accuracies = []
precisions = []
results = []
n = 10

table7("regression", "TN", "FP", "FN", "TP", "accuracy", "precision")
for k in range(n):
    rng.shuffle(filter_a)
    filtered_X = prefiltered_X[filter_a > .3]
    filtered_y = prefiltered_y[filter_a > .3]
    test_X = prefiltered_X[filter_a <= .3]
    test_y = prefiltered_y[filter_a <= .3]
    model = LogisticRegression(max_iter=10000)
    model.fit(filtered_X, filtered_y)
    pred = model.predict(test_X)
    proba = model.predict_proba(test_X)[:, 1]

    accuracy = accuracy_score(test_y, pred)
    average_accuracy += accuracy
    accuracies.append(accuracy)
    precision = precision_score(test_y, pred)
    average_precision += precision
    precisions.append(precision)
    confusion = confusion_matrix(test_y, pred)
    average_confusion += confusion
    confusions.append(confusion)
    results.append(confusion.ravel())

    
    table7(f"model #{k}", confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1], accuracy, precision)
    #print("Set ", k)
    #print("Coefficients:", model.coef_)
    #print("Intercept:", model.intercept_)
    #print("Training accuracy:", accuracy)
    #print("Confusion matrix:")
    #print(confusion)
    #print()

average_accuracy /= n
average_precision /= n
average_confusion /= n

print("Training accuracy:", average_accuracy)
print("Training precision:", average_precision)
print("Confusion matrix:")
print(average_confusion)

category_names = ['True Negative', 'False Positive',
                  'False Negative', 'True Positive']

labels = [f"Regression {i+1}" for i in range(len(confusions))]
data = np.array(list(results))
data_cum = data.cumsum(axis=1)
category_colors = plt.colormaps['RdYlGn'](
    np.linspace(0.15, 0.85, data.shape[1]))

fig, ax = plt.subplots(figsize=(9.2, 5))
ax.invert_yaxis()
ax.xaxis.set_visible(False)
ax.set_xlim(0, np.sum(data, axis=1).max())

for i, (colname, color) in enumerate(zip(category_names, category_colors)):
    widths = data[:, i]
    starts = data_cum[:, i] - widths
    rects = ax.barh(labels, widths, left=starts, height=0.5,
                    label=colname, color=color)

    r, g, b, _ = color
    text_color = 'white' if r * g * b < 0.5 else 'darkgrey'
    ax.bar_label(rects, label_type='center', color=text_color)
ax.legend(ncols=len(category_names), bbox_to_anchor=(0, 1),
            loc='lower left', fontsize='small')
plt.show()
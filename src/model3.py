import pandas as pd

df=pd.read_csv("data/data.csv")

df['Gender']=df['Gender'].map({'Male':0,'Female':1})
# X = df[['Age','Income','Gender']]
# add some data

df['Income_per_age']=df['Income']/df['Age']
df['Age_Group']=pd.cut(df['Age'],bins=[0,25,40,60],labels=[0,1,2])
df['High_Income']=(df['Income']>70000).astype(int)
X=df[['Age','Income','Gender','Income_per_age','Age_Group','High_Income']]


y = df['Purchased']

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)

from sklearn.tree import DecisionTreeClassifier
dt_model=DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train,y_train)
dt_pred=dt_model.predict(X_test)

from sklearn.ensemble import RandomForestClassifier
rf_model=RandomForestClassifier(n_estimators=100,random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

from sklearn.metrics import accuracy_score
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))

from sklearn.metrics import confusion_matrix
print("Confusion Matrix (RF):")
print(confusion_matrix(y_test, rf_pred))
features = X.columns
importance = rf_model.feature_importances_
for f, i in zip(features, importance):
    print(f, ":", i)

# s1
from sklearn.model_selection import GridSearchCV
# s2
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10]
}
# s3 apply grid search
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(random_state=42)
grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy'
)
grid.fit(X_train, y_train)
# s4
print("Best Parameters:", grid.best_params_)
# s5
best_model = grid.best_estimator_
pred = best_model.predict(X_test)
from sklearn.metrics import accuracy_score
print("Tuned Accuracy:", accuracy_score(y_test, pred))




from sklearn.metrics import confusion_matrix
import matplotlib.pylab as plt
import seaborn as sns
conf_matrix=confusion_matrix(y_test,rf_pred)


# 7. Visualize Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Random forest (Случайный лес)

## Задание 1. Обучите классификатор Random Forest для решения задачи бинарной классификации: для каждого человека научиться предсказывать, выживет ли он при крушении Титаника.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
%matplotlib inline

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(URL)
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>PassengerId</th>
      <th>Survived</th>
      <th>Pclass</th>
      <th>Name</th>
      <th>Sex</th>
      <th>Age</th>
      <th>SibSp</th>
      <th>Parch</th>
      <th>Ticket</th>
      <th>Fare</th>
      <th>Cabin</th>
      <th>Embarked</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>0</td>
      <td>3</td>
      <td>Braund, Mr. Owen Harris</td>
      <td>male</td>
      <td>22.0</td>
      <td>1</td>
      <td>0</td>
      <td>A/5 21171</td>
      <td>7.2500</td>
      <td>NaN</td>
      <td>S</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>1</td>
      <td>1</td>
      <td>Cumings, Mrs. John Bradley (Florence Briggs Th...</td>
      <td>female</td>
      <td>38.0</td>
      <td>1</td>
      <td>0</td>
      <td>PC 17599</td>
      <td>71.2833</td>
      <td>C85</td>
      <td>C</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>1</td>
      <td>3</td>
      <td>Heikkinen, Miss. Laina</td>
      <td>female</td>
      <td>26.0</td>
      <td>0</td>
      <td>0</td>
      <td>STON/O2. 3101282</td>
      <td>7.9250</td>
      <td>NaN</td>
      <td>S</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>1</td>
      <td>1</td>
      <td>Futrelle, Mrs. Jacques Heath (Lily May Peel)</td>
      <td>female</td>
      <td>35.0</td>
      <td>1</td>
      <td>0</td>
      <td>113803</td>
      <td>53.1000</td>
      <td>C123</td>
      <td>S</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>0</td>
      <td>3</td>
      <td>Allen, Mr. William Henry</td>
      <td>male</td>
      <td>35.0</td>
      <td>0</td>
      <td>0</td>
      <td>373450</td>
      <td>8.0500</td>
      <td>NaN</td>
      <td>S</td>
    </tr>
  </tbody>
</table>
</div>



### Производим разведовательный анализ данных


```python
print("Размер датасета:", df.shape)
print("\nТипы признаков:")
df.info()

print("\nПропуски по столбцам:")
print(df.isnull().sum())

df.describe(include="all")
```

    Размер датасета: (891, 12)
    
    Типы признаков:
    <class 'pandas.DataFrame'>
    RangeIndex: 891 entries, 0 to 890
    Data columns (total 12 columns):
     #   Column       Non-Null Count  Dtype  
    ---  ------       --------------  -----  
     0   PassengerId  891 non-null    int64  
     1   Survived     891 non-null    int64  
     2   Pclass       891 non-null    int64  
     3   Name         891 non-null    str    
     4   Sex          891 non-null    str    
     5   Age          714 non-null    float64
     6   SibSp        891 non-null    int64  
     7   Parch        891 non-null    int64  
     8   Ticket       891 non-null    str    
     9   Fare         891 non-null    float64
     10  Cabin        204 non-null    str    
     11  Embarked     889 non-null    str    
    dtypes: float64(2), int64(5), str(5)
    memory usage: 83.7 KB
    
    Пропуски по столбцам:
    PassengerId      0
    Survived         0
    Pclass           0
    Name             0
    Sex              0
    Age            177
    SibSp            0
    Parch            0
    Ticket           0
    Fare             0
    Cabin          687
    Embarked         2
    dtype: int64





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>PassengerId</th>
      <th>Survived</th>
      <th>Pclass</th>
      <th>Name</th>
      <th>Sex</th>
      <th>Age</th>
      <th>SibSp</th>
      <th>Parch</th>
      <th>Ticket</th>
      <th>Fare</th>
      <th>Cabin</th>
      <th>Embarked</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>891.000000</td>
      <td>891.000000</td>
      <td>891.000000</td>
      <td>891</td>
      <td>891</td>
      <td>714.000000</td>
      <td>891.000000</td>
      <td>891.000000</td>
      <td>891</td>
      <td>891.000000</td>
      <td>204</td>
      <td>889</td>
    </tr>
    <tr>
      <th>unique</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>891</td>
      <td>2</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>681</td>
      <td>NaN</td>
      <td>147</td>
      <td>3</td>
    </tr>
    <tr>
      <th>top</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>Braund, Mr. Owen Harris</td>
      <td>male</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>347082</td>
      <td>NaN</td>
      <td>G6</td>
      <td>S</td>
    </tr>
    <tr>
      <th>freq</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1</td>
      <td>577</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>7</td>
      <td>NaN</td>
      <td>4</td>
      <td>644</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>446.000000</td>
      <td>0.383838</td>
      <td>2.308642</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>29.699118</td>
      <td>0.523008</td>
      <td>0.381594</td>
      <td>NaN</td>
      <td>32.204208</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>std</th>
      <td>257.353842</td>
      <td>0.486592</td>
      <td>0.836071</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>14.526497</td>
      <td>1.102743</td>
      <td>0.806057</td>
      <td>NaN</td>
      <td>49.693429</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>min</th>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.420000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>NaN</td>
      <td>0.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>223.500000</td>
      <td>0.000000</td>
      <td>2.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>20.125000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>NaN</td>
      <td>7.910400</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>446.000000</td>
      <td>0.000000</td>
      <td>3.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>28.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>NaN</td>
      <td>14.454200</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>668.500000</td>
      <td>1.000000</td>
      <td>3.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>38.000000</td>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>NaN</td>
      <td>31.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>max</th>
      <td>891.000000</td>
      <td>1.000000</td>
      <td>3.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>80.000000</td>
      <td>8.000000</td>
      <td>6.000000</td>
      <td>NaN</td>
      <td>512.329200</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>



### Формируем обучающую и тестовую выборки


```python
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['Survived']
)

age_median     = train_df['Age'].median()
fare_median    = train_df['Fare'].median()
embarked_mode  = train_df['Embarked'].mode()[0]

print("train:", train_df.shape, " test:", test_df.shape)
```

    train: (712, 12)  test: (179, 12)


### Feature Engineering


```python
FEATURES = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
            'Fare', 'Embarked', 'FamilySize', 'IsAlone', 'Title']

TITLE_MAP = {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3}

def preprocess(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d['Age']      = d['Age'].fillna(age_median)
    d['Fare']     = d['Fare'].fillna(fare_median)
    d['Embarked'] = d['Embarked'].fillna(embarked_mode)
    d['Sex']      = d['Sex'].map({'male': 0, 'female': 1})
    d['Embarked'] = d['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    d['FamilySize'] = d['SibSp'] + d['Parch'] + 1
    d['IsAlone']    = (d['FamilySize'] == 1).astype(int)
    d['Title']      = (d['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
                                     .map(TITLE_MAP).fillna(4).astype(int))
    return d

train_p = preprocess(train_df)
test_p  = preprocess(test_df)

X_train, y_train = train_p[FEATURES], train_p['Survived']
X_test,  y_test  = test_p[FEATURES],  test_p['Survived']

print("X_train:", X_train.shape, " X_test:", X_test.shape)
X_train.head()
```

    X_train: (712, 10)  X_test: (179, 10)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Pclass</th>
      <th>Sex</th>
      <th>Age</th>
      <th>SibSp</th>
      <th>Parch</th>
      <th>Fare</th>
      <th>Embarked</th>
      <th>FamilySize</th>
      <th>IsAlone</th>
      <th>Title</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>692</th>
      <td>3</td>
      <td>0</td>
      <td>28.5</td>
      <td>0</td>
      <td>0</td>
      <td>56.4958</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>481</th>
      <td>2</td>
      <td>0</td>
      <td>28.5</td>
      <td>0</td>
      <td>0</td>
      <td>0.0000</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>527</th>
      <td>1</td>
      <td>0</td>
      <td>28.5</td>
      <td>0</td>
      <td>0</td>
      <td>221.7792</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>855</th>
      <td>3</td>
      <td>1</td>
      <td>18.0</td>
      <td>0</td>
      <td>1</td>
      <td>9.3500</td>
      <td>0</td>
      <td>2</td>
      <td>0</td>
      <td>2</td>
    </tr>
    <tr>
      <th>801</th>
      <td>2</td>
      <td>1</td>
      <td>31.0</td>
      <td>1</td>
      <td>1</td>
      <td>26.2500</td>
      <td>0</td>
      <td>3</td>
      <td>0</td>
      <td>2</td>
    </tr>
  </tbody>
</table>
</div>



### Построение базовой модели


```python
from sklearn.ensemble import RandomForestClassifier

rf_base = RandomForestClassifier(random_state=42)
rf_base.fit(X_train, y_train)

y_pred_base = rf_base.predict(X_test)
print("Базовая точность:", rf_base.score(X_test, y_test))
```

    Базовая точность: 0.8268156424581006


### Оценка точности модели
### Функция визуализации матрицы ошибок и отчёта классификации


```python
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

def evaluate(y_pred, y_test, title=""):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ConfusionMatrixDisplay(cm, display_labels=['Погиб', 'Выжил']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(title or "Матрица ошибок")
    plt.tight_layout(); plt.show()
    print(classification_report(y_test, y_pred, target_names=['Погиб', 'Выжил']))
```

### Оцените точность модели


```python
evaluate(y_pred_base, y_test, title="Базовая модель Random Forest")
```


    
![png](output_14_0.png)
    


                  precision    recall  f1-score   support
    
           Погиб       0.85      0.87      0.86       110
           Выжил       0.79      0.75      0.77        69
    
        accuracy                           0.83       179
       macro avg       0.82      0.81      0.82       179
    weighted avg       0.83      0.83      0.83       179
    


### Настройка гиперпараметров
### RandomSearchCV


```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

param_dist = {
    'n_estimators':      randint(100, 500),
    'max_depth':         randint(3, 25),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf':  randint(1, 10),
    'max_features':      ['sqrt', 'log2', None],
    'bootstrap':         [True, False],
}

rs = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=50, cv=5, scoring='accuracy',
    random_state=42, n_jobs=-1, verbose=1
)
rs.fit(X_train, y_train)

print("Лучшие параметры (RandomSearch):", rs.best_params_)
print("Лучший CV-score:", rs.best_score_)
```

    Fitting 5 folds for each of 50 candidates, totalling 250 fits
    Лучшие параметры (RandomSearch): {'bootstrap': False, 'max_depth': 3, 'max_features': 'log2', 'min_samples_leaf': 5, 'min_samples_split': 17, 'n_estimators': 483}
    Лучший CV-score: 0.8287008765882005


### GridSearchCV


```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators':      [100, 200, 300],
    'max_depth':         [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 2, 4],
}

gs = GridSearchCV(
    RandomForestClassifier(random_state=42, **{k: v for k, v in rs.best_params_.items()
                                                if k not in ['n_estimators','max_depth','min_samples_split','min_samples_leaf']}),
    param_grid=param_grid,
    cv=5, scoring='accuracy', n_jobs=-1, verbose=1
)
gs.fit(X_train, y_train)

print("Лучшие параметры (GridSearch):", gs.best_params_)
print("Лучший CV-score:", gs.best_score_)
```

    Fitting 5 folds for each of 108 candidates, totalling 540 fits
    Лучшие параметры (GridSearch): {'max_depth': 15, 'min_samples_leaf': 4, 'min_samples_split': 2, 'n_estimators': 100}
    Лучший CV-score: 0.8245346203092682


### Оценка лучшей модели


```python
best_rf = gs.best_estimator_
y_pred_best = best_rf.predict(X_test)

print("Accuracy лучшей модели на тесте:", best_rf.score(X_test, y_test))
evaluate(y_pred_best, y_test, title="Лучшая модель Random Forest")

imp = pd.Series(best_rf.feature_importances_, index=FEATURES).sort_values()
imp.plot(kind='barh', figsize=(7,4), color='teal')
plt.title('Важность признаков')
plt.show()
```

    Accuracy лучшей модели на тесте: 0.8268156424581006



    
![png](output_20_1.png)
    


                  precision    recall  f1-score   support
    
           Погиб       0.83      0.90      0.86       110
           Выжил       0.82      0.71      0.76        69
    
        accuracy                           0.83       179
       macro avg       0.82      0.81      0.81       179
    weighted avg       0.83      0.83      0.82       179
    



    
![png](output_20_3.png)
    


## Задание 2. Сравнение с другими классификаторами


```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score

models = {
    'RandomForest (best)': best_rf,
    'LogisticRegression': Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(max_iter=1000))]),
    'DecisionTree':       DecisionTreeClassifier(max_depth=6, random_state=42),
    'KNN (k=7)':          Pipeline([('sc', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=7))]),
    'SVM (RBF)':          Pipeline([('sc', StandardScaler()), ('m', SVC())]),
    'GradientBoosting':   GradientBoostingClassifier(random_state=42),
    'GaussianNB':         GaussianNB(),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({
        'model': name,
        'accuracy': accuracy_score(y_test, pred),
        'f1':       f1_score(y_test, pred),
    })

res_df = pd.DataFrame(results).sort_values('accuracy', ascending=False).reset_index(drop=True)
res_df
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>accuracy</th>
      <th>f1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DecisionTree</td>
      <td>0.832402</td>
      <td>0.772727</td>
    </tr>
    <tr>
      <th>1</th>
      <td>RandomForest (best)</td>
      <td>0.826816</td>
      <td>0.759690</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SVM (RBF)</td>
      <td>0.821229</td>
      <td>0.750000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>LogisticRegression</td>
      <td>0.810056</td>
      <td>0.742424</td>
    </tr>
    <tr>
      <th>4</th>
      <td>KNN (k=7)</td>
      <td>0.804469</td>
      <td>0.740741</td>
    </tr>
    <tr>
      <th>5</th>
      <td>GradientBoosting</td>
      <td>0.804469</td>
      <td>0.720000</td>
    </tr>
    <tr>
      <th>6</th>
      <td>GaussianNB</td>
      <td>0.804469</td>
      <td>0.751773</td>
    </tr>
  </tbody>
</table>
</div>




```python
res_df.set_index('model')[['accuracy', 'f1']].plot(
    kind='barh', figsize=(8, 5), title='Сравнение классификаторов', xlim=(0.6, 0.9)
)
plt.tight_layout(); plt.show()

print("Лучшая модель по accuracy:", res_df.iloc[0]['model'])
```


    
![png](output_23_0.png)
    


    Лучшая модель по accuracy: DecisionTree



```python

```

# Ансамблевые методы в машинном обучении¶

## Задание 1: Классификация лиц из набора данных Olivetti Faces с помощью алгоритмов градиентного бустинга


```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show();
```

    downloading Olivetti faces from https://ndownloader.figshare.com/files/5976027 to /home/boynxtd00r/scikit_learn_data



    
![png](output_2_1.png)
    



```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import time

n_samples = images.shape[0]
X = images.reshape((n_samples, -1)) / 255.0
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = {
    'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
    'XGBoost': XGBClassifier(random_state=42, n_jobs=-1, eval_metric='mlogloss', verbosity=0),
    'GradientBoosting': GradientBoostingClassifier(random_state=42)
}

results = {}

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {'accuracy': acc, 'train_time': train_time}
    
    print(f"=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Время обучения: {train_time:.2f} сек")
    print("Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
    ax.set_title(f'Матрица ошибок: {name}')
    plt.tight_layout()
    plt.show()

print("\n=== Сравнение моделей ===")
for name, res in results.items():
    print(f"{name}: accuracy={res['accuracy']:.4f}, время={res['train_time']:.2f} сек")
```

    === LightGBM ===
    Accuracy: 0.7917
    Время обучения: 48.61 сек
    Classification report:
                  precision    recall  f1-score   support
    
               0       0.75      1.00      0.86         3
               1       1.00      1.00      1.00         3
               2       1.00      0.67      0.80         3
               3       0.75      1.00      0.86         3
               4       0.67      0.67      0.67         3
               5       0.75      1.00      0.86         3
               6       1.00      0.67      0.80         3
               7       1.00      0.67      0.80         3
               8       1.00      0.67      0.80         3
               9       0.50      0.33      0.40         3
              10       0.67      0.67      0.67         3
              11       1.00      1.00      1.00         3
              12       0.50      0.33      0.40         3
              13       1.00      1.00      1.00         3
              14       0.60      1.00      0.75         3
              15       0.67      0.67      0.67         3
              16       0.75      1.00      0.86         3
              17       0.75      1.00      0.86         3
              18       1.00      0.67      0.80         3
              19       1.00      0.67      0.80         3
              20       0.50      0.67      0.57         3
              21       1.00      1.00      1.00         3
              22       1.00      0.33      0.50         3
              23       1.00      1.00      1.00         3
              24       1.00      0.67      0.80         3
              25       1.00      0.33      0.50         3
              26       1.00      1.00      1.00         3
              27       1.00      0.67      0.80         3
              28       0.60      1.00      0.75         3
              29       0.60      1.00      0.75         3
              30       1.00      1.00      1.00         3
              31       0.75      1.00      0.86         3
              32       1.00      1.00      1.00         3
              33       1.00      1.00      1.00         3
              34       1.00      0.33      0.50         3
              35       0.67      0.67      0.67         3
              36       0.75      1.00      0.86         3
              37       0.50      1.00      0.67         3
              38       1.00      0.67      0.80         3
              39       0.67      0.67      0.67         3
    
        accuracy                           0.79       120
       macro avg       0.83      0.79      0.78       120
    weighted avg       0.83      0.79      0.78       120
    



    
![png](output_3_1.png)
    


    === XGBoost ===
    Accuracy: 0.8333
    Время обучения: 53.32 сек
    Classification report:
                  precision    recall  f1-score   support
    
               0       0.75      1.00      0.86         3
               1       1.00      0.67      0.80         3
               2       0.75      1.00      0.86         3
               3       0.67      0.67      0.67         3
               4       1.00      1.00      1.00         3
               5       1.00      1.00      1.00         3
               6       1.00      0.67      0.80         3
               7       1.00      0.67      0.80         3
               8       0.67      0.67      0.67         3
               9       1.00      0.33      0.50         3
              10       1.00      0.67      0.80         3
              11       1.00      1.00      1.00         3
              12       1.00      0.67      0.80         3
              13       1.00      1.00      1.00         3
              14       0.75      1.00      0.86         3
              15       0.60      1.00      0.75         3
              16       1.00      0.67      0.80         3
              17       0.67      0.67      0.67         3
              18       1.00      1.00      1.00         3
              19       1.00      0.67      0.80         3
              20       0.75      1.00      0.86         3
              21       1.00      1.00      1.00         3
              22       1.00      1.00      1.00         3
              23       1.00      1.00      1.00         3
              24       1.00      1.00      1.00         3
              25       1.00      0.33      0.50         3
              26       1.00      1.00      1.00         3
              27       0.50      0.67      0.57         3
              28       1.00      0.67      0.80         3
              29       0.60      1.00      0.75         3
              30       1.00      1.00      1.00         3
              31       0.67      0.67      0.67         3
              32       1.00      1.00      1.00         3
              33       1.00      1.00      1.00         3
              34       1.00      1.00      1.00         3
              35       0.67      0.67      0.67         3
              36       0.75      1.00      0.86         3
              37       0.67      0.67      0.67         3
              38       0.75      1.00      0.86         3
              39       0.50      0.67      0.57         3
    
        accuracy                           0.83       120
       macro avg       0.87      0.83      0.83       120
    weighted avg       0.87      0.83      0.83       120
    



    
![png](output_3_3.png)
    


    === GradientBoosting ===
    Accuracy: 0.5167
    Время обучения: 910.97 сек
    Classification report:
                  precision    recall  f1-score   support
    
               0       0.50      0.33      0.40         3
               1       0.67      0.67      0.67         3
               2       0.25      0.33      0.29         3
               3       0.50      0.33      0.40         3
               4       0.67      0.67      0.67         3
               5       1.00      1.00      1.00         3
               6       1.00      0.67      0.80         3
               7       1.00      0.33      0.50         3
               8       1.00      0.67      0.80         3
               9       0.33      0.33      0.33         3
              10       1.00      0.33      0.50         3
              11       1.00      0.67      0.80         3
              12       0.67      0.67      0.67         3
              13       1.00      0.67      0.80         3
              14       0.50      0.33      0.40         3
              15       0.50      0.33      0.40         3
              16       0.33      0.33      0.33         3
              17       0.25      0.33      0.29         3
              18       1.00      1.00      1.00         3
              19       1.00      0.67      0.80         3
              20       0.00      0.00      0.00         3
              21       1.00      0.67      0.80         3
              22       0.50      0.67      0.57         3
              23       0.60      1.00      0.75         3
              24       0.50      0.67      0.57         3
              25       0.09      0.67      0.15         3
              26       0.00      0.00      0.00         3
              27       0.00      0.00      0.00         3
              28       1.00      1.00      1.00         3
              29       0.67      0.67      0.67         3
              30       0.50      0.33      0.40         3
              31       0.67      0.67      0.67         3
              32       1.00      1.00      1.00         3
              33       1.00      1.00      1.00         3
              34       0.00      0.00      0.00         3
              35       0.50      0.33      0.40         3
              36       1.00      0.67      0.80         3
              37       0.00      0.00      0.00         3
              38       1.00      0.67      0.80         3
              39       0.00      0.00      0.00         3
    
        accuracy                           0.52       120
       macro avg       0.60      0.52      0.54       120
    weighted avg       0.60      0.52      0.54       120
    



    
![png](output_3_5.png)
    


    
    === Сравнение моделей ===
    LightGBM: accuracy=0.7917, время=48.61 сек
    XGBoost: accuracy=0.8333, время=53.32 сек
    GradientBoosting: accuracy=0.5167, время=910.97 сек


## Задание 2: Классификация лиц из набора Olivetti Faces с помощью ансамбля классификаторов VotingClassifier


```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show()
```


    
![png](output_5_0.png)
    



```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import time

n_samples = images.shape[0]
X = images.reshape((n_samples, -1)) / 255.0
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

base_models = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('dt', DecisionTreeClassifier(random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('nb', GaussianNB())
]

print("=== Отдельные базовые модели ===")
for name, model in base_models:
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name}: accuracy={acc:.4f}, время={train_time:.2f} сек")

voting = VotingClassifier(estimators=base_models, voting='soft', n_jobs=-1)
start = time.time()
voting.fit(X_train, y_train)
train_time = time.time() - start
y_pred = voting.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n=== VotingClassifier (soft) ===")
print(f"Accuracy: {acc:.4f}")
print(f"Время обучения: {train_time:.2f} сек")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
ax.set_title('Матрица ошибок: VotingClassifier')
plt.tight_layout()
plt.show()
```

    === Отдельные базовые модели ===
    lr: accuracy=0.0250, время=0.04 сек
    dt: accuracy=0.5667, время=2.12 сек
    knn: accuracy=0.8250, время=0.00 сек
    nb: accuracy=0.8167, время=0.01 сек
    
    === VotingClassifier (soft) ===
    Accuracy: 0.8500
    Время обучения: 5.89 сек
                  precision    recall  f1-score   support
    
               0       1.00      0.67      0.80         3
               1       0.50      0.67      0.57         3
               2       0.60      1.00      0.75         3
               3       1.00      0.33      0.50         3
               4       1.00      0.33      0.50         3
               5       1.00      1.00      1.00         3
               6       1.00      1.00      1.00         3
               7       0.75      1.00      0.86         3
               8       1.00      1.00      1.00         3
               9       1.00      0.33      0.50         3
              10       1.00      0.67      0.80         3
              11       1.00      1.00      1.00         3
              12       1.00      1.00      1.00         3
              13       1.00      0.67      0.80         3
              14       1.00      1.00      1.00         3
              15       0.50      1.00      0.67         3
              16       1.00      0.33      0.50         3
              17       0.00      0.00      0.00         3
              18       1.00      1.00      1.00         3
              19       1.00      1.00      1.00         3
              20       1.00      1.00      1.00         3
              21       1.00      1.00      1.00         3
              22       1.00      1.00      1.00         3
              23       1.00      1.00      1.00         3
              24       1.00      0.67      0.80         3
              25       0.75      1.00      0.86         3
              26       0.75      1.00      0.86         3
              27       1.00      1.00      1.00         3
              28       1.00      1.00      1.00         3
              29       1.00      1.00      1.00         3
              30       1.00      1.00      1.00         3
              31       1.00      0.67      0.80         3
              32       1.00      1.00      1.00         3
              33       1.00      1.00      1.00         3
              34       0.50      1.00      0.67         3
              35       1.00      1.00      1.00         3
              36       1.00      1.00      1.00         3
              37       1.00      0.67      0.80         3
              38       1.00      1.00      1.00         3
              39       0.38      1.00      0.55         3
    
        accuracy                           0.85       120
       macro avg       0.89      0.85      0.84       120
    weighted avg       0.89      0.85      0.84       120
    



    
![png](output_6_1.png)
    


## Задание 3: Классификация лиц из набора Olivetti Faces с помощью ансамбля классификаторов StackingClassifier


```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show()
```


    
![png](output_8_0.png)
    



```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import time

n_samples = images.shape[0]
X = images.reshape((n_samples, -1)) / 255.0
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

base_models = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('dt', DecisionTreeClassifier(random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('nb', GaussianNB())
]

meta = LogisticRegression(max_iter=1000, random_state=42)

stacking = StackingClassifier(
    estimators=base_models,
    final_estimator=meta,
    cv=5,
    n_jobs=-1
)

print("=== Отдельные базовые модели ===")
for name, model in base_models:
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name}: accuracy={acc:.4f}, время={train_time:.2f} сек")

start = time.time()
stacking.fit(X_train, y_train)
train_time = time.time() - start
y_pred = stacking.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n=== StackingClassifier ===")
print(f"Accuracy: {acc:.4f}")
print(f"Время обучения: {train_time:.2f} сек")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
ax.set_title('Матрица ошибок: StackingClassifier')
plt.tight_layout()
plt.show()
```

    === Отдельные базовые модели ===
    lr: accuracy=0.0250, время=0.05 сек
    dt: accuracy=0.5667, время=3.01 сек
    knn: accuracy=0.8250, время=0.00 сек
    nb: accuracy=0.8167, время=0.01 сек
    
    === StackingClassifier ===
    Accuracy: 0.8667
    Время обучения: 7.67 сек
                  precision    recall  f1-score   support
    
               0       1.00      0.67      0.80         3
               1       1.00      1.00      1.00         3
               2       0.60      1.00      0.75         3
               3       1.00      0.33      0.50         3
               4       1.00      0.33      0.50         3
               5       1.00      1.00      1.00         3
               6       0.75      1.00      0.86         3
               7       0.60      1.00      0.75         3
               8       1.00      1.00      1.00         3
               9       1.00      0.33      0.50         3
              10       1.00      1.00      1.00         3
              11       1.00      1.00      1.00         3
              12       1.00      1.00      1.00         3
              13       1.00      0.67      0.80         3
              14       1.00      1.00      1.00         3
              15       0.60      1.00      0.75         3
              16       1.00      0.33      0.50         3
              17       1.00      0.33      0.50         3
              18       1.00      1.00      1.00         3
              19       1.00      1.00      1.00         3
              20       1.00      1.00      1.00         3
              21       1.00      1.00      1.00         3
              22       1.00      1.00      1.00         3
              23       1.00      1.00      1.00         3
              24       1.00      0.67      0.80         3
              25       0.75      1.00      0.86         3
              26       1.00      1.00      1.00         3
              27       1.00      1.00      1.00         3
              28       1.00      1.00      1.00         3
              29       1.00      1.00      1.00         3
              30       1.00      1.00      1.00         3
              31       1.00      0.67      0.80         3
              32       1.00      1.00      1.00         3
              33       1.00      1.00      1.00         3
              34       0.50      1.00      0.67         3
              35       1.00      0.67      0.80         3
              36       1.00      1.00      1.00         3
              37       1.00      0.67      0.80         3
              38       1.00      1.00      1.00         3
              39       0.38      1.00      0.55         3
    
        accuracy                           0.87       120
       macro avg       0.93      0.87      0.86       120
    weighted avg       0.93      0.87      0.86       120
    



    
![png](output_9_1.png)
    


## Задание 4 (необязательное): Предсказание нижней половины лица по верхней с помощью алгоритмов градиентного бустинга


```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
n_samples = images.shape[0]

# Разделение изображений на верхнюю и нижнюю половины
upper_half = images[:, :32, :]  # Верхняя половина (первые 32 строки)
lower_half = images[:, 32:, :]  # Нижняя половина (последние 32 строки)

# Преобразование 2D изображений в 1D векторы
X = upper_half.reshape((n_samples, -1))
y = lower_half.reshape((n_samples, -1))

# Выбор одного примера для отображения
sample_index = 0  # Измените значение для выбора другого изображения

# Восстановление изображений из векторов
upper_face = X[sample_index].reshape(32, 64)
lower_face = y[sample_index].reshape(32, 64)

# Отображение верхней и нижней половин лица
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(upper_face, cmap='gray')
axes[0].set_title('Верхняя половина лица (X)')
axes[0].axis('off')

axes[1].imshow(lower_face, cmap='gray')
axes[1].set_title('Нижняя половина лица (y)')
axes[1].axis('off')

plt.show()
```


    
![png](output_11_0.png)
    



```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import GradientBoostingRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import time
import numpy as np
import matplotlib.pyplot as plt

X = X / 255.0
y = y / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

models = {
    'LightGBM': MultiOutputRegressor(
        LGBMRegressor(
            n_estimators=50, max_depth=3,
            random_state=42, n_jobs=-1, verbose=-1
        ),
        n_jobs=-1
    ),
    'XGBoost': MultiOutputRegressor(
        XGBRegressor(
            n_estimators=50, max_depth=3,
            random_state=42, n_jobs=-1, verbosity=0
        ),
        n_jobs=-1
    ),
    'GradientBoosting': MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=50, max_depth=2, random_state=42
        ),
        n_jobs=-1
    ),
}

results = {}
for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    results[name] = {'r2': r2, 'train_time': train_time, 'model': model}
    print(f"=== {name} ===")
    print(f"R2: {r2:.4f}")
    print(f"Время обучения: {train_time:.2f} сек")

print("\n=== Сравнение моделей ===")
for name, res in results.items():
    print(f"{name}: R2={res['r2']:.4f}, время={res['train_time']:.2f} сек")

best_model_name = max(results, key=lambda k: results[k]['r2'])
best_model = results[best_model_name]['model']
print(f"\nЛучшая модель: {best_model_name}")

indices = np.random.choice(len(X_test), 3, replace=False)
fig, axes = plt.subplots(3, 3, figsize=(15, 15))

for i, idx in enumerate(indices):
    upper = X_test[idx].reshape(32, 64)
    true_lower = y_test[idx].reshape(32, 64)
    pred_lower = best_model.predict(X_test[idx:idx+1]).reshape(32, 64)

    true_full = np.vstack([upper, true_lower])
    pred_full = np.vstack([upper, pred_lower])

    axes[i, 0].imshow(true_full, cmap='gray')
    axes[i, 0].set_title('Оригинал')
    axes[i, 0].axis('off')

    axes[i, 1].imshow(pred_full, cmap='gray')
    axes[i, 1].set_title(f'Предсказание ({best_model_name})')
    axes[i, 1].axis('off')

    diff = np.abs(true_full - pred_full)
    axes[i, 2].imshow(diff, cmap='hot')
    axes[i, 2].set_title('Разница')
    axes[i, 2].axis('off')

plt.tight_layout()
plt.show()
```


    ---------------------------------------------------------------------------

    KeyboardInterrupt                         Traceback (most recent call last)

    Cell In[11], line 44
         42 for name, model in models.items():
         43     start = time.time()
    ---> 44     model.fit(X_train, y_train)
         45     train_time = time.time() - start
         46     y_pred = model.predict(X_test)


    File ~/ASD/env1/lib/python3.12/site-packages/sklearn/base.py:1403, in _fit_context.<locals>.decorator.<locals>.wrapper(estimator, *args, **kwargs)
       1393     estimator._validate_params()
       1395 with (
       1396     config_context(
       1397         skip_parameter_validation=(
       (...)   1401     callback_management_context(estimator),
       1402 ):
    -> 1403     return fit_method(estimator, *args, **kwargs)


    File ~/ASD/env1/lib/python3.12/site-packages/sklearn/multioutput.py:271, in _MultiOutputEstimator.fit(self, X, y, sample_weight, **fit_params)
        268         fit_kwargs["sample_weight"] = sample_weight
        269     routed_params = _manual_routing({"estimator": {"fit": fit_kwargs}})
    --> 271 self.estimators_ = Parallel(n_jobs=self.n_jobs)(
        272     delayed(_fit_estimator)(
        273         self.estimator, X, y[:, i], **routed_params.estimator.fit
        274     )
        275     for i in range(y.shape[1])
        276 )
        278 if hasattr(self.estimators_[0], "n_features_in_"):
        279     self.n_features_in_ = self.estimators_[0].n_features_in_


    File ~/ASD/env1/lib/python3.12/site-packages/sklearn/utils/parallel.py:91, in Parallel.__call__(self, iterable)
         79 warning_filters = (
         80     filters_func() if filters_func is not None else warnings.filters
         81 )
         83 iterable_with_config_and_warning_filters = (
         84     (
         85         _with_config_and_warning_filters(delayed_func, config, warning_filters),
       (...)     89     for delayed_func, args, kwargs in iterable
         90 )
    ---> 91 return super().__call__(iterable_with_config_and_warning_filters)


    File ~/ASD/env1/lib/python3.12/site-packages/joblib/parallel.py:2098, in Parallel.__call__(self, iterable)
       2092 # The first item from the output is blank, but it makes the interpreter
       2093 # progress until it enters the Try/Except block of the generator and
       2094 # reaches the first `yield` statement. This starts the asynchronous
       2095 # dispatch of the tasks to the workers.
       2096 next(output)
    -> 2098 return output if self.return_generator else list(output)


    File ~/ASD/env1/lib/python3.12/site-packages/joblib/parallel.py:1704, in Parallel._get_outputs(self, iterator, pre_dispatch)
       1701     yield
       1703     with self._backend.retrieval_context():
    -> 1704         yield from self._retrieve()
       1706 except GeneratorExit:
       1707     # The generator has been garbage collected before being fully
       1708     # consumed. This aborts the remaining tasks if possible and warn
       1709     # the user if necessary.
       1710     self._exception = True


    File ~/ASD/env1/lib/python3.12/site-packages/joblib/parallel.py:1822, in Parallel._retrieve(self)
       1811 if self.return_ordered:
       1812     # Case ordered: wait for completion (or error) of the next job
       1813     # that have been dispatched and not retrieved yet. If no job
       (...)   1817     # control only have to be done on the amount of time the next
       1818     # dispatched job is pending.
       1819     if (nb_jobs == 0) or (
       1820         self._jobs[0].get_status(timeout=self.timeout) == TASK_PENDING
       1821     ):
    -> 1822         time.sleep(0.01)
       1823         continue
       1825 elif nb_jobs == 0:
       1826     # Case unordered: jobs are added to the list of jobs to
       1827     # retrieve `self._jobs` only once completed or in error, which
       (...)   1833     # timeouts before any other dispatched job has completed and
       1834     # been added to `self._jobs` to be retrieved.


    KeyboardInterrupt: 



```python

```

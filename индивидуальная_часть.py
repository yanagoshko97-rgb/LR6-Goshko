# БЛОК НАСТРОЙКИ ГРАФИЧЕСКОГО ВЫВОДА
# Используется режим Agg для сохранения графиков в файлы.
import matplotlib

matplotlib.use("Agg")

import warnings

warnings.filterwarnings("ignore")


# БЛОК ПОДКЛЮЧЕНИЯ БИБЛИОТЕК

# numpy используется для генерации случайных значений.
import numpy as np

# pandas используется для хранения данных в виде таблицы.
import pandas as pd

# matplotlib используется для построения графиков.
import matplotlib.pyplot as plt

# KMeans используется для кластеризации методом K-средних.
from sklearn.cluster import KMeans

# LabelEncoder используется для преобразования текстовых значений в числовые.
from sklearn.preprocessing import LabelEncoder

# StandardScaler используется для масштабирования признаков.
from sklearn.preprocessing import StandardScaler

# KElbowVisualizer используется для определения количества кластеров методом локтя.
from yellowbrick.cluster import KElbowVisualizer

# Counter используется для подсчета количества объектов в каждом кластере.
from collections import Counter

plt.rcParams["font.family"] = "DejaVu Sans"


# БЛОК ГЕНЕРАЦИИ ДАННЫХ

# Фиксация генератора случайных чисел.
np.random.seed(0)

# Первый параметр изменяется в диапазоне [-10; 1].
param1 = np.random.uniform(-10, 1, 200)

# Второй параметр изменяется в диапазоне [1; 2].
param2 = np.random.uniform(1, 2, 200)

# Третий параметр принимает два значения:
# "отрицательное значение" и "положительное значение".
param3 = np.where(param1 < 0, "отрицательное значение", "положительное значение")

# Формирование массива M в виде таблицы.
M = pd.DataFrame({"param1": param1, "param2": param2, "param3": param3})

print("Первые строки массива M:")
print(M.head())


# БЛОК КОДИРОВАНИЯ ДАННЫХ

# KMeans работает только с числовыми признаками.
# Поэтому третий параметр необходимо закодировать.

encoder = LabelEncoder()

M["param3_encoded"] = encoder.fit_transform(M["param3"])

# Формирование набора признаков для кластеризации.
features = M[["param1", "param2", "param3_encoded"]]

# Масштабирование признаков для повышения качества кластеризации.
scaler = StandardScaler()

features_scaled = scaler.fit_transform(features)


# БЛОК ПОИСКА ОПТИМАЛЬНОГО КОЛИЧЕСТВА КЛАСТЕРОВ

# Создание базовой модели KMeans.
model = KMeans(random_state=0, n_init=10)

# Создание объекта метода локтя.
visualizer = KElbowVisualizer(model, k=(1, 12))

# Выполнение анализа данных методом локтя.
visualizer.fit(features_scaled)

# Сохранение графика метода локтя.
visualizer.show(outpath="individual_elbow.png")

print("\nГрафик метода локтя сохранен в файл individual_elbow.png")


# БЛОК КЛАСТЕРИЗАЦИИ

# Создание модели KMeans.
# Для варианта 4 используется два кластера.
kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)

# Выполнение кластеризации данных.
kmeans.fit(features_scaled)

# Сохранение меток кластеров.
M["cluster"] = kmeans.labels_


# БЛОК ВЫВОДА РЕЗУЛЬТАТОВ

# Вывод меток кластеров для каждой записи.
print("\nМетки кластеров:")
print(kmeans.labels_)

# Вывод координат центроидов.
print("\nЦентроиды:")
print(kmeans.cluster_centers_)

# Вывод внутрикластерной суммы квадратов.
print("\nВнутрикластерная сумма квадратов:")
print(kmeans.inertia_)

# Вывод количества итераций алгоритма.
print("\nКоличество итераций:")
print(kmeans.n_iter_)

# Вывод количества объектов в каждом кластере.
print("\nРазмер каждого кластера:")
print(Counter(kmeans.labels_))


# БЛОК ВИЗУАЛИЗАЦИИ

# Создание диаграммы рассеяния.
plt.figure(figsize=(8, 6))

plt.scatter(M["param1"], M["param2"], c=M["cluster"])

# Добавление названия графика.
plt.title("Кластеризация массива M")

# Добавление подписей осей.
plt.xlabel("param1")
plt.ylabel("param2")

# Сохранение диаграммы в файл.
plt.savefig("individual_scatter.png")

print("\nДиаграмма рассеяния сохранена в файл individual_scatter.png")

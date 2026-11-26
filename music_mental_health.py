"""Predicting self-reported mental health scores from music listening habits.

Course project (Data Mining), Yıldız Technical University, 2023.
Comments are in Turkish.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

file_path = "mxmh_survey_results.csv"  # Download from Kaggle (see README)
data = pd.read_csv(file_path)

"""#Data"""

data.replace("Never", 0, inplace=True)
data.replace("Rarely", 1, inplace=True)
data.replace("Sometimes", 2, inplace=True)
data.replace("Very frequently", 3, inplace=True)

data.head()

data.info()

data.columns

data = data.drop('Timestamp', axis=1)  # Özellikler
data = data.drop('Age', axis=1) 
data = data.drop('Permissions', axis=1)
data = data.drop('Primary streaming service', axis=1)
data = data.drop('Hours per day', axis=1)
data = data.drop('While working', axis=1)
data = data.drop('Instrumentalist', axis=1)
data = data.drop('Composer', axis=1)
data = data.drop('Exploratory', axis=1)
data = data.drop('Foreign languages', axis=1)
data = data.drop('Music effects', axis=1)

data['Frequency [Country]'].unique()

data.head()

data['BPM'].value_counts()

"""#Visualization"""

data.hist(figsize=(15, 8))

plt.figure(figsize=(12,8))
X = data.drop(['Anxiety'], axis=1)
y = data['Anxiety']
sns.histplot(y, kde=True)
plt.show()

plt.figure(figsize=(15, 8))
sns.heatmap(data.corr(), annot=True, cmap="YlGnBu")

sns.set_theme(style="darkgrid")

# Plot the responses for different events and regions
sns.lineplot(x="OCD", y="Fav genre",
             data=data)

"""#Deep Learning"""

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error

X = data[(data['Fav genre'] == "Latin")].OCD.mean()
X

"""##Random Forest Regression"""

# Random Forest Regression
# Sevilen müzik türüne göre hastalık eğilimi tahmini

# Hedef değişken ve özellikler
target = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
features = ['Fav genre']

# Eksik verileri doldurma veya çıkarma
data = data.dropna(subset=target+features)
data = data.fillna(0)

# Bağımsız değişkenler (X) ve bağımlı değişken (y) ayırma
X = data[features]
y = data[target]

# Kategorik özellikleri kodlama
X_encoded = pd.get_dummies(X)

# Eğitim ve test veri setlerini ayırma
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Rastgele Orman regresör modelini oluşturma ve eğitme
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Kullanıcının girdisi ile tahmin yapma
favorite_genre = input("Enter your favorite music genre: ")

# Tahmin için girdiyi kategorik özelliklere dönüştürme
input_data = pd.DataFrame([favorite_genre], columns=['Fav genre'])
input_encoded = pd.get_dummies(input_data)

# Eksik sütunları eşleme
input_encoded = input_encoded.reindex(columns=X_encoded.columns, fill_value=0)

# Hastalık tahmini yapma
prediction = model.predict(input_encoded)

# Sonuçları gösterme
result = pd.DataFrame({'Disease': target, 'Predicted Value': prediction[0]})
print(result)

# Random Forest Regression
# Türlerin dinlenme sıklığına göre hastalık eğilimi tahmini
# Hedef değişken ve özellikler
target = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
features = ['Frequency [Classical]', 'Frequency [Country]', 'Frequency [EDM]', 'Frequency [Folk]',
            'Frequency [Gospel]', 'Frequency [Hip hop]', 'Frequency [Jazz]', 'Frequency [K pop]',
            'Frequency [Latin]', 'Frequency [Lofi]', 'Frequency [Metal]', 'Frequency [Pop]',
            'Frequency [R&B]', 'Frequency [Rap]', 'Frequency [Rock]', 'Frequency [Video game music]']

# Eksik verileri doldurma veya çıkarma
data = data.dropna(subset=target+features)
data = data.fillna(0)

# Bağımsız değişkenler (X) ve bağımlı değişken (y) ayırma
X = data[features]
y = data[target]

# Eğitim ve test veri setlerini ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Rastgele Orman regresör modelini oluşturma ve eğitme
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Kullanıcının girdisi ile frekansları alma
user_input_freq = []
for feature in features:
    while True:
        freq = input(f"{feature} (listening frequency) (0 to 3): ")
        if freq.isdigit() and 0 <= int(freq) <= 3:
            user_input_freq.append(int(freq))
            break
        else:
            print("Incorrect entry! Enter a number between 0-3.")

# Kullanıcının girdisini DataFrame'e dönüştürme
input_data = pd.DataFrame([user_input_freq], columns=features)

# Hastalık tahmini yapma
prediction = model.predict(input_data)

# Sonuçları gösterme
result = pd.DataFrame({'Disease': target, 'Predicted Value': prediction[0]})
print(result)

"""##Linear Regression"""

# Linear Regression
# Sevilen müzik türüne göre hastalık eğilimi tahmini

# Hedef değişken ve özellikler
target = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
features = ['Fav genre']

# Eksik verileri doldurma veya çıkarma
data = data.dropna(subset=target+features)
data = data.fillna(0)

# Bağımsız değişkenler (X) ve bağımlı değişken (y) ayırma
X = data[features]
y = data[target]

# Kategorik özellikleri kodlama
X_encoded = pd.get_dummies(X)

# Eğitim ve test veri setlerini ayırma
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Çoklu Doğrusal Regresyon modelini oluşturma ve eğitme
model = LinearRegression()
model.fit(X_train, y_train)

# Kullanıcının girdisi ile tahmin yapma
favorite_genre = input("Enter your favorite music genre: ")

# Tahmin için girdiyi kategorik özelliklere dönüştürme
input_data = pd.DataFrame([favorite_genre], columns=['Fav genre'])
input_encoded = pd.get_dummies(input_data)

# Eksik sütunları eşleme
input_encoded = input_encoded.reindex(columns=X_encoded.columns, fill_value=0)

# Hastalık tahmini yapma
prediction = model.predict(input_encoded)

# Sonuçları gösterme
result = pd.DataFrame({'Disease': target, 'Predicted Value': prediction[0]})
print(result)

# Linear Regression
# Türlerin dinlenme sıklığına göre hastalık eğilimi tahmini

# Hedef değişken ve özellikler
target = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
features = ['Frequency [Classical]', 'Frequency [Country]', 'Frequency [EDM]', 'Frequency [Folk]',
            'Frequency [Gospel]', 'Frequency [Hip hop]', 'Frequency [Jazz]', 'Frequency [K pop]',
            'Frequency [Latin]', 'Frequency [Lofi]', 'Frequency [Metal]', 'Frequency [Pop]',
            'Frequency [R&B]', 'Frequency [Rap]', 'Frequency [Rock]', 'Frequency [Video game music]']

# Eksik verileri doldurma veya çıkarma
data = data.dropna(subset=target+features)
data = data.fillna(0)

# Bağımsız değişkenler (X) ve bağımlı değişken (y) ayırma
X = data[features]
y = data[target]

# Eğitim ve test veri setlerini ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Çoklu Doğrusal Regresyon modelini oluşturma ve eğitme
model = LinearRegression()
model.fit(X_train, y_train)

# Kullanıcının girdisi ile frekansları alma
user_input_freq = []
for feature in features:
    while True:
        freq = input(f"{feature} (listening frequency) (0 to 3): ")
        if freq.isdigit() and 0 <= int(freq) <= 3:
            user_input_freq.append(int(freq))
            break
        else:
            print("Incorrect entry! Enter a number between 0-3.")

# Kullanıcının girdisini DataFrame'e dönüştürme
input_data = pd.DataFrame([user_input_freq], columns=features)

# Hastalık tahmini yapma
prediction = model.predict(input_data)

# Sonuçları gösterme
result = pd.DataFrame({'Disease': target, 'Predicted Value': prediction[0]})
print(result)

"""##Neural Networks"""

# Neural Networks
# Sevilen müzik türüne göre hastalık eğilimi tahmini

# Hedef değişken ve özellikler
target = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
features = ['Fav genre']

# Eksik verileri doldurma veya çıkarma
data = data.dropna(subset=target+features)
data = data.fillna(0)
# Bağımsız değişkenler (X) ve bağımlı değişken (y) ayırma
X = data[features]
y = data[target]

# Kategorik özellikleri sayısal değerlere dönüştürme
le = LabelEncoder()
X['Fav genre'] = le.fit_transform(X['Fav genre'])

# Verileri standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Eğitim ve test veri setlerini ayırma
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Yapay Sinir Ağı modelini oluşturma
model = Sequential()
model.add(Dense(16, input_dim=1, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(4))

# Modeli derleme
model.compile(loss='mean_squared_error', optimizer='adam')

# Modeli eğitme
model.fit(X_train, y_train, epochs=100, batch_size=8, verbose=1)

# Kullanıcının girdisi ile tahmin yapma
user_input = input("Enter your favorite music genre: ")
user_input_encoded = le.transform([user_input])
user_input_scaled = scaler.transform(user_input_encoded.reshape(1, -1))

predictions = model.predict(user_input_scaled)

# Tahmin sonuçlarını görüntüleme
result = pd.DataFrame(predictions, columns=target)
print(result)

# Neural Networks
# Türlerin dinlenme sıklığına göre hastalık eğilimi tahmini

# Hedef değişken ve özellikler
target = ['Anxiety', 'Depression', 'Insomnia', 'OCD']
features = ['Fav genre', 'Frequency [Classical]', 'Frequency [Country]',
            'Frequency [EDM]', 'Frequency [Folk]', 'Frequency [Gospel]',
            'Frequency [Hip hop]', 'Frequency [Jazz]', 'Frequency [K pop]',
            'Frequency [Latin]', 'Frequency [Lofi]', 'Frequency [Metal]',
            'Frequency [Pop]', 'Frequency [R&B]', 'Frequency [Rap]',
            'Frequency [Rock]', 'Frequency [Video game music]']

# Eksik verileri doldurma veya çıkarma
data = data.dropna(subset=target+features)
data = data.fillna(0)

# Bağımsız değişkenler (X) ve bağımlı değişken (y) ayırma
X = data[features]
y = data[target]

# Kategorik özellikleri sayısal değerlere dönüştürme
le = LabelEncoder()
X_encoded = X.apply(le.fit_transform)

# Verileri standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# Eğitim ve test veri setlerini ayırma
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Yapay Sinir Ağı modelini oluşturma
model = Sequential()
model.add(Dense(32, input_dim=X_scaled.shape[1], activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(4))

# Modeli derleme
model.compile(loss='mean_squared_error', optimizer='adam')

# Modeli eğitme
model.fit(X_train, y_train, epochs=100, batch_size=8, verbose=1)

# Kullanıcının girdisi ile tahmin yapma
user_input_freq = []
for feature in features[1:]:
    freq = input(f"{feature} (listening frequency) (0 to 3): ")
    user_input_freq.append(le.transform([freq])[0])

user_input_combined = [0] + user_input_freq
user_input_scaled = scaler.transform([user_input_combined])

predictions = model.predict(user_input_scaled)


# Tahmin sonuçlarını görüntüleme
result = pd.DataFrame(predictions, columns=target)
print(result)


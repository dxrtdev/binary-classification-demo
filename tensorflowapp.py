import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

np.random.seed(42)
age = np.random.randint(18, 65, size=10000)
income = np.random.randint(20000, 120000, size=10000)

#метки
labels = np.array([1 if (a > 30 and i > 50000) else 0 for a, i in zip(age, income)])

data = pd.DataFrame({'age': age, 'income': income, 'label': labels})
print(data.head())

x = data[['age', 'income']].values
y = data['label'].values

x_train, x_test, y_train, y_test  = train_test_split(x, y, test_size=0.2, random_state=42)
print(f'Обучающая выборка: {x_train.shape}, Тестовая выборка: {x_test.shape}')

import tensorflow as ts
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense 

model = Sequential([
    Dense(16, input_dim=2, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])
#компиляция модели
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
print(model.summary())

#обучение модели
history = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=15, batch_size=8)
loss, accuracy = model.evaluate(x_test, y_test)
print(f'Потери: {loss}, Точность: {accuracy}')

predictions = model.predict(x_test)
predicted_classes = (predictions > 0.5).astype(int)
comparison = pd.DataFrame({'Actual': y_test, 'Predicted': predicted_classes.flatten()})
print(comparison.head())

import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'], label='Точность на обучении')
plt.plot(history.history['val_accuracy'], label='Точность на валидации')
plt.xlabel('Эпоха')
plt.ylabel('Точность')
plt.legend()
plt.show()

#график потерь
plt.plot(history.history['loss'], label='Потери на обучении')
plt.plot(history.history['val_loss'], label='Потери на валидации')
plt.xlabel('Эпоха')
plt.ylabel('Потери')
plt.legend()
plt.show()

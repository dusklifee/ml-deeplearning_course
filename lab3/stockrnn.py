import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os

os.chdir(r"C:\Users\duskl\mlworkspace\lab3")

# -------------------------
# 1. Загрузка данных
# -------------------------
data = pd.read_csv("stock_data.csv")  # путь к вашему CSV
data['dt'] = pd.to_datetime(data['dt'])
data = data.sort_values('dt')
data.set_index('dt', inplace=True)

# -------------------------
# 2. Признаки и целевая переменная
# -------------------------
features = ['vix','sp500','sp500_volume','djia','djia_volume','hsi','ads','us3m','joblessness','epu','GPRD','prev_day']
target = 'sp500'

# -------------------------
# 3. Нормализация
# -------------------------
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(data[features])
y_scaled = scaler_y.fit_transform(data[[target]])

# -------------------------
# 4. Создание последовательностей
# -------------------------
def create_sequences(X, y, window_size):
    X_seq, y_seq = [], []
    for i in range(len(X) - window_size):
        X_seq.append(X[i:i+window_size])
        y_seq.append(y[i+window_size])
    return np.array(X_seq), np.array(y_seq)

window_size = 30
X_seq, y_seq = create_sequences(X_scaled, y_scaled, window_size)

# -------------------------
# 5. Разделение train/test
# -------------------------
train_size = int(len(X_seq)*0.8)
X_train, X_test = X_seq[:train_size], X_seq[train_size:]
y_train, y_test = y_seq[:train_size], y_seq[train_size:]

# -------------------------
# 6. Двухслойная LSTM
# -------------------------
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(window_size, X_seq.shape[2])))
model.add(Dropout(0.2))
model.add(LSTM(32, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

# -------------------------
# 7. Обучение модели
# -------------------------
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, verbose=1)

# -------------------------
# 7b. Сохранение модели
# -------------------------
model.save("lstm_model.keras")  # сохраняем модель полностью в формате .keras

# -------------------------
# 8. График потерь
# -------------------------
plt.figure(figsize=(10,5))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.xlabel('Эпоха')
plt.ylabel('MSE')
plt.title('График потерь')
plt.legend()
plt.show()

# -------------------------
# 9. Прогноз на тесте
# -------------------------
y_pred = model.predict(X_test)
y_test_inv = scaler_y.inverse_transform(y_test)
y_pred_inv = scaler_y.inverse_transform(y_pred)

rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
mae = mean_absolute_error(y_test_inv, y_pred_inv)
print(f"RMSE: {rmse:.3f}")
print(f"MAE: {mae:.3f}")

# -------------------------
# 10. Визуализация прогноза
# -------------------------
plt.figure(figsize=(15,5))
plt.plot(data.index[-len(y_test_inv):], y_test_inv, label='Реальные sp500')
plt.plot(data.index[-len(y_test_inv):], y_pred_inv, label='Прогноз LSTM')
plt.xlabel('Дата')
plt.ylabel('S&P500')
plt.title('Прогноз S&P500 с двухслойной LSTM')
plt.legend()
plt.show()

# -------------------------
# 11. Multi-step прогноз на 5 дней
# -------------------------
multi_step = 5
last_seq = X_test[-1]  # последние 30 дней
future_preds = []

for _ in range(multi_step):
    pred = model.predict(last_seq[np.newaxis, :, :])[0,0]
    future_preds.append(pred)
    # обновляем последовательность, добавляя новый прогноз
    last_seq = np.vstack([last_seq[1:], np.append(last_seq[-1,1:], pred).reshape(1,-1)])

future_preds_inv = scaler_y.inverse_transform(np.array(future_preds).reshape(-1,1))
print("Прогноз на следующие 5 дней:", future_preds_inv.flatten())

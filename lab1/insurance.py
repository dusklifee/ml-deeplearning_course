# Импорты
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

# --- 1. Загрузка и выбор датасета ---

# Объяснение выбора датасета (для отчёта)
"""
Выбран датасет страховых расходов (insurance.csv) с платформы Kaggle:
https://www.kaggle.com/mirichoi0218/insurance
Датасет отражает реальные данные по затратам на медицинское страхование.
Он содержит 1338 записей и 6 признаков (возраст, пол, BMI, курение, дети, регион).
Задача — классификация страховщиков с высокими расходами (выше 75-го перцентиля).
Этот выбор актуален для задач оценки риска и прогнозирования затрат в страховании.
"""

# Загрузка данных
df = pd.read_csv("insurance.csv")

# --- 2. Предобработка ---

# Создаем целевой признак бинарный: высокие расходы - 1, остальные - 0
threshold = df['charges'].quantile(0.75)
df['high_charge'] = (df['charges'] > threshold).astype(int)

# Признаки и целевая переменная
categorical = ['sex', 'smoker', 'region']
numerical = ['age', 'bmi', 'children']
target = 'high_charge'

X = df[categorical + numerical]
y = df[target]

# Создаем препроцессор
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical),
        ('cat', OneHotEncoder(drop='first'), categorical)  # drop='first' для избежания мультиколлинеарности
    ]
)

X_processed = preprocessor.fit_transform(X)

# Разбиваем на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y.values, test_size=0.2, random_state=42, stratify=y
)

# --- 3. Создаем Dataset и DataLoader ---

class InsuranceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)  # для классификации

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = InsuranceDataset(X_train, y_train)
test_dataset = InsuranceDataset(X_test, y_test)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# --- 4. Проверка баланса классов и веса ---

unique, counts = np.unique(y_train, return_counts=True)
class_counts = dict(zip(unique, counts))
print(f"Train class distribution: {class_counts}")

# Рассчитываем веса классов для CrossEntropyLoss
weights = 1. / torch.tensor(counts, dtype=torch.float32)
weights = weights / weights.sum()  # нормализация
print(f"Class weights: {weights}")

# --- 5. Модель ---

class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 2)  # 2 класса
        )

    def forward(self, x):
        return self.net(x)

input_dim = X_processed.shape[1]
model = MLP(input_dim)

# --- 6. Обучение ---

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

criterion = nn.CrossEntropyLoss(weight=weights.to(device))
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
num_epochs = 30

train_losses = []
val_losses = []
best_f1 = 0
best_model_state = None

for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)
    train_loss /= len(train_loader.dataset)
    train_losses.append(train_loss)

    # Валидация
    model.eval()
    y_true = []
    y_pred = []
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item() * X_batch.size(0)
            preds = outputs.argmax(dim=1)
            y_true.extend(y_batch.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    val_loss /= len(test_loader.dataset)
    val_losses.append(val_loss)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Epoch {epoch+1}/{num_epochs} — Train Loss: {train_loss:.4f} — Val Loss: {val_loss:.4f} — Acc: {acc:.4f} — F1: {f1:.4f}")

    # Сохраняем лучшую модель по F1
    if f1 > best_f1:
        best_f1 = f1
        best_model_state = model.state_dict()

# Загружаем лучшую модель
model.load_state_dict(best_model_state)

# --- 7. Оценка качества ---

model.eval()
y_true = []
y_pred = []
y_prob = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch)
        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = outputs.argmax(dim=1)
        y_true.extend(y_batch.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
roc_auc = roc_auc_score(y_true, y_prob)
cm = confusion_matrix(y_true, y_pred)

print("\nТестовые метрики:")
print(f"Accuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")
print("Confusion matrix:")
print(cm)

# --- 8. Визуализация ---

plt.figure(figsize=(14, 5))

# График потерь
plt.subplot(1, 3, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Losses per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Confusion matrix heatmap
plt.subplot(1, 3, 2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')

# ROC кривая
plt.subplot(1, 3, 3)
fpr, tpr, _ = roc_curve(y_true, y_prob)
plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()

plt.tight_layout()
plt.show()

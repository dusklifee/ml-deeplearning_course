# Установка YOLOv8
# pip install ultralytics --upgrade

from ultralytics import YOLO
import os

os.chdir(r"C:\Users\duskl\mlworkspace\lab2.2")


model = YOLO("yolo12n.pt") 


# 2. Обучение на твоем датасете
model.train(
    data="data.yaml",  # путь к yaml
    epochs=5,                 # количество эпох
    imgsz=640,                 # размер изображения
    batch=16,                  # размер батча
    name="smoke_yolov12", # имя эксперимента
    device="cpu",                  # GPU=0, CPU=-1
    augment=True               # включаем аугментации
)

# 3. Валидация / оценка на тестовом наборе
results = model.val()
print(results)  # метрики: mAP, Precision, Recall, F1


# 4. Сохранение модели после обучения
model_path = "smoke_yolov12.pt"
model.export(format="pt")  # сохране

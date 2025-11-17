from ultralytics import YOLO


model = YOLO("yolo11m.pt")

results = model.train(
    data="yolo_data/data.yml",
    epochs=100,
    imgsz=640,
    cache=True,
    patience=20,
    plots=True,
)

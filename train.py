from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # ou 'yolov8s.pt' si tu as + de puissance

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    workers=2,
)
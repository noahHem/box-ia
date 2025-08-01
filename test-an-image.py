from ultralytics import YOLO

model = YOLO("runs/detect/train2/weights/best.pt")
results = model.predict("valid/images/6f0d629e49491c953023a9fa076ba1ca_res_jpeg.rf.ee1c93b0c6eefcc8c7488fcb5f97f561.jpg", save=True, conf=0.4)

print(results)
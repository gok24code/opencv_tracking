import cv2 as ocv
from ultralytics import YOLO


def find_models():
    for pt in "/model/":
        model = YOLO(pt)
        results = model.predict(source=0, show=True)
        if results:
            return model
    return "Error: No models found"


def display_video():
    while True:
        video = ocv.VideoCapture(0, ocv.CAP_AVFOUNDATION)
        ret, frame = video.read()
        if not ret:
            break
        frame = ocv.resize(frame, (500, 300))
        ocv.imshow("ProcessWindow", frame)
        if ocv.waitKey(1) & 0xFF == ord("q"):
            break


def main():
    model = find_models()
    if model == "Error: No models found":
        print(model)
        return
    display_video()


if __name__ == "__main__":
    main()

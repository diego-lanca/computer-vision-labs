from ultralytics import YOLO
import cv2

def main():
    model = YOLO("yolov8n.pt")

    # abre o vídeo 
    video_path = "video.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Erro ao abrir o vídeo.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # faz o rastreamento
        results = model.track(
            frame,
            tracker="bytetrack.yaml",
            persist=True
        )

        # desenha o frame das detecções
        annotated_frame = results[0].plot()

        cv2.imshow("Rastreamento YOLO", annotated_frame)

        # esc sai
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

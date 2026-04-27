from pathlib import Path
from collections import deque

import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models
from ultralytics import YOLO
from PIL import Image


# =========================
# Настройки
# =========================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "video.mp4"
OUTPUT_PATH = BASE_DIR / "output_detected.mp4"

YOLO_MODEL_PATH = BASE_DIR / "yolov8n.pt"
LSTM_MODEL_PATH = BASE_DIR / "best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WINDOW_SIZE = 15
STRIDE = 5
THRESHOLD = 0.8
PERSON_CLASS_ID = 0


# =========================
# Модель ResNet18 + BiLSTM
# =========================

class ResNetLSTM(nn.Module):
    def __init__(
        self,
        num_classes=2,
        hidden_size=256,
        lstm_layers=1,
        bidirectional=True,
        freeze_backbone=False,
    ):
        super().__init__()

        # Для инференса веса backbone приходят из checkpoint,
        # поэтому не требуем отдельную загрузку pretrained-весов из сети.
        resnet = models.resnet18(weights=None)

        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        self.feature_size = resnet.fc.in_features

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=self.feature_size,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(lstm_output_size, num_classes),
        )

    def forward(self, x):
        batch_size, timesteps, c, h, w = x.shape

        x = x.view(batch_size * timesteps, c, h, w)

        features = self.feature_extractor(x)
        features = features.view(batch_size, timesteps, self.feature_size)

        lstm_out, _ = self.lstm(features)

        last_output = lstm_out[:, -1, :]

        logits = self.classifier(last_output)

        return logits


# =========================
# Загрузка модели
# =========================

def load_lstm_model(model_path: str, device: str):
    model = ResNetLSTM(
        num_classes=2,
        hidden_size=256,
        lstm_layers=1,
        bidirectional=True,
        freeze_backbone=False,
    )

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


# =========================
# Transform как при обучении
# =========================

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# =========================
# Crop человека
# =========================

def crop_person(frame, box):
    h, w = frame.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(crop_rgb)

    return transform(pil_image)


def get_largest_person_box(yolo_result):
    boxes = yolo_result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best_box = None
    best_area = 0

    for box in boxes:
        cls_id = int(box.cls.item())

        if cls_id != PERSON_CLASS_ID:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        area = (x2 - x1) * (y2 - y1)

        if area > best_area:
            best_area = area
            best_box = [x1, y1, x2, y2]

    return best_box


# =========================
# Детекция падений на видео
# =========================

def detect_falls_in_video():
    print(f"Device: {DEVICE}")

    yolo = YOLO(YOLO_MODEL_PATH)
    lstm_model = load_lstm_model(LSTM_MODEL_PATH, DEVICE)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_buffer = deque(maxlen=WINDOW_SIZE)

    frame_id = 0
    last_prob = 0.0
    last_label = "normal"

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        results = yolo(frame, verbose=False)
        result = results[0]

        person_box = get_largest_person_box(result)

        if person_box is not None:
            person_tensor = crop_person(frame, person_box)

            if person_tensor is not None:
                frame_buffer.append(person_tensor)

            x1, y1, x2, y2 = map(int, person_box)

            box_color = (0, 0, 255) if last_prob >= THRESHOLD else (0, 255, 0)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2,
            )

        if len(frame_buffer) == WINDOW_SIZE and frame_id % STRIDE == 0:
            sequence = torch.stack(list(frame_buffer))
            sequence = sequence.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logits = lstm_model(sequence)
                probs = torch.softmax(logits, dim=1)

                last_prob = probs[0, 1].item()
                last_label = "FALL / INCIDENT" if last_prob >= THRESHOLD else "normal"

        label_color = (0, 0, 255) if last_prob >= THRESHOLD else (0, 255, 0)

        cv2.putText(
            frame,
            f"{last_label}: {last_prob:.2f}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            label_color,
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"frame: {frame_id}",
            (30, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frame_id += 1

    cap.release()
    writer.release()

    print(f"Готово. Видео сохранено: {OUTPUT_PATH}")


if __name__ == "__main__":
    detect_falls_in_video()

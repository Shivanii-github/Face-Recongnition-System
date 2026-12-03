
import os
import cv2
import torch
import joblib
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

# Paths and settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REFERENCE_PATH = os.path.join(BASE_DIR, "models", "face_references.pkl")

THRESHOLD = 0.70
CAMERA_INDEX = 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load saved reference embeddings
data = joblib.load(REFERENCE_PATH)
references = data["embeddings"]

print("Loaded people:", list(references.keys()))
print("Device:", device)

# Initialize MTCNN and FaceNet
detector = MTCNN(
    image_size=160,
    margin=10,
    keep_all=True,
    device=device
)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)


# Recognize a face using cosine similarity
def recognize_face(embedding):
    embedding = embedding / (np.linalg.norm(embedding) + 1e-10)

    best_name = "UNIDENTIFIED"
    best_score = -1.0

    for name, person_embeddings in references.items():
        similarities = person_embeddings @ embedding
        score = float(np.max(similarities))

        if score > best_score:
            best_score = score
            best_name = name

    if best_score < THRESHOLD:
        return "UNIDENTIFIED", best_score

    return best_name, best_score


# Start webcam
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Webcam started. Press Q to quit.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        boxes, _ = detector.detect(image)
        faces = detector(image)

        if boxes is not None and faces is not None:

            if faces.ndim == 3:
                faces = faces.unsqueeze(0)

            count = min(len(boxes), len(faces))
            faces = faces[:count].to(device)

            with torch.inference_mode():
                embeddings = facenet(faces).cpu().numpy()

            for box, embedding in zip(boxes[:count], embeddings):

                name, score = recognize_face(embedding)

                color = (0, 200, 0) if name != "UNIDENTIFIED" else (0, 0, 255)

                x1, y1, x2, y2 = map(int, box)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1] - 1, x2)
                y2 = min(frame.shape[0] - 1, y2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label = (
                    f"{name} | {score:.0%}"
                    if name != "UNIDENTIFIED"
                    else name
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam stopped.")

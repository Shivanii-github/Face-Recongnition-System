
import os
import joblib
import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIRS = [
    os.path.join(BASE_DIR, "Data", "Train"),
    os.path.join(BASE_DIR, "Data", "Augmented")
]

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_PATH = os.path.join(MODEL_DIR, "face_references.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 50)
print("FACENET EMBEDDING GENERATION")
print("Device:", device)
print("=" * 50)

detector = MTCNN(
    image_size=160,
    margin=10,
    keep_all=False,
    device=device
)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

reference_embeddings = {}
reference_counts = {}

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Process original and augmented images
for data_dir in DATA_DIRS:

    if not os.path.isdir(data_dir):
        print("Folder not found:", data_dir)
        continue

    print("\nDataset:", os.path.basename(data_dir))

    for person in sorted(os.listdir(data_dir)):

        person_dir = os.path.join(data_dir, person)

        if not os.path.isdir(person_dir):
            continue

        if person not in reference_embeddings:
            reference_embeddings[person] = []

        count = 0

        for filename in sorted(os.listdir(person_dir)):

            if not filename.lower().endswith(valid_extensions):
                continue

            image_path = os.path.join(person_dir, filename)

            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    face = detector(image)

                if face is None:
                    continue

                with torch.inference_mode():
                    embedding = facenet(
                        face.unsqueeze(0).to(device)
                    ).cpu().numpy()[0]

                embedding = embedding / (
                    np.linalg.norm(embedding) + 1e-10
                )

                reference_embeddings[person].append(
                    embedding.astype(np.float32)
                )

                count += 1

            except Exception as error:
                print(f"Skipped {filename}: {error}")

        reference_counts.setdefault(person, {})
        reference_counts[person][os.path.basename(data_dir)] = count

        print(f"{person}: {count} embeddings generated")

# Convert lists into NumPy arrays
for person in reference_embeddings:
    reference_embeddings[person] = np.asarray(
        reference_embeddings[person],
        dtype=np.float32
    )

# Remove identities without usable embeddings
reference_embeddings = {
    person: embeddings
    for person, embeddings in reference_embeddings.items()
    if len(embeddings) > 0
}

if not reference_embeddings:
    raise RuntimeError("No face embeddings generated!")

# Save all reference embeddings
joblib.dump(
    {
        "embeddings": reference_embeddings,
        "counts": reference_counts,
        "model_name": "FaceNet InceptionResnetV1 VGGFace2"
    },
    OUTPUT_PATH
)

print("\n" + "=" * 50)
print("EMBEDDING GENERATION COMPLETED")
print("=" * 50)

for person, embeddings in reference_embeddings.items():
    print(f"{person}: {len(embeddings)} total embeddings")

print("\nSaved at:", OUTPUT_PATH)

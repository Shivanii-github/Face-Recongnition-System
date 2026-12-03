
import os
from PIL import Image, ImageEnhance

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR = os.path.join(BASE_DIR, "Data", "Train")
OUTPUT_DIR = os.path.join(BASE_DIR, "Data", "Augmented")

os.makedirs(OUTPUT_DIR, exist_ok=True)

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

total_original = 0
total_augmented = 0

print("=" * 50)
print("DATA AUGMENTATION STARTED")
print("=" * 50)

for person in sorted(os.listdir(INPUT_DIR)):

    person_dir = os.path.join(INPUT_DIR, person)

    if not os.path.isdir(person_dir):
        continue

    output_person_dir = os.path.join(OUTPUT_DIR, person)
    os.makedirs(output_person_dir, exist_ok=True)

    print(f"\nProcessing: {person}")

    for filename in sorted(os.listdir(person_dir)):

        if not filename.lower().endswith(valid_extensions):
            continue

        image_path = os.path.join(person_dir, filename)
        name = os.path.splitext(filename)[0]

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")

            total_original += 1

            # 1. Horizontal flip
            flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            flipped.save(os.path.join(output_person_dir, f"{name}_flip.jpg"))

            # 2. Brightness adjustment
            bright = ImageEnhance.Brightness(image).enhance(1.15)
            bright.save(os.path.join(output_person_dir, f"{name}_bright.jpg"))

            # 3. Slight rotation
            rotated = image.rotate(
                7,
                resample=Image.Resampling.BICUBIC
            )
            rotated.save(os.path.join(output_person_dir, f"{name}_rotate.jpg"))

            # 4. Contrast adjustment
            contrast = ImageEnhance.Contrast(image).enhance(1.15)
            contrast.save(os.path.join(output_person_dir, f"{name}_contrast.jpg"))

            total_augmented += 4

        except Exception as error:
            print(f"Skipped {filename}: {error}")

    print(f"Completed: {person}")

print("\n" + "=" * 50)
print("AUGMENTATION COMPLETED")
print("Original images processed:", total_original)
print("Augmented images created:", total_augmented)
print("Total images:", total_original + total_augmented)
print("Saved in:", OUTPUT_DIR)
print("=" * 50)

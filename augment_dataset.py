import cv2
import os
import numpy as np

DATASET_DIR = "dataset/images"
AUG_PER_IMAGE = 3

def augment_image(img):
    h, w = img.shape

    aug_images = []

    # Rotasi
    angle = np.random.uniform(-10, 10)
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    aug_images.append(cv2.warpAffine(img, M, (w, h)))

    # Translasi
    tx, ty = np.random.randint(-3, 3), np.random.randint(-3, 3)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    aug_images.append(cv2.warpAffine(img, M, (w, h)))

    # Noise
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    aug_images.append(cv2.add(img, noise))

    return aug_images[:AUG_PER_IMAGE]

for label in os.listdir(DATASET_DIR):
    folder = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(folder):
        continue

    files = [f for f in os.listdir(folder) if f.endswith(".png")]

    for file in files:
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        aug_imgs = augment_image(img)

        for i, aug in enumerate(aug_imgs):
            new_name = file.replace(".png", f"_aug{i}.png")
            cv2.imwrite(os.path.join(folder, new_name), aug)

print("Augmentation selesai.")

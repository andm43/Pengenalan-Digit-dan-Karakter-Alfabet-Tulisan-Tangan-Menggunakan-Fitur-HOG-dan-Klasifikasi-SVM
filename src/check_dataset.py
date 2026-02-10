import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR  = os.path.join(BASE_DIR, "dataset", "images")

print("Script dir:", BASE_DIR)
print("Image dir :", IMG_DIR)

total = 0
if not os.path.exists(IMG_DIR):
    print("dataset/images NOT FOUND")
else:
    for label in os.listdir(IMG_DIR):
        label_dir = os.path.join(IMG_DIR, label)
        if not os.path.isdir(label_dir):
            continue
        imgs = [f for f in os.listdir(label_dir)
                if f.lower().endswith((".png",".jpg",".jpeg",".bmp",".tif",".tiff"))]
        print(label, ":", len(imgs))
        total += len(imgs)

print("Total images:", total)

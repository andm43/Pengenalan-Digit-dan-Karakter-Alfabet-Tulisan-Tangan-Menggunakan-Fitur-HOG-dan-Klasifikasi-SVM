import os

DATASET_DIR = "dataset/images"
EXTS = (".png", ".jpg", ".jpeg", ".bmp")

def rename_in_folder(folder_path, label):
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(EXTS)]
    files.sort()

    # Step 1: rename sementara
    temp_names = []
    for i, file in enumerate(files):
        old_path = os.path.join(folder_path, file)
        temp_name = f"temp_{i}.png"
        temp_path = os.path.join(folder_path, temp_name)

        os.rename(old_path, temp_path)
        temp_names.append(temp_name)

    # Step 2: rename final
    for idx, temp_name in enumerate(temp_names, start=1):
        temp_path = os.path.join(folder_path, temp_name)
        new_name = f"{label}{idx}.png"
        new_path = os.path.join(folder_path, new_name)

        os.rename(temp_path, new_path)
        print(f"{temp_name} -> {new_name}")

def main():
    for label in sorted(os.listdir(DATASET_DIR)):
        folder_path = os.path.join(DATASET_DIR, label)
        if os.path.isdir(folder_path):
            print(f"\nProcessing folder: {label}")
            rename_in_folder(folder_path, label)

    print("\nRename selesai.")

if __name__ == "__main__":
    main()

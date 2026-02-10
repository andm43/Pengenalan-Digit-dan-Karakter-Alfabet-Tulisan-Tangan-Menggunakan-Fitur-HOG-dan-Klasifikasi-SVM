import os, csv

BASE = os.path.join(os.path.dirname(__file__), "dataset", "images")
OUT = os.path.join(os.path.dirname(__file__), "dataset", "labels.csv")

rows = []
for label in sorted(os.listdir(BASE)):
    d = os.path.join(BASE, label)
    if not os.path.isdir(d): 
        continue
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".png",".jpg",".jpeg",".bmp",".tif",".tiff")):
            rows.append((os.path.join("dataset","images",label,fn), label))

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file_name","label"])
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT}")
import cv2
import numpy as np
import sys
from pathlib import Path

def analyze(path):
    print(f"--- Analyzing {path.name} ---")
    img = cv2.imread(str(path))
    if img is None:
        print("Failed to load")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"Gray Mean: {np.mean(gray):.2f}, Std: {np.std(gray):.2f}")
    print(f"Gray Percentiles [5, 25, 50, 75, 95]: {np.percentile(gray, [5, 25, 50, 75, 95])}")

    b, g, r = cv2.split(img)
    print(f"Blue Mean: {np.mean(b):.2f}")
    print(f"Red Mean: {np.mean(r):.2f}")

    # Check how many pixels are > 200 (current threshold)
    count_over_200 = np.sum(gray > 200)
    total = gray.size
    print(f"Pixels > 200: {count_over_200} ({count_over_200/total*100:.1f}%)")
    
    # Check pixels > 150
    count_over_150 = np.sum(gray > 150)
    print(f"Pixels > 150: {count_over_150} ({count_over_150/total*100:.1f}%)")

files = [
    "/Users/rattee/Desktop/SeniorProject/Canopy_2/Test/sky.jpg",
    "/Users/rattee/Desktop/SeniorProject/Canopy_2/Test/should be no.jpg",
    "/Users/rattee/Desktop/SeniorProject/Canopy_2/Test/1.jpg"
]

for f in files:
    analyze(Path(f))

from skimage.feature import hog
import numpy as np

def extract_features(img):
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm='L2-Hys'
    )
    return feat.astype(np.float32)

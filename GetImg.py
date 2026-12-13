import cv2
import numpy as np

def get_img(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR).astype(np.float32)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    return img
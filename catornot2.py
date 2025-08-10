import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

os.system('cls||clear')

model = tf.keras.applications.MobileNetV2(weights='imagenet')

img = cv2.imread('cat.jpg')
img = cv2.resize(img, (224, 224))
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(np.array(img))
img_array = np.expand_dims(img_array, axis=0)
predictions = model.predict(img_array)
decoded_predictions = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=5)[0]

cat_found = any(['cat' in label for (_, label, _) in decoded_predictions])

if cat_found:
    print("มีแมวในภาพ")
else:
    print("ไม่มีแมวในภาพ")
import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator # type: ignore
from keras.models import Sequential # type: ignore
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import cv2

# สร้าง Data Augmentation สำหรับชุดฝึก
train_datagen = ImageDataGenerator(
    rescale=1./255,         # ปรับค่าสีให้อยู่ในช่วง 0-1 (Normalize)
    shear_range=0.2,        # ปรับภาพให้เอียง
    zoom_range=0.2,         # ปรับซูมภาพ
    horizontal_flip=True    # พลิกภาพในแนวนอนแบบสุ่ม
)

# โหลดภาพจากโฟลเดอร์ training_set พร้อมปรับขนาดภาพ
train_generator = train_datagen.flow_from_directory(
    'dataset/training_set', # โฟลเดอร์ชุดฝึก
    target_size=(64, 64),   # ปรับขนาดภาพเป็น 64x64 พิกเซล
    batch_size=32,          # จำนวนภาพในแต่ละ batch
    class_mode='binary'     # จำแนกภาพเป็น 2 กลุ่ม (binary classification)
)

# สร้าง Data Augmentation สำหรับชุดทดสอบ
test_datagen = ImageDataGenerator(rescale=1./255)  # Normalize ข้อมูล
test_generator = test_datagen.flow_from_directory(
    'dataset/test_set',     # โฟลเดอร์ชุดทดสอบ
    target_size=(64, 64),   # ปรับขนาดภาพเป็น 64x64 พิกเซล
    batch_size=32,          # จำนวนภาพในแต่ละ batch
    class_mode='binary'     # จำแนกภาพเป็น 2 กลุ่ม (binary classification)
)

# สร้างโมเดล CNN แบบ Sequential
model = Sequential()

# เพิ่มเลเยอร์ Convolutional ชั้นที่ 1 และ Max Pooling
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3))) # ฟิลเตอร์ 32 ขนาด 3x3
model.add(MaxPooling2D(pool_size=(2, 2))) # ลดขนาดภาพครึ่งหนึ่ง (2x2)

# เพิ่มเลเยอร์ Convolutional ชั้นที่ 2 และ Max Pooling
model.add(Conv2D(32, (3, 3), activation='relu')) # ฟิลเตอร์ 32 ขนาด 3x3
model.add(MaxPooling2D(pool_size=(2, 2))) # ลดขนาดภาพครึ่งหนึ่ง (2x2)

# แปลงข้อมูลภาพเป็นเวกเตอร์ 1 มิติ
model.add(Flatten())

# เพิ่ม Fully Connected Layer
model.add(Dense(units=128, activation='relu')) # 128 นิวรอนพร้อม ReLU
model.add(Dense(units=1, activation='sigmoid')) # นิวรอน 1 ตัวสำหรับ binary classification (sigmoid)

# คอมไพล์โมเดล
model.compile(
    optimizer='adam',               # ใช้ Adam optimizer
    loss='binary_crossentropy',     # ใช้ฟังก์ชัน loss สำหรับ binary classification
    metrics=['accuracy']            # ติดตามค่า accuracy
)

# ฝึกโมเดล
history = model.fit(
    train_generator,                # ชุดข้อมูลฝึก
    steps_per_epoch=100,            # จำนวนรอบการใช้ข้อมูลฝึกใน 1 epoch
    epochs=10,                      # จำนวน epoch
    validation_data=test_generator, # ชุดข้อมูลทดสอบ
    validation_steps=50             # จำนวนรอบการใช้ข้อมูลทดสอบใน 1 epoch
)

# ฟังก์ชันสำหรับทำนายภาพ
def predict_image(filepath):
    img = cv2.imread(filepath)        # โหลดภาพ
    img = cv2.resize(img, (64, 64))   # ปรับขนาดภาพเป็น 64x64 พิกเซล
    img = img / 255.0                 # Normalize ค่าพิกเซล
    img = np.expand_dims(img, axis=0) # เพิ่มมิติสำหรับ batch
    result = model.predict(img)       # ทำนายผลลัพธ์
    if result[0][0] >= 0.5:           # หากค่าความน่าจะเป็น >= 0.5
        print("มีแมวในภาพ")          # ทำนายว่า "มีแมว"
    else:
        print("ไม่มีแมวในภาพ")       # ทำนายว่า "ไม่มีแมว"

# เรียกใช้งานฟังก์ชัน predict_image
predict_image('cat2.jpg')             # ทดสอบโมเดลด้วยภาพชื่อ cat2.jpg

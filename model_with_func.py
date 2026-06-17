import numpy as np
from PIL import Image
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

def extract_features(img):
    try:
        img = img.convert('RGB').resize((224, 224))
        img = np.array(img)

        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)

        features = model.predict(img, verbose=0)

        feat = features.flatten()

        if np.isnan(feat).any():
            return None

        return feat

    except Exception as e:
        print("Error:", e)
        return None
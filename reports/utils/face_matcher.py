import cv2
import numpy as np
import pickle
from .models import MissingPerson

# Load pretrained OpenCV DNN model
MODEL_FILE = "face_models/res10_300x300_ssd_iter_140000.caffemodel"
CONFIG_FILE = "face_models/deploy.prototxt"
face_net = cv2.dnn.readNetFromCaffe(CONFIG_FILE, MODEL_FILE)


def get_face_embedding(image):
    """Detect first face and return embedding"""
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    if detections.shape[2] > 0:
        i = np.argmax(detections[0, 0, :, 2])
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            face = image[startY:endY, startX:endX]
            face = cv2.resize(face, (100, 100))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            return face.flatten()[:512]
    return None


def find_matching_faces(crowd_image_path, threshold=0.6):
    """Compare faces in crowd image with DB encodings"""
    image = cv2.imread(crowd_image_path)
    (h, w) = image.shape[:2]

    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    matches = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            face = image[startY:endY, startX:endX]
            face = cv2.resize(face, (100, 100))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            embedding = face.flatten()[:512]

            # Compare with DB
            for person in MissingPerson.objects.exclude(encoding=None):
                db_embedding = pickle.loads(person.encoding)
                dist = np.linalg.norm(db_embedding - embedding)

                if dist < threshold:  # ✅ Match found
                    matches.append((person, (startX, startY, endX, endY)))

    return matches

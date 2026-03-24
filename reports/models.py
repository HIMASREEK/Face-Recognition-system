from django.db import models

import cv2
import numpy as np
import pickle
import os

STATUS_CHOICES = (
    ('Missing', 'Missing'),
    ('Found', 'Found'),
)


# Load pretrained face detection model once
MODEL_FILE = "face_models/res10_300x300_ssd_iter_140000.caffemodel"
CONFIG_FILE = "face_models/deploy.prototxt"
face_net = cv2.dnn.readNetFromCaffe(CONFIG_FILE, MODEL_FILE)


class MissingPerson(models.Model):
    name = models.CharField(max_length=150)
    age = models.PositiveIntegerField(null=True, blank=True)
    description = models.TextField(blank=True)
    last_seen_location = models.CharField(max_length=255, blank=True)
    photo = models.ImageField(upload_to='uploads/photos/')
    thumbnail = models.ImageField(upload_to='uploads/thumbs/', null=True, blank=True)

    encoding = models.BinaryField(null=True, blank=True)  # store face embedding

    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Missing')
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.status})"


    def save(self, *args, **kwargs):
        """Override save() to generate face embedding from photo"""
        super().save(*args, **kwargs)  # save image first

        if self.photo and not self.encoding:
            try:
                image_path = self.photo.path
                image = cv2.imread(image_path)
                (h, w) = image.shape[:2]

                # Detect faces
                blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                             (300, 300), (104.0, 177.0, 123.0))
                face_net.setInput(blob)
                detections = face_net.forward()

                if detections.shape[2] > 0:
                    # Take the first detected face
                    i = np.argmax(detections[0, 0, :, 2])
                    confidence = detections[0, 0, i, 2]

                    if confidence > 0.5:
                        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                        (startX, startY, endX, endY) = box.astype("int")

                        face = image[startY:endY, startX:endX]
                        face = cv2.resize(face, (100, 100))  # normalize size
                        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                        embedding = face.flatten()[:512]  # simple embedding

                        self.encoding = pickle.dumps(embedding)
                        super().save(update_fields=['encoding'])
            except Exception as e:
                print(f"⚠️ Face embedding failed for {self.name}: {e}")


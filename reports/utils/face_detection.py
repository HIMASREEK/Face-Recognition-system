import cv2
from deepface import DeepFace

def detect_faces(image_path):
    """
    Detects faces in an image using DeepFace and returns cropped face regions.
    """
    try:
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            return []

        # DeepFace detection
        detections = DeepFace.detectFace(img_path=image_path, 
                                         detector_backend="opencv",  # or mtcnn / retinaface for better accuracy
                                         enforce_detection=False)

        # DeepFace returns normalized face (224x224 RGB)
        # Convert back to BGR for consistency with OpenCV
        face_bgr = cv2.cvtColor((detections * 255).astype("uint8"), cv2.COLOR_RGB2BGR)

        return [face_bgr]  # always return as list

    except Exception as e:
        print("Face detection error:", e)
        return []

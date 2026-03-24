import os
import cv2
import pickle
import uuid
from django.shortcuts import render, redirect, get_object_or_404
from django.core.files.storage import FileSystemStorage
from django.conf import settings
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity
from rest_framework import viewsets
from .models import MissingPerson
from .forms import MissingPersonForm
from .serializers import MissingPersonSerializer

# ---------------------------
# Ensure directories exist
# ---------------------------
UPLOAD_DIRS = [
    os.path.join(settings.MEDIA_ROOT, "uploads/crowd"),
    os.path.join(settings.MEDIA_ROOT, "uploads/crops"),
    os.path.join(settings.MEDIA_ROOT, "uploads/photos"),
    os.path.join(settings.MEDIA_ROOT, "uploads/search")
]

for d in UPLOAD_DIRS:
    os.makedirs(d, exist_ok=True)

# ---------------------------
# Home Page
# ---------------------------
def home(request):
    return render(request, "reports/home.html")


# ---------------------------
# Register face embedding
# ---------------------------
def register_face(photo_path, person):
    try:
        embedding = DeepFace.represent(img_path=photo_path, model_name="Facenet")[0]['embedding']
        person.encoding = pickle.dumps(embedding)
        person.save()
    except Exception as e:
        print("Error extracting embedding:", e)


# ---------------------------
# Add new missing person
# ---------------------------
def add_person(request):
    if request.method == 'POST':
        form = MissingPersonForm(request.POST, request.FILES)
        if form.is_valid():
            person = form.save()
            register_face(person.photo.path, person)
            return redirect('home')
    else:
        form = MissingPersonForm()
    return render(request, 'reports/add_person.html', {'form': form})


# ---------------------------
# List all persons
# ---------------------------
def person_list(request):
    people = MissingPerson.objects.all()
    return render(request, 'reports/person_list.html', {'people': people})


# ---------------------------
# Search by face in uploaded image (fixed paths + encircling)
# ---------------------------
def search_by_face(request):
    results = []                  # list of tuples: (MissingPerson, cropped_face_url)
    faces_found = 0
    uploaded_image_url = None
    annotated_image_url = None

    if request.method == "POST" and request.FILES.get("photo"):
        uploaded_file = request.FILES["photo"]

        # Save uploaded file inside MEDIA_ROOT/uploads/search
        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, "uploads/search"))
        safe_name = uploaded_file.name.replace(" ", "_")
        filename = fs.save(safe_name, uploaded_file)
        search_image_path = fs.path(filename)
        uploaded_image_url = settings.MEDIA_URL + "uploads/search/" + filename

        try:
            # Load original uploaded image
            orig_img = cv2.imread(search_image_path)
            if orig_img is None:
                raise ValueError("Could not read uploaded image with cv2.imread")

            # Detect faces
            faces = DeepFace.extract_faces(img_path=search_image_path, enforce_detection=False)
            faces_found = len(faces)

            # For each detected face
            for idx, face in enumerate(faces):
                detected_face_img = face["face"]  # RGB

                # Ensure uint8 type
                if detected_face_img.dtype != 'uint8':
                    if detected_face_img.max() <= 1.0:
                        detected_face_img = (detected_face_img * 255).astype('uint8')
                    else:
                        detected_face_img = detected_face_img.astype('uint8')

                # Compute embedding for detected face
                detected_encoding = DeepFace.represent(
                    img_path=detected_face_img,
                    model_name="Facenet",
                    enforce_detection=False
                )[0]['embedding']

                # Save cropped face
                crop_filename = f"crop_{uuid.uuid4().hex}.jpg"
                crop_path = os.path.join(settings.MEDIA_ROOT, "uploads/crops", crop_filename)
                cv2.imwrite(crop_path, cv2.cvtColor(detected_face_img, cv2.COLOR_RGB2BGR))
                cropped_face_url = settings.MEDIA_URL + "uploads/crops/" + crop_filename

                # Compare against DB
                for person in MissingPerson.objects.all():
                    if person.encoding:
                        db_embedding = pickle.loads(person.encoding)
                        sim = cosine_similarity([detected_encoding], [db_embedding])[0][0]

                        if sim > 0.6:  # threshold -> match
                            results.append((person, cropped_face_url))

                            # Draw circle on orig_img
                            face_area = face.get("facial_area", {})
                            if {'x', 'y', 'w', 'h'}.issubset(face_area.keys()):
                                left = int(face_area['x'])
                                top = int(face_area['y'])
                                right = left + int(face_area['w'])
                                bottom = top + int(face_area['h'])
                            else:
                                continue

                            center = ((left + right) // 2, (top + bottom) // 2)
                            radius = max((right - left) // 2, (bottom - top) // 2, 10)
                            cv2.circle(orig_img, center, radius, (0, 255, 0), 3)

            # Save annotated image
            annotated_filename = f"annotated_{uuid.uuid4().hex}.jpg"
            annotated_path = os.path.join(settings.MEDIA_ROOT, "uploads/search", annotated_filename)
            cv2.imwrite(annotated_path, orig_img)
            annotated_image_url = settings.MEDIA_URL + "uploads/search/" + annotated_filename

        except Exception as e:
            print("Face search error:", e)

    return render(request, "reports/search_face.html", {
        "results": results,
        "faces_found": faces_found,
        "uploaded_image_url": uploaded_image_url,
        "annotated_image_url": annotated_image_url,
    })


# ---------------------------
# Detect missing persons in a crowd (minor path fixes only)
# ---------------------------
def find_missing_in_crowd(request):
    match_found = False
    crowd_result_url = None
    missing_image_url = None
    matches_info = []

    if request.method == "POST" and request.FILES.get("crowd_image") and request.FILES.get("missing_image"):
        crowd_file = request.FILES["crowd_image"]
        missing_file = request.FILES["missing_image"]

        # Save crowd image
        fs_crowd = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, "uploads/crowd"))
        crowd_filename = fs_crowd.save(crowd_file.name.replace(" ", "_"), crowd_file)
        crowd_path = fs_crowd.path(crowd_filename)

        # Save missing person image
        fs_missing = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, "uploads/photos"))
        missing_filename = fs_missing.save(missing_file.name.replace(" ", "_"), missing_file)
        missing_path = fs_missing.path(missing_filename)
        missing_image_url = settings.MEDIA_URL + "uploads/photos/" + missing_filename

        crowd_img = cv2.imread(crowd_path)
        if crowd_img is None:
            print("Could not read crowd image")
            return render(request, "reports/crowd_search.html", {
                "matches_info": matches_info,
                "annotated_image_url": crowd_result_url,
                "match_found": match_found,
                "missing_persons": MissingPerson.objects.filter(status="Missing")
            })

        faces = DeepFace.extract_faces(img_path=crowd_path, enforce_detection=False)

        try:
            missing_encoding = DeepFace.represent(img_path=missing_path, model_name="Facenet", enforce_detection=False)[0]['embedding']
        except Exception as e:
            print("Error computing missing encoding:", e)
            missing_encoding = None

        for face in faces:
            detected_face_img = face["face"]
            if detected_face_img.dtype != 'uint8':
                if detected_face_img.max() <= 1.0:
                    detected_face_img = (detected_face_img * 255).astype('uint8')
                else:
                    detected_face_img = detected_face_img.astype('uint8')

            detected_encoding = DeepFace.represent(img_path=detected_face_img, model_name="Facenet", enforce_detection=False)[0]['embedding']

            if missing_encoding is not None:
                sim = cosine_similarity([detected_encoding], [missing_encoding])[0][0]
                if sim > 0.6:
                    match_found = True

                    crop_filename = f"detected_{uuid.uuid4().hex}.jpg"
                    detected_crop_path = os.path.join(settings.MEDIA_ROOT, "uploads/crops", crop_filename)
                    cv2.imwrite(detected_crop_path, cv2.cvtColor(detected_face_img, cv2.COLOR_RGB2BGR))
                    detected_crop_url = settings.MEDIA_URL + "uploads/crops/" + crop_filename

                    face_area = face.get("facial_area", {})
                    if {'x', 'y', 'w', 'h'}.issubset(face_area.keys()):
                        left = int(face_area['x'])
                        top = int(face_area['y'])
                        right = left + int(face_area['w'])
                        bottom = top + int(face_area['h'])
                        cv2.circle(crowd_img, ((left + right) // 2, (top + bottom) // 2),
                                   max((right - left) // 2, (bottom - top) // 2, 10), (0, 255, 0), 3)

                    matches_info.append({
                        "name": "Uploaded Missing Person",
                        "missing_face_url": missing_image_url,
                        "detected_face_url": detected_crop_url
                    })

        # Save annotated crowd image
        annotated_filename = f"annotated_{uuid.uuid4().hex}.jpg"
        annotated_path = os.path.join(settings.MEDIA_ROOT, "uploads/crowd", annotated_filename)
        cv2.imwrite(annotated_path, crowd_img)
        crowd_result_url = settings.MEDIA_URL + "uploads/crowd/" + annotated_filename

    return render(request, "reports/crowd_search.html", {
        "matches_info": matches_info,
        "annotated_image_url": crowd_result_url,
        "match_found": match_found,
        "missing_persons": MissingPerson.objects.filter(status="Missing")
    })


# ---------------------------
# Admin Dashboard
# ---------------------------
def admin_dashboard(request):
    cases = MissingPerson.objects.all()
    return render(request, 'reports/admin_dashboard.html', {'cases': cases})


# ---------------------------
# Update Status
# ---------------------------
def update_status(request, pk):
    person = get_object_or_404(MissingPerson, pk=pk)
    if request.method == "POST":
        new_status = request.POST.get("status")
        if new_status in ["Missing", "Found"]:
            person.status = new_status
            person.save()
        return redirect("admin_dashboard")
    return redirect("admin_dashboard")


# ---------------------------
# DRF ViewSet
# ---------------------------
class MissingPersonViewSet(viewsets.ModelViewSet):
    queryset = MissingPerson.objects.all()
    serializer_class = MissingPersonSerializer

import cv2
import os
import deepface as DeepFace
import numpy as np

# =======================   
# Load Database
# =======================
def build_embeddings(db_path="faces", model="ArcFace"):
    embeddings = {}
    for person in os.listdir(db_path):
        person_dir = os.path.join(db_path, person)
        if not os.path.isdir(person_dir):
            continue
        person_embeds = []
        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            try:
                reps = DeepFace.represent(img_path=img_path, model_name=model, enforce_detection=True)
                if reps and "embedding" in reps[0]:
                    person_embeds.append(reps[0]["embedding"])
            except Exception as e:
                print(f"Skipping {img_file}: {e}")
        if person_embeds:
            embeddings[person] = np.mean(person_embeds, axis=0)  # average embedding
    return embeddings

# Cosine distance
def cosine_distance(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Identify faces in frame
def recognize_faces(frame, db, model="ArcFace", threshold=0.3):
    results = []
    try:
        reps = DeepFace.represent(frame, model_name=model, detector_backend="retinaface", enforce_detection=False)
    except:
        return results
    for r in reps:
        q = np.array(r["embedding"])
        best_name, best_dist = "Unknown", 1.0
        for name, emb in db.items():
            dist = cosine_distance(q, emb)
            if dist < best_dist:
                best_name, best_dist = name, dist
        if best_dist < threshold:
            results.append((r["facial_area"], best_name, best_dist))
        else:
            results.append((r["facial_area"], "Unknown", best_dist))
    return results

# =======================
# Main App
# =======================
if __name__ == "__main__":
    print("Building face database...")
    db = build_embeddings("faces")
    print(f"Loaded {len(db)} people: {list(db.keys())}")

    cap = cv2.VideoCapture(0)  # webcam
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = recognize_faces(frame, db)
        for (x,y,w,h), name, dist in results:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"{name} ({dist:.2f})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break
    cap.release()
    cv2.destroyAllWindows()

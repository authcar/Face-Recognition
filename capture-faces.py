import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

name = input("Masukkan nama kamu: ").strip().lower().replace(" ", "-")
save_dir = os.path.join(BASE_DIR, "images", name)
os.makedirs(save_dir, exist_ok=True)

face_cascade = cv2.CascadeClassifier(os.path.join(BASE_DIR, "cascades", "data", "haarcascade_frontalface_alt2.xml"))

cap = cv2.VideoCapture(0)
count = 0
MAX_PHOTOS = 50  # ambil 50 foto otomatis

print(f"Bersiap... akan mengambil {MAX_PHOTOS} foto. Gerakkan kepala pelan-pelan!")

while count < MAX_PHOTOS:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        count += 1
        roi = frame[y:y+h, x:x+w]
        filename = os.path.join(save_dir, f"{count}.jpg")
        cv2.imwrite(filename, roi)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Foto: {count}/{MAX_PHOTOS}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Capture Wajah - tekan Q untuk berhenti", frame)
    if cv2.waitKey(200) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Selesai! {count} foto tersimpan di: {save_dir}")
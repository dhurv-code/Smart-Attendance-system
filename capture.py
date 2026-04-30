import cv2
import os

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# 🔥 Take input from user
user_name = input("Enter user name: ").strip()

save_path = f"dataset/{user_name}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        file_name = f"{save_path}/face_{count}.jpg"
        cv2.imwrite(file_name, face)

        count += 1

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        break   # ✅ only one face per frame

    cv2.imshow("Capture Faces", frame)

    if count >= 100:
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
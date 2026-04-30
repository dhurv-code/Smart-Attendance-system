import cv2
import os
from datetime import datetime
import json
    # loading pretrained face detector

base_dir = os.path.dirname(__file__)
xml_path = os.path.join(base_dir, "haarcascade_frontalface_default.xml")

face_cascade = cv2.CascadeClassifier(xml_path)

if face_cascade.empty():
    print("Error: Cascade file not loaded")

# load trained model
recognizer=cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/model.yml")

# label map

import json

with open("trainer/labels.json", "r") as f:
    label_map = json.load(f)

label_map = {int(k): v for k, v in label_map.items()}

# attendance file

os.makedirs("attendance",exist_ok=True)
attendance_file="attendance/attendance.csv"

# keep track to avoid duplicate entries

cap=cv2.VideoCapture(0)
marked=set()
# preventing from marking attendance multiple times in same day
existing_entries=set()

today=datetime.now().strftime("%Y-%m-%d")
if os.path.exists(attendance_file):
    with open(attendance_file,"r")as f:
        for line in f:
            name,timestamp=line.strip().split(",")
            date=timestamp.split(" ")[0]
            if date==today:
                existing_entries.add(name)

while True:
    ret, frame = cap.read()
        
    if not ret:
        break;
        
    # converting to gray scale
        
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        
    # Detecting faces
        
    faces=face_cascade.detectMultiScale(gray,1.3,5)
        
        # drawing rectangle around the faces
    for(x,y,w,h) in faces:
        face=gray[y:y+h,x:x+w]
        label, confidence=recognizer.predict(face)
        
        #lower confidence = better match
        if confidence<70:
            name=label_map[label]

            # mark attendance  once
            if name not in marked and name not in existing_entries:
                now=datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                with open(attendance_file,"a")as f:
                    f.write(f"{name},{now}\n")

                marked.add(name)
                existing_entries.add(name)
            text=f"{name} ({int(confidence)})"
        else:
            text="Unknown" 
            
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(frame,text,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
            
    cv2.imshow("Attendance System",frame)

        # Stop after 100 images
        
    if cv2.waitKey(1)& 0xFF == ord('q'):
        break
        
        
cap.release()
cv2.destroyAllWindows()
        
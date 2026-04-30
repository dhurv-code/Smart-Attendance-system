import cv2
import numpy as np
import os
import json

base_dir=os.path.dirname(__file__)
dataset_path=os.path.join(base_dir,"dataset")

faces=[]
labels=[]

label_map={}   #map name->numbers
current_label=0

# Reading dataset
for person_name in sorted(os.listdir(dataset_path)):
    person_path=os.path.join(dataset_path,person_name)
    
    if not os.path.isdir(person_path):
        continue
    images=os.listdir(person_path)
    if len(images)==0:
        continue

    label_map[current_label]=person_name

    for image_name in images:
        image_path=os.path.join(person_path,image_name)

        img=cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)

        if img is None:
            print("FAILED TO LOAD:", image_path)
            continue
        print("LOADED:", image_path)

        img=cv2.resize(img,(200,200))
        faces.append(img)
        labels.append(current_label)

    current_label+=1

# convert to numpy array
faces=np.array(faces)
labels=np.array(labels)


print("Faces:", len(faces), "Labels:", len(labels))
# create recogizer

recognizer=cv2.face.LBPHFaceRecognizer_create()

# train model

recognizer.train(faces,labels)

# save model
os.makedirs("trainer",exist_ok=True)
with open("trainer/labels.json", "w") as f:
    json.dump(label_map,f)

recognizer.save("trainer/model.yml")
print("Model trained successfully!")










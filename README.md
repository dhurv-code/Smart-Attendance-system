# 🎯 Smart Face Recognition Attendance System

A desktop-based attendance system built using **Python, OpenCV, and Tkinter** that automatically detects and recognizes faces and marks attendance in real time.

---

## 🚀 Features

* 📸 Face Detection using Haar Cascade
* 🧠 Face Recognition using LBPH algorithm
* 📝 Automatic Attendance Marking (CSV-based)
* 🚫 Duplicate Prevention (same person, same day)
* 👤 Multi-user support
* 🖥️ Simple GUI using Tkinter
* 🔄 Easy user registration and model training

---

## 🧱 Project Structure

```
face-attendance-system/
│
├── app.py                 # GUI application
├── capture.py             # Capture face images
├── train.py               # Train recognition model
├── attendance.py          # Run attendance system
│
├── dataset/               # Stored face images (auto-created)
├── trainer/               # Trained model + labels (auto-created)
├── attendance/            # Attendance CSV (auto-created)
│
├── haarcascade_frontalface_default.xml
├── requirements.txt
├── README.md
├── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone https://github.com/your-username/face-attendance-system.git
cd face-attendance-system
```

---

### 2. Create virtual environment (recommended)

```
python -m venv venv
venv\Scripts\activate   # Windows
```

---

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Step 1: Register a new user

```
python capture.py
```

* Enter username
* System captures ~100 face images

---

### Step 2: Train the model

```
python train.py
```

* Generates trained model (`model.yml`)
* Creates label mapping (`labels.json`)

---

### Step 3: Start attendance system

```
python app.py
```

* Opens GUI
* Detects and recognizes faces
* Marks attendance automatically

---

## 🧠 How It Works

1. Face images are captured and stored locally
2. Model is trained using LBPH algorithm
3. During attendance:

   * Face is detected
   * Recognized using trained model
   * Checked against existing records
   * Marked only once per day

---

## 📂 Data Handling

* All data is stored **locally on the user’s machine**
* The following are auto-generated:

  * `dataset/` → user face images
  * `trainer/` → trained model
  * `attendance/` → attendance records

👉 These folders are ignored in GitHub for:

* Privacy
* Reduced repo size
* Better portability

---

## ⚠️ Limitations

* Works on a single device
* No cloud/database integration
* Same-name users not uniquely handled
* Basic UI

---

## 🔮 Future Improvements

* 🔐 Add unique user ID system
* 🌐 Convert to web app (Flask/React)
* 🗄️ Database integration (SQLite/MongoDB)
* 🛡️ Anti-spoofing (blink detection)
* 📊 Dashboard for attendance analytics

---

## 🛠️ Tech Stack

* Python
* OpenCV
* NumPy
* Tkinter

---

## 👨‍💻 Author

Dhuruv Kumar Gupta
(https://github.com/dhurv-code)

---

## ⭐ If you found this useful

Give it a star ⭐ on GitHub!

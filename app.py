"""
Smart Attendance System - Main GUI Application
Face Recognition Attendance System using Tkinter
"""

import tkinter as tk
from tkinter import messagebox, ttk
import threading
import os
import sys

# Import backend functions from separate modules
try:
    from capture import capture_faces
except ImportError:
    # If capture_faces doesn't exist, create a wrapper
    def capture_faces(username):
        """Fallback capture function if module doesn't have the function"""
        import cv2
        import os
        
        face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        save_path = f"dataset/{username}"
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
                break
            
            cv2.imshow("Capture Faces", frame)
            
            if count >= 100:
                break
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return count

try:
    from train import train_model
except ImportError:
    # If train_model doesn't exist, create a wrapper
    def train_model():
        """Fallback training function if module doesn't have the function"""
        import cv2
        import numpy as np
        import os
        import json
        
        base_dir = os.path.dirname(__file__) if __file__ else "."
        dataset_path = os.path.join(base_dir, "dataset")
        
        faces = []
        labels = []
        label_map = {}
        current_label = 0
        
        for person_name in sorted(os.listdir(dataset_path)):
            person_path = os.path.join(dataset_path, person_name)
            
            if not os.path.isdir(person_path):
                continue
            images = os.listdir(person_path)
            if len(images) == 0:
                continue
            
            label_map[current_label] = person_name
            
            for image_name in images:
                image_path = os.path.join(person_path, image_name)
                img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                
                if img is None:
                    continue
                
                img = cv2.resize(img, (200, 200))
                faces.append(img)
                labels.append(current_label)
            
            current_label += 1
        
        if len(faces) == 0:
            raise ValueError("No faces found in dataset!")
        
        faces = np.array(faces)
        labels = np.array(labels)
        
        # Create and train LBPH recognizer
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(faces, labels)
        
        # Save model
        trainer_dir = os.path.join(base_dir, "trainer")
        os.makedirs(trainer_dir, exist_ok=True)
        recognizer.save(os.path.join(trainer_dir, "model.yml"))
        
        # Save labels
        with open(os.path.join(trainer_dir, "labels.json"), "w") as f:
            json.dump(label_map, f)
        
        return True

try:
    from attendance import start_attendance
except ImportError:
    # If start_attendance doesn't exist, create a wrapper
    def start_attendance():
        """Fallback attendance function if module doesn't have the function"""
        import cv2
        import os
        import datetime
        import numpy as np
        import json
        
        base_dir = os.path.dirname(__file__) if __file__ else "."
        trainer_dir = os.path.join(base_dir, "trainer")
        
        # Load model and labels
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        model_path = os.path.join(trainer_dir, "model.yml")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model not found! Please train the model first.")
        
        recognizer.read(model_path)
        
        with open(os.path.join(trainer_dir, "labels.json"), "r") as f:
            label_map = json.load(f)
        
        # Reverse label map
        id_to_name = {v: k for k, v in label_map.items()}
        
        face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        cap = cv2.VideoCapture(0)
        
        # Attendance records
        attendance_file = os.path.join(base_dir, "attendance", "attendance.csv")
        os.makedirs(os.path.dirname(attendance_file), exist_ok=True)
        
        recognized_today = set()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))
                
                label, confidence = recognizer.predict(face)
                
                if label in id_to_name:
                    name = id_to_name[label]
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Mark attendance
                    if name not in recognized_today:
                        recognized_today.add(name)
                        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        with open(attendance_file, "a") as f:
                            f.write(f"{name},{timestamp}\n")
            
            cv2.imshow("Attendance", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


class SmartAttendanceSystem:
    """Main GUI Application for Face Recognition Attendance System"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Attendance System")
        self.root.geometry("800x500")
        self.root.resizable(False, False)
        
        # Configure style
        self.style = ttk.Style()
        self.style.configure('Title.TLabel', font=('Helvetica', 24, 'bold'))
        self.style.configure('TButton', font=('Helvetica', 12))
        self.style.configure('Status.TLabel', font=('Helvetica', 10))
        
        # Colors
        self.bg_color = "#f0f0f0"
        self.root.configure(bg=self.bg_color)
        
        # State variables
        self.is_processing = False
        
        # Create main frame
        self.main_frame = tk.Frame(root, bg=self.bg_color)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Create UI components
        self.create_header()
        self.create_buttons()
        self.create_status_bar()
    
    def create_header(self):
        """Create header label"""
        header_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        header_frame.pack(pady=20)
        
        title_label = tk.Label(
            header_frame,
            text="Smart Attendance System",
            font=('Helvetica', 28, 'bold'),
            bg=self.bg_color,
            fg='#2c3e50'
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            header_frame,
            text="Face Recognition Based Attendance",
            font=('Helvetica', 12),
            bg=self.bg_color,
            fg='#7f8c8d'
        )
        subtitle_label.pack(pady=5)
    
    def create_buttons(self):
        """Create main action buttons"""
        button_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        button_frame.pack(pady=30)
        
        # Button configuration
        btn_config = {
            'font': ('Helvetica', 14),
            'width': 20,
            'height': 2,
            'cursor': 'hand2'
        }
        
        # Register New User Button
        self.btn_register = tk.Button(
            button_frame,
            text="Register New User",
            command=self.open_register_window,
            bg='#3498db',
            fg='white',
            activebackground='#2980b9',
            activeforeground='white',
            **btn_config
        )
        self.btn_register.grid(row=0, column=0, padx=10, pady=10)
        
        # Train Model Button
        self.btn_train = tk.Button(
            button_frame,
            text="Train Model",
            command=self.train_model,
            bg='#27ae60',
            fg='white',
            activebackground='#229954',
            activeforeground='white',
            **btn_config
        )
        self.btn_train.grid(row=0, column=1, padx=10, pady=10)
        
        # Start Attendance Button
        self.btn_attendance = tk.Button(
            button_frame,
            text="Start Attendance",
            command=self.start_attendance,
            bg='#e67e22',
            fg='white',
            activebackground='#d35400',
            activeforeground='white',
            **btn_config
        )
        self.btn_attendance.grid(row=1, column=0, padx=10, pady=10)
        
        # Exit Button
        self.btn_exit = tk.Button(
            button_frame,
            text="Exit",
            command=self.exit_app,
            bg='#e74c3c',
            fg='white',
            activebackground='#c0392b',
            activeforeground='white',
            **btn_config
        )
        self.btn_exit.grid(row=1, column=1, padx=10, pady=10)
    
    def create_status_bar(self):
        """Create status bar at bottom"""
        status_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        status_frame.pack(side=tk.BOTTOM, pady=10)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready",
            font=('Helvetica', 11),
            bg=self.bg_color,
            fg='#7f8c8d'
        )
        self.status_label.pack()
    
    def set_buttons_state(self, state):
        """Enable or disable buttons during processing"""
        self.is_processing = (state == 'disabled')
        
        if state == 'disabled':
            self.btn_register.config(state=tk.DISABLED)
            self.btn_train.config(state=tk.DISABLED)
            self.btn_attendance.config(state=tk.DISABLED)
            self.btn_exit.config(state=tk.DISABLED)
        else:
            self.btn_register.config(state=tk.NORMAL)
            self.btn_train.config(state=tk.NORMAL)
            self.btn_attendance.config(state=tk.NORMAL)
            self.btn_exit.config(state=tk.NORMAL)
    
    def update_status(self, message):
        """Update status label"""
        self.status_label.config(text=message)
        self.root.update()
    
    def open_register_window(self):
        """Open new window for user registration"""
        if self.is_processing:
            return
        
        # Create registration window
        reg_window = tk.Toplevel(self.root)
        reg_window.title("Register New User")
        reg_window.geometry("400x250")
        reg_window.resizable(False, False)
        reg_window.configure(bg=self.bg_color)
        
        # Center the window
        reg_window.transient(self.root)
        reg_window.grab_set()
        
        # Frame for content
        content_frame = tk.Frame(reg_window, bg=self.bg_color)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=30)
        
        # Title
        title_label = tk.Label(
            content_frame,
            text="Register New User",
            font=('Helvetica', 18, 'bold'),
            bg=self.bg_color,
            fg='#2c3e50'
        )
        title_label.pack(pady=20)
        
        # Username input
        input_frame = tk.Frame(content_frame, bg=self.bg_color)
        input_frame.pack(pady=10)
        
        tk.Label(
            input_frame,
            text="Username:",
            font=('Helvetica', 12),
            bg=self.bg_color,
            fg='#2c3e50'
        ).grid(row=0, column=0, padx=5, pady=5, sticky='e')
        
        username_entry = tk.Entry(input_frame, font=('Helvetica', 12), width=20)
        username_entry.grid(row=0, column=1, padx=5, pady=5)
        username_entry.focus()
        
        # Status label in registration window
        reg_status_label = tk.Label(
            content_frame,
            text="",
            font=('Helvetica', 10),
            bg=self.bg_color,
            fg='#7f8c8d'
        )
        reg_status_label.pack(pady=10)
        
        def capture_faces_handler():
            """Handle capture faces button click"""
            username = username_entry.get().strip()
            
            if not username:
                messagebox.showerror("Error", "Please enter a username!")
                return
            
            # Check if dataset folder exists for this user
            dataset_path = os.path.join("dataset", username)
            if os.path.exists(dataset_path):
                response = messagebox.askyesno(
                    "User Exists",
                    f"User '{username}' already exists. Do you want to capture more faces?"
                )
                if not response:
                    return
            
            # Disable button during capture
            capture_btn.config(state=tk.DISABLED)
            reg_status_label.config(text="Capturing... Keep facing the camera", fg='#e67e22')
            reg_window.update()
            
            try:
                # Run capture in a separate thread
                def capture_thread():
                    count = capture_faces(username)
                    reg_window.after(0, lambda: on_capture_complete(count))
                
                def on_capture_complete(count):
                    reg_status_label.config(
                        text=f"Captured {count} faces successfully!",
                        fg='#27ae60'
                    )
                    capture_btn.config(state=tk.NORMAL)
                    messagebox.showinfo(
                        "Success",
                        f"Captured {count} faces for user '{username}'!"
                    )
                
                thread = threading.Thread(target=capture_thread)
                thread.daemon = True
                thread.start()
                
            except Exception as e:
                reg_status_label.config(text=f"Error: {str(e)}", fg='#e74c3c')
                capture_btn.config(state=tk.NORMAL)
                messagebox.showerror("Error", f"Failed to capture faces: {str(e)}")
        
        # Capture button
        capture_btn = tk.Button(
            content_frame,
            text="Capture Faces",
            command=capture_faces_handler,
            font=('Helvetica', 12),
            width=15,
            height=1,
            bg='#3498db',
            fg='white',
            activebackground='#2980b9',
            activeforeground='white',
            cursor='hand2'
        )
        capture_btn.pack(pady=15)
        
        # Close button
        close_btn = tk.Button(
            content_frame,
            text="Close",
            command=reg_window.destroy,
            font=('Helvetica', 10),
            bg='#95a5a6',
            fg='white',
            activebackground='#7f8c8d',
            activeforeground='white',
            cursor='hand2'
        )
        close_btn.pack(pady=5)
    
    def train_model(self):
        """Train the face recognition model"""
        if self.is_processing:
            return
        
        # Check if dataset is empty
        dataset_path = "dataset"
        if not os.path.exists(dataset_path):
            messagebox.showerror("Error", "Dataset folder not found!")
            return
        
        users = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
        if not users:
            messagebox.showerror("Error", "No users found in dataset! Please register users first.")
            return
        
        # Confirm training
        response = messagebox.askyesno(
            "Train Model",
            f"Found {len(users)} user(s) in dataset. Start training?"
        )
        if not response:
            return
        
        # Disable buttons
        self.set_buttons_state('disabled')
        self.update_status("Training model... Please wait.")
        
        try:
            # Run training in a separate thread
            def train_thread():
                try:
                    train_model()
                    self.root.after(0, on_train_success)
                except Exception as e:
                    self.root.after(0, lambda: on_train_error(str(e)))
            
            def on_train_success():
                self.set_buttons_state('normal')
                self.update_status("Model trained successfully!")
                messagebox.showinfo("Success", "Model trained successfully!")
            
            def on_train_error(error):
                self.set_buttons_state('normal')
                self.update_status(f"Training failed: {error}")
                messagebox.showerror("Error", f"Failed to train model: {error}")
            
            thread = threading.Thread(target=train_thread)
            thread.daemon = True
            thread.start()
            
        except Exception as e:
            self.set_buttons_state('normal')
            self.update_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to start training: {str(e)}")
    
    def start_attendance(self):
        """Start the attendance system"""
        if self.is_processing:
            return
        
        # Check if model exists
        trainer_path = "trainer"
        model_path = os.path.join(trainer_path, "model.yml")
        
        if not os.path.exists(model_path):
            response = messagebox.askyesno(
                "Model Not Found",
                "Model not found! Would you like to train the model first?"
            )
            if response:
                self.train_model()
            return
        
        # Confirm attendance
        response = messagebox.askyesno(
            "Start Attendance",
            "Start attendance? Make sure your face is visible to the camera."
        )
        if not response:
            return
        
        # Disable buttons
        self.set_buttons_state('disabled')
        self.update_status("Starting attendance system...")
        
        try:
            # Run attendance in a separate thread
            def attendance_thread():
                try:
                    start_attendance()
                    self.root.after(0, on_attendance_complete)
                except Exception as e:
                    self.root.after(0, lambda: on_attendance_error(str(e)))
            
            def on_attendance_complete():
                self.set_buttons_state('normal')
                self.update_status("Attendance session completed!")
                messagebox.showinfo("Info", "Attendance session completed!")
            
            def on_attendance_error(error):
                self.set_buttons_state('normal')
                self.update_status(f"Attendance error: {error}")
                messagebox.showerror("Error", f"Attendance failed: {error}")
            
            thread = threading.Thread(target=attendance_thread)
            thread.daemon = True
            thread.start()
            
        except Exception as e:
            self.set_buttons_state('normal')
            self.update_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to start attendance: {str(e)}")
    
    def exit_app(self):
        """Exit the application"""
        response = messagebox.askyesno(
            "Exit",
            "Are you sure you want to exit?"
        )
        if response:
            self.root.destroy()
            sys.exit()


def main():
    """Main entry point"""
    root = tk.Tk()
    app = SmartAttendanceSystem(root)
    root.mainloop()


if __name__ == "__main__":
    main()
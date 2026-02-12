import tkinter as tk
from tkinter import filedialog, ttk
import cv2
import threading
import time
from ultralytics import YOLO

# Load model
model = YOLO("model/waste.pt")

# ---------- UI SETUP ----------
root = tk.Tk()
root.title("Smart Waste Management System")
root.geometry("600x450")
root.configure(bg="#1e1e2f")

title = tk.Label(
    root,
    text="♻ Smart Waste Management System",
    font=("Segoe UI", 18, "bold"),
    fg="white",
    bg="#1e1e2f"
)
title.pack(pady=20)

status = tk.Label(
    root,
    text="Ready",
    font=("Segoe UI", 10),
    fg="#00ffcc",
    bg="#1e1e2f"
)
status.pack()

progress = ttk.Progressbar(root, orient="horizontal", length=300, mode="indeterminate")

# ---------- LOADING ----------
def start_loading(msg):
    status.config(text=msg)
    progress.pack(pady=10)
    progress.start(10)

def stop_loading():
    progress.stop()
    progress.pack_forget()
    status.config(text="Completed ✔")

# ---------- IMAGE ----------
def detect_image():
    files = filedialog.askopenfilenames(filetypes=[("Images","*.jpg *.png")])
    if not files:
        return

    start_loading("Processing Images...")
    for path in files:
        img = cv2.imread(path)
        results = model(img)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                x1,y1,x2,y2 = map(int, box.xyxy[0])

                color = (0,255,0) if label=="paper" else (255,0,0) if label=="plastic" else (42,42,165)
                cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
                cv2.putText(img,label.upper(),(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

        cv2.imshow("Image Waste Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    stop_loading()

# ---------- VIDEO ----------
def detect_video():
    path = filedialog.askopenfilename(filetypes=[("Videos","*.mp4 *.avi")])
    if not path:
        return

    start_loading("Analyzing Video...")
    cap = cv2.VideoCapture(path)

    count = {"paper":0,"plastic":0,"bio":0}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                count[label]+=1

                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,255,255),2)
                cv2.putText(frame,label,(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

        cv2.imshow("Video Waste Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    stop_loading()

    total = sum(count.values())
    print("\n--- Waste Percentage ---")
    for k in count:
        p = (count[k]/total)*100 if total else 0
        print(f"{k}: {p:.2f}%")

# ---------- CAMERA ----------
def detect_camera():
    start_loading("Live Camera Running...")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                x1,y1,x2,y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,255),2)
                cv2.putText(frame,label,(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)

        cv2.imshow("Live Waste Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    stop_loading()

# ---------- BUTTONS ----------
btn_style = {
    "font":("Segoe UI",12,"bold"),
    "bg":"#00ffcc",
    "fg":"black",
    "width":25,
    "height":2
}

tk.Button(root,text="📷 Multi Image Upload",command=lambda:threading.Thread(target=detect_image).start(),**btn_style).pack(pady=10)
tk.Button(root,text="🎥 Video Upload",command=lambda:threading.Thread(target=detect_video).start(),**btn_style).pack(pady=10)
tk.Button(root,text="📡 Live Camera",command=lambda:threading.Thread(target=detect_camera).start(),**btn_style).pack(pady=10)

root.mainloop()

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import threading
import os

from face_detection import detect_faces_in_image
import cv2

class SimpleFaceDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Detection Application")
        self.root.geometry("400x200")
        
        btn1 = tk.Button(
            root,
            text="Распознать лица на изображении",
            command=self.detect_image_faces,
            font=('Arial', 12),
            bg='#4CAF50',
            fg='white',
            width=35,
            height=2
        )
        btn1.pack(pady=20)
        
        btn2 = tk.Button(
            root,
            text="Распознать лица в реальном времени",
            command=self.detect_video_faces,
            font=('Arial', 12),
            bg='#2196F3',
            fg='white',
            width=35,
            height=2
        )
        btn2.pack(pady=10)
    
    def detect_image_faces(self):
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("Все файлы", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            img_rgb, face_count = detect_faces_in_image(file_path)
            self.show_result_image(img_rgb, face_count, file_path)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось обработать изображение:\n{str(e)}")
    
    def show_result_image(self, img_rgb, face_count, file_path):
        result_window = tk.Toplevel(self.root)
        result_window.title(f"Результат - {face_count} лиц")
        
        img_pil = Image.fromarray(img_rgb)
        
        max_size = 800
        if max(img_pil.size) > max_size:
            ratio = max_size / max(img_pil.size)
            new_size = tuple(int(dim * ratio) for dim in img_pil.size)
            img_pil = img_pil.resize(new_size, Image.Resampling.LANCZOS)
        
        img_tk = ImageTk.PhotoImage(img_pil)
        
        label = tk.Label(result_window, image=img_tk)
        label.image = img_tk
        label.pack(padx=10, pady=10)
        
        tk.Label(
            result_window,
            text=f"Найдено лиц: {face_count}",
            font=('Arial', 12)
        ).pack(pady=5)
        
        tk.Button(
            result_window,
            text="Закрыть",
            command=result_window.destroy
        ).pack(pady=10)
    
    def detect_video_faces(self):
        thread = threading.Thread(target=self.run_video_detector, daemon=True)
        thread.start()
    
    def run_video_detector(self):
        import subprocess
        import sys
        
        subprocess.run([sys.executable, "face_detection_live.py"])

if __name__ == "__main__":
    root = tk.Tk()
    app = SimpleFaceDetectionApp(root)
    root.mainloop()
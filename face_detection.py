import cv2
from PIL import Image
import numpy as np

def detect_faces_in_image(image_path):

    try:
        pil_image = Image.open(image_path)
        
        if pil_image.mode in ('RGBA', 'LA', 'P'):
            background = Image.new('RGB', pil_image.size, (255, 255, 255))
            if pil_image.mode == 'P':
                pil_image = pil_image.convert('RGBA')
            background.paste(pil_image, mask=pil_image.split()[-1] if pil_image.mode == 'RGBA' else None)
            pil_image = background
        elif pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        img = np.array(pil_image)
        
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
    except Exception as e:
        raise ValueError(f"Не удалось загрузить изображение: {str(e)}")
    
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    face_classifier = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    
    faces = face_classifier.detectMultiScale(
        gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    
    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 4)
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return img_rgb, len(faces)

def run_standalone():

    import matplotlib.pyplot as plt
    
    imagePath = "input_image.jpg"
    try:
        img_rgb, face_count = detect_faces_in_image(imagePath)
        
        print(f"Найдено лиц: {face_count}")
        
        plt.figure(figsize=(20, 10))
        plt.imshow(img_rgb)
        plt.axis("off")
        plt.show()
    except Exception as e:
        print(f"Ошибка: {e}")
        print("Проверьте, что файл input_image.jpg существует и имеет правильный формат")

if __name__ == "__main__":
    run_standalone()
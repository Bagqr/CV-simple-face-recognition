import cv2
import threading

class VideoFaceDetector:

    def __init__(self):
        self.face_classifier = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.running = False
        self.video_capture = None
        self.thread = None
    
    def detect_bounding_box(self, vid):

        gray_image = cv2.cvtColor(vid, cv2.COLOR_BGR2GRAY)
        faces = self.face_classifier.detectMultiScale(
            gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        for x, y, w, h in faces:
            cv2.rectangle(vid, (x, y), (x + w, y + h), (0, 255, 0), 4)
        return faces
    
    def run_detection(self):

        self.video_capture = cv2.VideoCapture(0)
        self.running = True
        
        while self.running:
            result, video_frame = self.video_capture.read()
            if not result:
                break
            
            faces = self.detect_bounding_box(video_frame)
            
            cv2.putText(video_frame, f'Faces: {len(faces)}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(video_frame, 'press q to cancel', (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("Face Detection - Real Time", video_frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        self.stop()
    
    def start(self):

        if not self.running:
            self.thread = threading.Thread(target=self.run_detection, daemon=True)
            self.thread.start()
            return True
        return False
    
    def stop(self):

        self.running = False
        if self.video_capture:
            self.video_capture.release()
        cv2.destroyAllWindows()
    
    def is_running(self):

        return self.running

def run_standalone():

    detector = VideoFaceDetector()
    detector.run_detection()

if __name__ == "__main__":
    run_standalone()
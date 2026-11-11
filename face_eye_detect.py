# OPENCV DOCUMENTATION
# https://docs.opencv.org/3.4.20/db/d28/tutorial_cascade_classifier.html
# https://docs.opencv.org/3.4.20/d1/de5/classcv_1_1CascadeClassifier.html

import cv2

# Load pre-trained classifiers
face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml") 

# Using the eye-tree-eyeglasses cascade model
eye_classifier = cv2.CascadeClassifier('haarcascade_eye_tree_eyeglasses.xml')

video_capture = cv2.VideoCapture(0)

def detect_bounding_box(vid):
    gray_image = cv2.cvtColor(vid, cv2.COLOR_BGR2GRAY) # Convert to grayscale
    faces = face_classifier.detectMultiScale(gray_image, 1.1, 5, minSize=(40, 40))
    
    for (x, y, w, h) in faces:
        # Draw rectangle around the face
        cv2.rectangle(vid, (x, y), (x + w, y + h), (0, 255, 0), 4) 

        # Extract the Region of Interest (ROI) for the face
        roi_gray = gray_image[y:y+h, x:x+w]
        roi_color = vid[y:y+h, x:x+w]

        # Detect eyes/eyeglasses within the face ROI
        # Using minSize and scaleFactor helps filter out false detections
        eyes = eye_classifier.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))

        # Draw bounding boxes around each detected eye pair feature relative to the face ROI
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 127, 255), 2)
            
    return faces

while True:
    result, video_frame = video_capture.read()
    if not result:
        break

    faces = detect_bounding_box(video_frame)

    cv2.imshow("OpenCV Face and Eye Detection", video_frame)  
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
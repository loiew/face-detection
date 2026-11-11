import cv2
import numpy as np

# Define file paths for your model, cascade, and image
cascade_name = "lbpcascadefrontalface.xml"
filename = "trained_model.dat"
image_path = "me_and_a.jpeg"

# 1. Initialize the Face Cascade Classifier
face_cascade = cv2.CascadeClassifier(cascade_name)

# 2. Read the image
img = cv2.imread(image_path)
if img is None:
    print(f"Error: Could not load image from {image_path}")
    exit()

# 3. Initialize and load the Facemark model (Kazemi)
facemark = cv2.face.createFacemarkKazemi()
facemark.loadModel(filename)
print("Loaded model")

# 4. Resize and preprocess the image (convert to grayscale and equalize)
img = cv2.resize(img, (460, 460), interpolation=cv2.INTER_LINEAR_EXACT)

if len(img.shape) > 2 and img.shape[2] > 1:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
else:
    gray = img.copy()

gray = cv2.equalizeHist(gray)

# 5. Detect faces using the cascade classifier
faces = face_cascade.detectMultiScale(
    gray, scaleFactor=1.1, minNeighbors=3, flags=0, minSize=(30, 30)
)

# 6. Fit face landmarks and draw the results
success, shapes = facemark.fit(img, faces)

if success:
    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 1)

    # Draw circles on each landmark point
    for shape in shapes:
        for point in shape:
            x_pt, y_pt = int(point[0]), int(point[1])
            cv2.circle(img, (x_pt, y_pt), 5, (0, 0, 255), -1)

    # Display the output window
    cv2.imshow("Detected_shape", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Facemark fit failed.")
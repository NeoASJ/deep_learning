import cv2

def detect_multiple_faces(image_path):
    # Load the image
    img = cv2.imread(r"C:\Users\ADMIN\Downloads\test\best-football-team-in-the-world-country-1.jpg")

    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Convert the image to grayscale (face detection often works better on grayscale)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Load the pre-trained Haar Cascade classifier for frontal face detection
    # You need to have 'haarcascade_frontalface_default.xml' in your OpenCV data directory
    # or specify the full path to the XML file.
    face_classifier = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # Perform face detection
    # detectMultiScale parameters:
    # - gray_img: The grayscale image
    # - scaleFactor: How much the image size is reduced at each image scale.
    #                (e.g., 1.1 means reducing by 10% each time)
    # - minNeighbors: How many neighbors each candidate rectangle should have to retain it.
    #                 Higher values result in fewer false positives.
    # - minSize: Minimum possible object size. Objects smaller than this are ignored.
    faces = face_classifier.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    # Draw rectangles around the detected faces and label them
    print(f"Found {len(faces)} face(s) in the image.")
    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2) # Green rectangle
        cv2.putText(
            img,
            f"Person {i+1}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    # Display the image with detected faces
    cv2.imshow("Multiple Faces Detected", img)
    cv2.waitKey(0) # Wait indefinitely until a key is pressed
    cv2.destroyAllWindows() # Close all OpenCV windows

# Example usage:
if __name__ == "__main__":
    # Make sure you have an image file named 'test_image.jpg' in the same directory
    # or provide the full path to your image.
    input_image_path = 'test_image.jpg' 
    detect_multiple_faces(input_image_path)
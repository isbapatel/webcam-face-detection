import cv2
import face_recognition

# Start webcam
video_capture = cv2.VideoCapture(0)

while True:
    # Read frame
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert to RGB
    rgb_frame = frame[:, :, ::-1]

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame)

    # Draw rectangles
    for (top, right, bottom, left) in face_locations:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    # Show frame
    cv2.imshow('Webcam Face Detection', frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
video_capture.release()
cv2.destroyAllWindows()
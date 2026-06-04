import cv2
import easyocr

# Initialize OCR reader
reader = easyocr.Reader(['en'])

# Load Haar Cascade for number plate detection
plate_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
)

# Open webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to exit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect license plates
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(25, 25)
    )

    for (x, y, w, h) in plates:
        # Draw rectangle around plate
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (0, 255, 0), 2)

        # Crop plate region
        plate_roi = frame[y:y + h, x:x + w]

        # OCR Recognition
        results = reader.readtext(plate_roi)

        for result in results:
            plate_text = result[1]

            # Display detected text
            cv2.putText(
                frame,
                plate_text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            print("Detected Plate:", plate_text)

    cv2.imshow("Real-Time License Plate Recognition", frame)

    # Exit on pressing q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
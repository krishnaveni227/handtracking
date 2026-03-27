import cv2
import mediapipe as mp
print(mp.__version__)
print(mp.solutions.hands)


# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Finger tip landmark indexes
finger_tips = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)

def detect_gesture(landmarks):
    fingers = []

    # Thumb (special case)
    if landmarks[finger_tips[0]].x < landmarks[finger_tips[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for i in range(1, 5):
        if landmarks[finger_tips[i]].y < landmarks[finger_tips[i] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    # Gesture conditions
    if fingers == [0, 0, 0, 0, 0]:
        return "FIST ✊"
    elif fingers == [1, 1, 1, 1, 1]:
        return "OPEN PALM ✋"
    elif fingers == [1, 0, 0, 0, 0]:
        return "THUMBS UP 👍"
    elif fingers == [1, 1, 0, 0, 0]:
        return "TWO 2"
    elif fingers == [1, 1, 1, 0, 0]:
        return "Three 3"
    elif fingers == [1, 1, 1, 1, 0]:
        return "four 4"
    else:
        return "UNKNOWN"

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            gesture = detect_gesture(hand_landmarks.landmark)

            cv2.putText(img, gesture, (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Detection", img)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
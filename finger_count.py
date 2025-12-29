import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ---------------- STATES ----------------
numbers = []
operator = None
mode = "number"      # number / operator
result = None

# ---------------- STABILITY FILTER ----------------
last_detected = -1
stable_count = -1
stable_frames = 0
REQUIRED_STABLE_FRAMES = 8

reset_frames = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    raw_fingers = -1

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm = hand.landmark
        label = results.multi_handedness[0].classification[0].label

        raw_fingers = 0

        # Thumb
        if label == "Right":
            if lm[4].x < lm[3].x:
                raw_fingers += 1
        else:
            if lm[4].x > lm[3].x:
                raw_fingers += 1

        # Other fingers
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        for tip, pip in zip(tips, pips):
            if lm[tip].y < lm[pip].y:
                raw_fingers += 1

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ---------------- STABILITY CHECK ----------------
    if raw_fingers == last_detected:
        stable_frames += 1
    else:
        stable_frames = 0
        last_detected = raw_fingers

    if stable_frames == REQUIRED_STABLE_FRAMES:
        stable_count = raw_fingers

        # -------- CONFIRM WITH FIST --------
        if stable_count == 0:
            if mode == "number" and len(numbers) < 2:
                mode = "operator"
            elif mode == "operator" and operator:
                mode = "number"

        # -------- NUMBER MODE --------
        if mode == "number" and stable_count > 0 and len(numbers) < 2:
            numbers.append(stable_count)

        # -------- OPERATOR MODE --------
        if mode == "operator":
            if stable_count == 2:
                operator = "+"
            elif stable_count == 3:
                operator = "-"
            elif stable_count == 4:
                operator = "*"
            elif stable_count == 1:
                operator = "/"

        stable_frames += 1  # prevent retrigger

    # -------- CALCULATE --------
    if len(numbers) == 2 and operator and result is None:
        a, b = numbers
        if operator == "+":
            result = a + b
        elif operator == "-":
            result = a - b
        elif operator == "*":
            result = a * b
        elif operator == "/" and b != 0:
            result = round(a / b, 2)

    # -------- RESET (LONG FIST) --------
    if raw_fingers == 0:
        reset_frames += 1
    else:
        reset_frames = 0

    if reset_frames > 50:
        numbers.clear()
        operator = None
        mode = "number"
        result = None
        reset_frames = 0

    # ---------------- DISPLAY ----------------
    cv2.putText(frame, f"Raw Fingers: {raw_fingers}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"Stable Fingers: {stable_count}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.putText(frame, f"Mode: {mode}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    cv2.putText(frame, f"Numbers: {numbers}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)

    cv2.putText(frame, f"Operator: {operator}", (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

    if result is not None:
        cv2.putText(frame, f"Result: {result}", (20, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255,0,0), 4)

    cv2.imshow("Stable Gesture Calculator", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


import cv2
import math
import mediapipe as mp
from collections import deque, Counter

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_hand_gesture(lm):
    """Returns (gesture_label, fingers_list, total_fingers) for one hand."""
    fingers = []

    thumb_open = distance(lm[4], lm[17]) > distance(lm[2], lm[17]) * 1.1
    fingers.append(1 if thumb_open else 0)

    for tip_id, pip_id in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        finger_open = distance(lm[tip_id], lm[0]) > distance(lm[pip_id], lm[0])
        fingers.append(1 if finger_open else 0)

    total = fingers.count(1)

    if total == 0:
        label = "FIST"
    elif total == 5:
        label = "OPEN PALM"
    elif fingers == [0, 1, 0, 0, 0]:
        label = "ONE"
    elif fingers == [0, 1, 1, 0, 0]:
        label = "PEACE"
    elif fingers == [1, 0, 0, 0, 0]:
        label = "THUMBS UP"
    else:
        label = f"{total} FINGERS"

    return label, fingers, total


wave_history = {"Left": deque(maxlen=10), "Right": deque(maxlen=10)}
prev_hand_distance = None
clap_cooldown = 0  

gesture_history = deque(maxlen=5)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, c = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hand_results = hands.process(rgb)

    display_text = ""

    if hand_results.multi_hand_landmarks and hand_results.multi_handedness:

        hands_data = []

        for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks, hand_results.multi_handedness):

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            lm = [(int(l.x * w), int(l.y * h)) for l in hand_landmarks.landmark]
            label = handedness.classification[0].label  
            gesture, fingers, total = get_hand_gesture(lm)
            center = ((lm[0][0] + lm[9][0]) // 2, (lm[0][1] + lm[9][1]) // 2)

            hands_data.append({
                "label": label, "lm": lm, "gesture": gesture,
                "fingers": fingers, "total": total, "center": center
            })

            wave_history[label].append(lm[0][0])
            hist = wave_history[label]

            if len(hist) == hist.maxlen and total >= 4:
                amplitude = max(hist) - min(hist)
                diffs = [hist[i + 1] - hist[i] for i in range(len(hist) - 1)]
                signs = [1 if d > 0 else -1 for d in diffs if d != 0]
                direction_changes = sum(
                    1 for i in range(1, len(signs)) if signs[i] != signs[i - 1]
                )
                if amplitude > 0.05 * w and direction_changes >= 2:
                    hands_data[-1]["gesture"] = "WAVING"

        if len(hands_data) == 2:
            c1, c2 = hands_data[0]["center"], hands_data[1]["center"]
            d = distance(c1, c2)

            close_threshold = 0.22 * w
            if (prev_hand_distance is not None
                    and prev_hand_distance >= close_threshold
                    and d < close_threshold):
                clap_cooldown = 10

            prev_hand_distance = d

            if clap_cooldown > 0:
                display_text = "CLAPPING"
                clap_cooldown -= 1
            elif d < close_threshold:
                fingers_extended_both = (
                    hands_data[0]["total"] >= 4 and hands_data[1]["total"] >= 4
                )
                pointing_up_both = (
                    hands_data[0]["lm"][12][1] < hands_data[0]["lm"][0][1] and
                    hands_data[1]["lm"][12][1] < hands_data[1]["lm"][0][1]
                )
                if fingers_extended_both and pointing_up_both:
                    display_text = "PRAYING"
                else:
                    display_text = "HANDS TOGETHER"
            else:
                display_text = f"L: {hands_data[0]['gesture']} | R: {hands_data[1]['gesture']}"
        else:
            display_text = hands_data[0]["gesture"]

    if display_text:
        gesture_history.append(display_text)
        smoothed = Counter(gesture_history).most_common(1)[0][0]
    else:
        gesture_history.clear()
        smoothed = ""

    cv2.putText(
        img, smoothed, (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3
    )

    cv2.imshow("AI Hand Gesture Recognition", img)

    if cv2.waitKey(1) & 0xFF == 27: 
        break

cap.release()
cv2.destroyAllWindows()
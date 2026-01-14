# main.py
import threading
import cv2
import torch
import torch.nn as nn
from torchvision.models import resnet18
import pyautogui  
import time 
from Real_tym_static import predict_frame, label_map
from opengl_3d import main_gl, update_zoom

# declaring a global variable for zoom to remain  consistent while doing actions
current_zoom = -5.0

def perform_action(prediction):
    # this function is used to recognise action for the gestures
    global current_zoom

    if prediction == "train_val_peace":  # zoom_in gesture
        current_zoom += 0.5
        update_zoom(current_zoom)
        print("Zoomed in. New zoom level:", current_zoom)
    elif prediction == "train_val_stop":  #zoom_out gesture
        current_zoom -= 0.5
        update_zoom(current_zoom)
        print("Zoomed out. New zoom level:", current_zoom)
    elif prediction == "train_val_call":  # shfting tab gesture
        # simulates to shift tabs 
        pyautogui.hotkey('ctrl', 'tab')
        time.sleep(3)
        print("Switched tab (Ctrl+Tab)")
    else:
        #otherwise detect other gestures 
        print("Gesture detected:", prediction)

def gesture_main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(label_map))
    model.load_state_dict(torch.load("model_resnet18.pth", map_location=device))
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting real-time gesture prediction. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting...")
            break

        prediction = predict_frame(frame, model, device, threshold=0.8)

        #shows the prediction on the frame 
        cv2.putText(frame, f"Prediction: {prediction}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Real-Time Gesture Prediction", frame)
        
        # perform actions assoiated with gestures
        if prediction != "No Gesture":
            perform_action(prediction)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # starts the openGL i.e 3d window seperate
    gl_thread = threading.Thread(target=main_gl)
    gl_thread.daemon = True  
    gl_thread.start()

    # Runs the loop in main thread
    gesture_main()

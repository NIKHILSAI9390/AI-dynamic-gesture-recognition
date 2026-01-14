import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision.models import resnet18
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# -- 1) Define your class labels --
label_map = [
    "train_val_call", "train_val_dislike", "train_val_fist", "train_val_four", "train_val_like",
    "train_val_mute", "train_val_ok", "train_val_one", "train_val_palm", "train_val_peace",
    "train_val_rock", "train_val_stop", "train_val_three", "train_val_two_up"
]

# -- 2) Albumentations transforms: match what you used in training --
transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), 
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# -- 3) Prediction helper function --
def predict_frame(frame, model, device, threshold=0.7):
    """
    Takes a BGR OpenCV frame, applies transforms, 
    runs inference, and returns predicted class name or 'No Gesture'.
    """
    # Convert BGR to RGB (Albumentations expects RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Apply Albumentations transforms
    transformed = transform(image=frame_rgb)
    
    # Add batch dimension: shape (1, C, H, W)
    input_tensor = transformed["image"].unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)  # shape: (1, num_classes)
        # Convert logits to probabilities
        probs = torch.softmax(outputs, dim=1)  # shape: (1, num_classes)

        # Get top-1 class probability and index
        top_prob, top_idx = torch.max(probs, dim=1)
        top_prob = top_prob.item()  # scalar float
        top_idx = top_idx.item()    # int index

    # If confidence < threshold, return "No Gesture"
    if top_prob < threshold:
        return "No Gesture"
    else:
        return label_map[top_idx]

# -- 4) Main real-time loop --
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize the model (make sure num_classes matches len(label_map))
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(label_map))
    
    # Load saved weights (make sure the filename is correct!)
    model.load_state_dict(torch.load("model_resnet18.pth", map_location=device))
    model.to(device)
    model.eval()

    # Open webcam feed
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting real-time prediction. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting...")
            break

        # Get prediction for the current frame
        prediction = predict_frame(frame, model, device, threshold=0.8)

        # Draw prediction on the frame
        cv2.putText(frame, 
                    f"Prediction: {prediction}", 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 255, 0), 
                    2)

        # Show result
        cv2.imshow("Real-Time Gesture Prediction", frame)

        # Break loop on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

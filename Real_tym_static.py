
import cv2
import torch
import torch.nn as nn
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision.models import resnet18

# defining the class label(labelling should be done according to your dataset)
label_map = [
    "train_val_call", "train_val_dislike", "train_val_fist", "train_val_four", "train_val_like",
    "train_val_mute", "train_val_ok", "train_val_one", "train_val_palm", "train_val_peace",
    "train_val_rock", "train_val_stop", "train_val_three", "train_val_two_up"
]

# constructing transformation pipeline
transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

def predict_frame(frame, model, device, threshold=0.7):
    # return predicted label by opening cv converting BGR to proper format
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    transformed = transform(image=frame_rgb)
    input_tensor = transformed["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        top_prob, top_idx = torch.max(probs, dim=1)
        top_prob = top_prob.item()
        top_idx = top_idx.item()

    if top_prob < threshold:
        return "No Gesture"
    else:
        return label_map[top_idx]

import cv2
import dlib
import numpy as np
from PIL import Image
from imutils import face_utils
from mtcnn import MTCNN
import torch
from torchvision import transforms
import torch.nn as nn
from torchvision import models

# Landmark Detection + EAR/MAR Calculation + ROI Extraction


class FaceFeatureExtractor:
    def __init__(self):
        self.mtcnn = MTCNN()

        self.dlib_detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(
            "shape_predictor_68_face_landmarks.dat")

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.mtcnn.detect_faces(rgb_frame)
        if not faces:
            return None

        x, y, w, h = faces[0]['box']
        dlib_rect = dlib.rectangle(x, y, x + w, y + h)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        landmarks = self.predictor(gray, dlib_rect)
        landmarks = face_utils.shape_to_np(landmarks)

        EAR_left, EAR_right = self.calculate_ear(landmarks)
        MAR = self.calculate_mar(landmarks)

        left = max(0, np.min(landmarks[:, 0]) - 10)
        right = min(frame.shape[1], np.max(landmarks[:, 0]) + 10)
        top = max(0, np.min(landmarks[19:27, 1]) - 20)
        bottom = min(frame.shape[0], landmarks[8][1] + 20)

        bounded_face = frame[top:bottom, left:right]

        return {
            'ear_left': EAR_left,
            'ear_right': EAR_right,
            'mar': MAR,
            'bounded_face': bounded_face,
            'landmarks': landmarks
        }

    def calculate_ear(self, landmarks):
        A_left = np.linalg.norm(landmarks[37] - landmarks[41])
        B_left = np.linalg.norm(landmarks[38] - landmarks[40])
        C_left = np.linalg.norm(landmarks[36] - landmarks[39])

        A_right = np.linalg.norm(landmarks[43] - landmarks[47])
        B_right = np.linalg.norm(landmarks[44] - landmarks[46])
        C_right = np.linalg.norm(landmarks[42] - landmarks[45])

        return (A_left + B_left) / (2.0 * C_left), (A_right + B_right) / (2.0 * C_right)

    def calculate_mar(self, landmarks):
        A = np.linalg.norm(landmarks[49] - landmarks[59])
        B = np.linalg.norm(landmarks[50] - landmarks[58])
        C = np.linalg.norm(landmarks[54] - landmarks[51])
        D = np.linalg.norm(landmarks[54] - landmarks[48])

        return (A + B + C) / (3.0 * D)

# Drowsiness Model Initiated


class DrowsinessModel(nn.Module):
    def __init__(self, num_classes=3):
        super(DrowsinessModel, self).__init__()

        self.image_branch = models.resnet50(pretrained=True)
        num_features = self.image_branch.fc.in_features
        self.image_branch.fc = nn.Identity()

        self.numerical_branch = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Sequential(
            nn.Linear(num_features + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        img, numerical = x
        img_features = self.image_branch(img)
        num_features = self.numerical_branch(numerical)
        combined = torch.cat((img_features, num_features), dim=1)
        return self.classifier(combined)

# Drowsiness System: Prediction Module


class DrowsinessSystem:
    def __init__(self, model_path):
        self.feature_extractor = FaceFeatureExtractor()
        self.model = self.load_model(model_path)
        self.transform = self.get_transforms()

    def load_model(self, path):
        model = DrowsinessModel(num_classes=3)
        model.load_state_dict(torch.load(path, map_location='cpu'))
        model.eval()
        return model

    def get_transforms(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def predict(self, frame):
        features = self.feature_extractor.process_frame(frame)
        if features is None:
            return {"status": "no_face", "confidence": 0.0}

        face_rgb = cv2.cvtColor(features['bounded_face'], cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_rgb)
        img_tensor = self.transform(face_pil).unsqueeze(0)

        numerical = torch.tensor([[
            features['ear_left'], features['ear_right'], features['mar']
        ]], dtype=torch.float32)

        with torch.no_grad():
            output = self.model((img_tensor, numerical))
            probs = torch.softmax(output, dim=1)

        return {
            "status": ["alert", "microsleep", "yawning"][torch.argmax(probs)],
            "confidence": torch.max(probs).item(),
            "probabilities": {
                "alert": probs[0][0].item(),
                "microsleep": probs[0][1].item(),
                "yawning": probs[0][2].item()
            },
            "features": features
        }

Drowsiness Detection System Using Hybrid Deep Learning and Facial Landmark Features – Capstone Project  
UBID: Satvik Jonnalagadda and Jaswanth Komatineni

PROJECT OVERVIEW

This project implements a real-time Drowsiness Detection System using a hybrid deep learning approach that combines visual features with biometric facial landmark features such as EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio). It detects three drowsiness states: alert, microsleep, and yawning.

The system is efficient, runs in real time, and includes an audible alarm and automatic frame-saving during microsleep events.

FOLDER STRUCTURE (satvikjo_jkomatin_final_project)

/readme.txt

/Report  
    └── satvikjo_jkomatin_final_report.pdf

/Video  
    └── video.mp4

/Code  
    ├── Data_Extraction.ipynb  
    ├── Feature_Extraction.ipynb  
    ├── Model_Training.ipynb  
    ├── deployment.py  
    ├── detector.py  
    ├── best_model_resnet50.pth  
    ├── shape_predictor_68_face_landmarks.dat  
    ├── processed_data.csv  
    ├── processed_images/  
    ├── sleep_frames/  
    ├── alarm.wav  
    ├── requirements.txt  
    ├── run.sh  

NOTEBOOK DESCRIPTIONS

Data_Extraction.ipynb  
- Extracts frames from input video folders.  
- Organizes frames into labeled folders (alert, microsleep, yawning) based on a centralized annotation.json file.  
- Ensures the data is structured correctly for further processing.

Feature_Extraction.ipynb  
- Uses MTCNN and dlib to detect faces and facial landmarks in each frame.  
- Computes EAR (eye aspect ratio) and MAR (mouth aspect ratio) to represent biometric fatigue signals.  
- Saves computed features in `processed_data.csv` and cropped face images in `processed_images/`.

Model_Training.ipynb  
- Loads EAR/MAR and image features to train various models:  
  - Custom CNN, VGG16, ResNet18/50, MobileNetV3  
- Combines image and numeric inputs in a dual-branch architecture (ResNet50 + EAR/MAR).  
- Saves the best performing model as `best_model_resnet50.pth`.

DEPLOYMENT AND EXECUTION

cd Code

Required Python Version: Python 3.11+

To launch the real-time drowsiness detection system:

bash run.sh

or directly run:

python3 detector.py

* The system opens your webcam and begins frame-wise detection.
* If microsleep is detected, an alarm is triggered and the frame is saved to `sleep_frames/`.

FILES REQUIRED FOR DEPLOYMENT

1. `deployment.py`: Defines model structure, preprocessing, and system logic.
2. `detector.py`: Main script to run the drowsiness detection pipeline in real time.
3. `best_model_resnet50.pth`: Trained model checkpoint.
4. `shape_predictor_68_face_landmarks.dat`: Dlib facial landmark model.
5. `alarm.wav`: Audio to play during microsleep.
6. `sleep_frames/`: Saved evidence frames during microsleep events.

NOTES

1. Only the final model used in deployment is included (`best_model_resnet50.pth`). Other checkpoints are available upon request.
2. All data files (CSV, images, model) must be placed in the same directory structure to ensure smooth execution.

AUTHORS:

Developed by: Satvik Jonnalagadda and Jaswanth Komatineni
UBID: satvikjo (50560441) and jkomatin (50560594)
Course: CSE 573 – Computer Vision and Image Processing
Institution: University at Buffalo, SUNY

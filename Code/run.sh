#!/bin/bash

echo "Installing required Python packages..."
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --no-deps


echo "Starting Drowsiness Detection System..."
python3 detector.py

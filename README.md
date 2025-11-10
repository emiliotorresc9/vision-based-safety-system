Vision-Based Safety and Decision System for Autonomous Driving

Author: Emilio Torres Caldera
Institution: Universidad Panamericana – B.E. Student in Artificial Intelligence (2025)


Demo Video: https://youtu.be/Vke6OkzY2vs

This project implements a vision-based perception and decision-making system inspired by autonomous driving safety architectures. It processes dashcam-style videos to detect pedestrians, vehicles, road signs, and traffic lights in real time using deep learning and computer vision. The system applies a Finite State Machine (FSM) and Time-to-Collision (TTC) estimation to simulate how a vehicle would react under different road conditions.

The architecture is divided into several main modules: the perception layer performs object detection using YOLOv8 with OpenCV, identifying and classifying relevant objects in each frame. A persistence filter ensures detections remain stable across frames to prevent flickering or false positives. The risk estimation module approximates the distance to pedestrians based on their bounding-box size and calculates TTC by analyzing how that distance changes over time. The decision layer uses these inputs to control the FSM, which determines one of three operational states: ADVANCE (no hazards), WARNING (potential risk such as a person, car, or yellow light), or STOP (imminent risk like a pedestrian too close or a red light).

Outputs include annotated videos with bounding boxes and current system state, real-time console feedback, and a CSV log containing frame-by-frame performance data. The project uses Python 3.12, YOLOv8 (Ultralytics, PyTorch), OpenCV, Rich Console for visualization, and YAML for configuration.

This system demonstrates how artificial vision can be used to make fast, explainable safety decisions similar to those used in Advanced Driver Assistance Systems (ADAS). It provides a modular foundation for research and development in autonomous vehicle perception, hazard prediction, and safety-critical decision-making using only visual input. The project highlights how accurate object detection and deterministic control logic can combine to reduce reaction time and improve reliability in real-time driving scenarios.

Usage:

Clone the repository.

Install dependencies: pip install -r requirements.txt

Place dashcam videos in the inputs folder.

Run: python run.py

Processed videos and CSV logs will appear in the outputs folder.

Developed as part of my Artificial Intelligence studies at Universidad Panamericana.
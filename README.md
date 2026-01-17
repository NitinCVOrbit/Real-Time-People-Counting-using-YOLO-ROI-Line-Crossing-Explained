# 🚶‍♂️ Real-Time People Counting using YOLO + ROI + Line Crossing

This project implements a **real-time people counting system** using **YOLO object detection with tracking**, **Region of Interest (ROI)** filtering, and **line crossing logic**.  
To improve counting accuracy, **center point smoothing** and **unique ID-based counting** are used to avoid duplicate counts.

The system is suitable for **smart surveillance**, **crowd analytics**, and **entry/exit monitoring** applications.

---

## 🔍 Features
- ✅ YOLO-based object detection & tracking
- ✅ Persistent tracking IDs for each person
- ✅ ROI-based filtering to avoid false counts
- ✅ Line crossing detection (Up & Down counting)
- ✅ Center point smoothing using deque
- ✅ Unique object counting using ID memory
- ✅ Real-time visualization with OpenCV
- ✅ Output video saving support

---

## 🧠 Core Concepts Used
- Object Detection & Multi-Object Tracking  
- Region of Interest (ROI)  
- Line Crossing Geometry  
- Center Point Averaging (Smoothing)  
- ID-based Memory Counting  

---

## 🛠️ Tech Stack
- **Python**
- **Ultralytics YOLO**
- **OpenCV**
- **NumPy**
- **Collections (deque, defaultdict)**
- **Computer Vision & Deep Learning**

---

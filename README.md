# WasteIt: Garbage Classifier & Materials Detector

Full-Stack Computer Vision web application designed to detect and classify 10 different types of waste materials in real-time to promote proper recycling.

![WasteIt Project Demo](wasteItReadme.gif)

**WasteIt** relies on a Deep Learning model to analyze camera frames and automatically categorize waste items into specific recycling groups.

---

### Demo
- **Frontend:** [https://m0ndares.github.io/WasteIt/src/html.html](https://m0ndares.github.io/WasteIt/src/html.html)
- **Backend API:** [https://wasteit.onrender.com](https://wasteit.onrender.com)

---

### The Problem
 Heavy models processing raw images without proper memory management frequently trigger out-of-memory crashes and race conditions.

### The Solution
The classifier only works well if it looks at the object and not at what is behind it, so this project implements a two-step Full-Stack pipeline:
1. **Frontend:** Captures periodic video frames every 3 seconds via an HTML5 Canvas API and transmits them asynchronously to the backend.
2. **Object detection:** Sends the frame to **SAM 3** (hosted on Roboflow), which looks for a list of common waste objects from text prompts, with no extra training. The backend keeps the largest one and crops the image around it.
3. **Preprocessing:** Squares the crop by dynamically injecting black borders via OpenCV to avoid aspect-ratio distortion.
4. **Inference:** Feeds the padded image into a custom-trained **EfficientNetB2** model, converted to TensorFlow Lite, to output the material class and prediction confidence.

---

### Key Features
* **10-Class Material Detection:** Accurately recognizes and segregates items into: `cardboard`, `metal`, `others`, `plastic`, `paper`, `glass`, `organic`, `battery`, `can`, and `clothes`.
* **Background Removal:** Crops the object before classifying it, so a plain wall is no longer reported as paper. If SAM 3 is unavailable, the full image is classified instead.
* **Fewer False Results:** Clothes only count when no other object is found, so the user's own shirt does not win over the object in their hand, and predictions below 50% confidence are not shown.
* **Thread-Safe Architecture:** Implements a Python `threading.Lock` mechanism inside Flask to safely handle concurrent API inference requests without breaking the model state.
* **Aspect-Ratio Preservation:** Preprocesses images by dynamically computing borders (`cv2.copyMakeBorder`) ensuring the objects do not warp before being resized to 260x260.
* **Memory-Optimized Pipeline:** Integrates active Python garbage collection (`gc.collect()`) and manual variable deletion after each prediction to prevent memory leaks in cloud deployments like Render.

---

### Tech Stack
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Backend API:** Python 3.12, Flask, Flask-CORS
- **Deep Learning Engine:** TensorFlow Lite, EfficientNetB2
- **Object Detection:** SAM 3 (Roboflow API)
- **Image Processing:** OpenCV, NumPy

---

### Core Dependencies
* `tensorflow`
* `opencv-python-headless`
* `flask` & `flask-cors`
* `requests`
* `keras`
* `numpy`

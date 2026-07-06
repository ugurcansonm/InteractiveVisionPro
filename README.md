# Interactive Computer Vision Studio (InteractiveVisionPro)

An advanced, object-oriented desktop workstation engineered for real-time video stream processing and dynamic computer vision manipulations. Developed in collaboration with **Ibrahim Ege Erdogan**, this application bridges theoretical image processing concepts with active observation by enabling engineers to apply complex convolution kernels and machine learning models both globally and through a dynamic, localized "lens" region tracked by the mouse cursor.

---

## 🚀 Key Architectural & Framework Features

* **Object-Oriented Desktop Wrapper:** Engineered entirely inside a modular `VideoProcessingEngine` class paradigm, ensuring clean state isolation across timeline controls, device hooks, and pixel streams.
* **Higher-Order Functions (HOF) in UI Architecture:** Leverages functional programming paradigms by deploying Higher-Order Functions via dynamic inline `lambda` expressions to abstractly bind UI widget commands (e.g., `command=lambda: ...`). This anonymous, runtime-instantiated mapping handles index values safely via lexical scoping without hardcoding single-use callback iterations.
* **Cross-Platform Asynchronous Input Binding:** Implements hardware abstraction hooks for cross-platform mouse wheel events (`<MouseWheel>`, `<Button-4>`, `<Button-5>`) to smoothly adjust filter coefficients on the fly without locking the main rendering thread.
* **Dual-State Dynamic Subsampling Mask (Lens):** Computes live coordinate boundary slices (`get_lens_coordinates`) on matrix arrays to apply localized convolution kernels inside a dynamic, fixed-size ($250\text{ px}$) region of interest (ROI), leaving the background canvas unaltered for immediate comparative assessment.
* **Intelligent Pedestrian Boundary Parsing (HOG):** Houses an integrated Histogram of Oriented Gradients (**HOG**) structural parser configured with a linear Support Vector Machine (**SVM**) default people detector for real-time human localization.
* **Polymorphic Snapshot Capture:** Features a localized region-of-interest or full-frame matrix exporter that flushes processed bitmap arrays to an automated `./snapshots` directory using persistent Unix epoch timestamp schemas.

<img width="800" height="435" alt="A3" src="https://github.com/user-attachments/assets/1fc04f39-5740-490f-a6af-d5a037d2331f" />
---
Developed by Ugurcan Sonmezoglu and Ibrahim Ege Erdogdu

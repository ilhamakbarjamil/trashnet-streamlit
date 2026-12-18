# TrashNet Streamlit

Run with Python 3.12:

    pip install -r requirements.txt
    streamlit run app.py

Upload a JPG/PNG image to classify one object into six TrashNet categories.
Uses the original ResNet50 S2 seed 43 checkpoint. Uploaded image bytes are
processed in the application session; this code does not write uploads to disk.
Scores are uncalibrated. Field-image performance has not been established.

Historical selected-checkpoint test accuracy: 93.37%; macro-F1: 0.9071.
Model SHA-256: d8e7eb9aa36233f32315ccfdb8650f22724caf8d729f6c560581ea4ae7a52e3a.
These dataset metrics are not a measurement of the deployed application's quality.

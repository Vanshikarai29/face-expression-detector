😃 Face Emotion Detection using CNN & OpenCV

This project performs real-time facial emotion recognition using a Convolutional Neural Network (CNN) trained on the FER-2013 dataset.
The model classifies a face into one of the following 7 emotions:

-Angry

-Disgust

-Fear

-Happy

-Neutral

-Sad

-Surprise

The project includes training code and real-time webcam inference using OpenCV.

📁 Project Structure
FACIALML/
│── fer2013.csv
│── emotion_cnn_model.h5
│── train_emotion_model.py
│── webcam_emotion_inference.py
│
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
│
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/

✔ We have a clean train-test split
✔ Images are inside emotion-wise folders (perfect for Keras ImageDataGenerator)

🚀 Features---------------

✔ Real-time emotion detection using webcam
✔ CNN model trained on FER-2013
✔ Detects 7 emotions
✔ Uses OpenCV Haarcascade for face detection
✔ Easy-to-run scripts
✔ Works on CPU/GPU

🧠 Technologies Used------------

Component	Technology
Language	Python
Deep Learning	TensorFlow / Keras
CV	OpenCV
Model	CNN
Dataset	FER-2013 (converted into image folders)
▶️ How to Run the Project
1. Install dependencies
pip install tensorflow opencv-python numpy matplotlib

2. Train the CNN (Optional)

If you want to retrain the model:

python train_emotion_model.py


This script:---------

Reads training images from train/

Builds and trains the CNN

Saves the model into emotion_cnn_model.h5

🎥 3. Run Real-time Emotion Detection
python webcam_emotion_inference.py


This script:

Opens your webcam

Detects faces

Loads emotion_cnn_model.h5

Predicts emotions

Draws green bounding boxes

Displays emotion label above the face

📊 Model Overview
Model Architecture

Your CNN generally contains:

Conv2D + MaxPooling layers

Dropout

Dense layers

Softmax output (7 classes)

Output Labels
["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

📸 Demo Screenshots (Add Your Own)
Happy

Sad

Angry

⚙️ Dataset Explanation

You converted FER-2013 (CSV) into images and created:

/train/<emotion>/
/test/<emotion>/


This fits perfectly with Keras:

flow_from_directory()

💡 Use Cases

Human-Computer Interaction

Behavior Analytics

Security & Monitoring

Learning & Psychology

AI Assistants

🤝 Contributing

Feel free to open issues or submit pull requests.

📜 License

This project is released under the MIT License.

✨ Author

Vanshika Rai
B.Tech CS | AI/ML Enthusiast
Open to collaboration & internships!

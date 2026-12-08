🌿 Plant Disease Detection System

Deep Learning-Based Plant Disease Classification Using MobileNetV2

📌 Project Overview

The Plant Disease Detection System is a deep learning-based application designed to identify plant diseases from leaf images.

The system uses a pre-trained MobileNetV2 Convolutional Neural Network (CNN) with Transfer Learning to classify uploaded plant leaf images into their corresponding disease categories.

A user-friendly web interface is developed using Streamlit, allowing users to upload an image of a plant leaf and receive the predicted disease category along with its confidence score.

This project aims to demonstrate how Artificial Intelligence and Deep Learning can be applied to agricultural applications.

🎯 Objectives

- Develop a deep learning model for plant disease classification.
- Apply Transfer Learning using MobileNetV2.
- Process and classify plant leaf images.
- Display prediction results with confidence scores.
- Develop an interactive web application using Streamlit.
- Explore the application of AI in smart agriculture.

🛠️ Technologies Used

Technology| Purpose
Python| Programming Language
TensorFlow| Deep Learning Framework
Keras| Model Development
MobileNetV2| Pre-trained CNN Architecture
NumPy| Numerical Operations
Pillow (PIL)| Image Processing
Streamlit| Web Application Development

🧠 Model Architecture

The project uses MobileNetV2, a lightweight Convolutional Neural Network architecture.

Transfer Learning is used to leverage pre-trained ImageNet weights.

The base model is initially frozen, and additional classification layers are used to predict plant disease categories.

Model Workflow

1. Input plant leaf image.
2. Image resizing to 160 × 160 pixels.
3. Image preprocessing using MobileNetV2 preprocessing.
4. Feature extraction using MobileNetV2.
5. Disease classification.
6. Prediction confidence calculation.
7. Display of the top three predictions.

✨ Key Features

- Image Upload: Upload plant leaf images in JPG, JPEG, and PNG formats.
- Disease Classification: Predict the disease category from the uploaded image.
- Confidence Score: Display the model's confidence in its prediction.
- Top 3 Predictions: Show the three most probable disease categories.
- Interactive Interface: Simple and user-friendly Streamlit application.
- Deep Learning Integration: Uses a MobileNetV2-based trained model.

📂 Project Structure

Plant-Disease-Detection/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── model/
    ├── plant_disease_model.keras
    └── class_names.json

⚙️ Installation and Setup

Follow these steps to run the project locally.

1. Clone the Repository

git clone https://github.com/your-username/Plant-Disease-Detection.git

2. Navigate to the Project Directory

cd Plant-Disease-Detection

3. Create a Virtual Environment (Optional)

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

4. Install Required Dependencies

pip install -r requirements.txt

5. Run the Application

streamlit run app.py

The application will open in your browser at:

http://localhost:8501

📊 Application Workflow

       Plant Leaf Image
               |
               ▼
         Image Upload
               |
               ▼
        Image Preprocessing
               |
               ▼
          MobileNetV2
               |
               ▼
       Disease Classification
               |
               ▼
       Prediction Probabilities
               |
               ▼
       Display Prediction Results

🔮 Future Scope

- Expand the system to support additional plant species and disease categories.
- Improve classification performance through further model optimization.
- Develop a mobile-friendly application.
- Integrate additional agricultural information and disease management guidance.
- Deploy the application on a cloud platform for wider accessibility.



---





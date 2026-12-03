Face Recognition System Using FaceNet

<p align="center">
  <b>A Deep Learning and Computer Vision Based Face Recognition System</b>
</p>

## 1. Project Overview


This project presents a real-time Face Recognition System developed using Python, Deep Learning, and Computer Vision.

The system identifies registered individuals by extracting facial features, generating numerical face embeddings, and comparing them with previously stored reference embeddings.

It uses MTCNN (Multi-task Cascaded Convolutional Networks) for face detection and facial extraction, along with a pre-trained FaceNet InceptionResnetV1 model with VGGFace2 weights for facial feature extraction.

The project also incorporates image augmentation techniques to increase dataset diversity and improve the representation of each individual.

## 2. Problem Statement

Traditional identification methods often rely on physical identification cards or manual verification. Face recognition provides an automated computer vision-based approach to identifying individuals using their facial characteristics.

The objective of this project is to develop a system capable of detecting faces, extracting distinguishing facial features, and recognizing registered individuals through similarity-based comparison.

## 3. Project Objectives

Develop a real-time face recognition application using Python.

Detect and extract facial regions using MTCNN.

Generate facial embeddings using a pre-trained FaceNet model.

Apply image augmentation to increase dataset diversity.

Store and manage reference facial embeddings.

Identify individuals using cosine similarity.

Classify unknown faces as unidentified when they do not meet the recognition threshold
## 4. Dataset Description


The dataset consists of facial images organized into individual folders, with each folder representing a person's identity.

Dataset Specifications

Parameter

Description

Original Images

100 images per person

Dataset Organization

Identity-wise folders

Image Formats

JPG, JPEG, PNG, BMP, WEBP

Augmentation Techniques

4

Augmented Images

Up to 400 per person

Potential Total

Up to 500 images per person

Data Augmentation

To increase dataset diversity, four image augmentation techniques are applied to every successfully processed original image.

Technique

Description

Horizontal Flipping

Creates a mirrored version of the original image

Brightness Adjustment

Increases brightness by a factor of 1.15

Rotation

Rotates the image by 7 degrees

Contrast Adjustment

Enhances image contrast by a factor of 1.15

Each original image can generate four additional augmented images, resulting in up to 500 images per person, including the original images.

## 5. Technologies and Tools Used


Technology

Purpose

Python

Core programming language

PyTorch

Deep learning framework

FaceNet

Facial feature extraction

InceptionResnetV1

Face embedding generation

VGGFace2

Pre-trained model weights

MTCNN

Face detection and extraction

OpenCV

Webcam access and image processing

NumPy

Numerical computations

Pillow (PIL)

Image processing and augmentation

Joblib

Storing and loading reference embeddings

Development Environment: Visual Studio Code

## 6. System Architecture

The system follows a multi-stage workflow consisting of dataset preparation, face detection, feature extraction, reference embedding generation, and real-time recognition.

Overall Workflow

       Original Face Dataset
                |
                v
       Data Preprocessing
                |
                v
        Data Augmentation
                |
                v
        Face Detection
             (MTCNN)
                |
                v
       Facial Extraction
                |
                v
          FaceNet Model
        (InceptionResnetV1)
                |
                v
        Face Embeddings
                |
                v
    Reference Embedding Storage
                |
                v
          Webcam Input
                |
                v
        Face Detection
                |
                v
       Feature Extraction
                |
                v
       Cosine Similarity
                |
                v
        Identity Matching
                |
          +-----+-----+
          |           |
          v           v
      Recognized   Unidentified
       Person         Face
## 7. Methodology

7.1 Dataset Preparation

Facial images are collected and organized into separate folders based on individual identities.

Each person contributes 100 original images to the dataset. These images serve as the initial reference data for the recognition system.

7.2 Data Augmentation

The augment_data.py script applies four transformations to each original image:

Horizontal flipping.

Brightness adjustment.

Slight image rotation.

Contrast adjustment.

The augmented images are saved in separate identity-wise folders inside Data/Augmented.

This increases the number and diversity of available reference images.

7.3 Face Detection Using MTCNN

MTCNN is used to detect and extract facial regions from the dataset images and webcam frames.

The extracted faces are resized to 160 × 160 pixels before being passed to the FaceNet model.

This helps provide standardized facial inputs for feature extraction.

7.4 Facial Feature Extraction Using FaceNet

The project uses the pre-trained InceptionResnetV1 architecture with VGGFace2 weights through the facenet-pytorch library.

FaceNet converts each detected face into a numerical representation known as a face embedding.

These embeddings represent distinguishing facial characteristics and allow the system to compare different face images mathematically.

The generated embeddings are L2-normalized before storage and comparison.

7.5 Reference Embedding Generation

The build_reference_embeddings.py script generates reference embeddings from both original and augmented images.

The process involves:

Loading images from the training and augmented datasets.

Converting images into RGB format.

Detecting and extracting faces using MTCNN.

Passing extracted faces through the FaceNet model.

Generating facial embeddings.

Normalizing the embeddings using L2 normalization.

Organizing embeddings according to individual identities.

The generated embeddings and processing counts are stored locally using Joblib in a file named face_references.pkl.

7.6 Real-Time Face Recognition

The realtime_recognition.py script performs real-time face recognition using a webcam.

The process involves:

Capturing video frames using OpenCV.

Converting captured frames into RGB format.

Detecting faces using MTCNN.

Extracting facial embeddings using FaceNet.

Comparing the extracted embeddings with stored reference embeddings.

Identifying the closest matching individual using cosine similarity.

Displaying the predicted identity and similarity score.

If the highest similarity score is below the configured threshold of 0.70, the system classifies the detected face as UNIDENTIFIED.

7.7 Face Matching Using Cosine Similarity

Cosine similarity is used to measure the similarity between the input facial embedding and the stored reference embeddings.

The mathematical formula is:

[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{|A||B|}
]

Where:

A represents the input face embedding.

B represents a stored reference embedding.

A · B represents the dot product.

||A|| and ||B|| represent the vector magnitudes.

Since the embeddings are normalized, their dot product can be used to calculate cosine similarity.

The system compares the input embedding against the stored embeddings of each registered individual and selects the highest similarity score.

A threshold of 0.70 is used to determine whether the detected face is recognized or unidentified.

## 8. Project Structure

```text
Face-Recognition-System/
│
├── Data/
│   ├── Train/
│   │   ├── Person_1/
│   │   ├── Person_2/
│   │   └── ...
│   │
│   └── Augmented/
│       ├── Person_1/
│       ├── Person_2/
│       └── ...
│
├── models/
│
├── augment_data.py
├── build_reference_embeddings.py
├── realtime_recognition.py
├── requirements.txt
├── .gitignore
└── README.md
```

### File Descriptions

| File / Folder | Description |
|---|---|
| Data/Train/ | Original facial images |
| Data/Augmented/ | Augmented facial images |
| models/ | Locally stored reference embeddings |
| augment_data.py | Performs image augmentation |
| build_reference_embeddings.py | Generates facial embeddings |
| realtime_recognition.py | Performs real-time face recognition |
| requirements.txt | Lists project dependencies |
| README.md | Project documentation |
## 9. Installation and Setup


Prerequisites

Python 3.10 or a compatible version.

A working webcam.

Git.

Visual Studio Code (recommended).

Step 1: Clone the Repository

git clone https://github.com/Shivanii-github/Face-Recognition-System.git

Step 2: Navigate to the Project Directory

cd Face-Recognition-System

Step 3: Create a Virtual Environment

python -m venv .venv

Step 4: Activate the Virtual Environment

For Windows:

.venv\Scripts\activate

Step 5: Install Dependencies

Install PyTorch and torchvision:

python -m pip install torch torchvision

Install the remaining dependencies:

python -m pip install facenet-pytorch opencv-python pillow numpy joblib

For GPU acceleration, install the PyTorch version compatible with your CUDA configuration.

Step 6: Prepare the Dataset

Organize the original facial images in the following structure:

Data/
└── Train/
    ├── Person_1/
    ├── Person_2/
    └── ...

Each person's folder should contain their respective facial images.

 ## 10. Execution Guide


Execute the following scripts in the specified order.

Step 1: Perform Data Augmentation

python augment_data.py

This generates augmented images and stores them inside Data/Augmented.

Step 2: Generate Reference Embeddings

python build_reference_embeddings.py

This script processes original and augmented images, extracts facial embeddings, and saves the reference data locally inside the models directory.

Step 3: Start Real-Time Face Recognition

python realtime_recognition.py

The webcam opens and the system begins detecting and recognizing registered individuals.

Press Q to stop the webcam and exit the application.

## 11. Recognition Output

The real-time recognition interface displays:

Bounding boxes around detected faces.

Predicted identity labels for recognized individuals.

Similarity scores for recognized faces.

An UNIDENTIFIED label for faces below the recognition threshold.

Screenshots of actual system execution and recognition results can be added to this section.

## 12. Limitations

Recognition performance may vary depending on lighting conditions and camera quality.

Changes in facial expressions, angles, and occlusions may affect recognition.

Performance depends on the quality and diversity of the reference dataset.

The similarity threshold may require tuning for different datasets and environments.

The current implementation uses webcam-based recognition.

## 13. Future Enhancements

Improve recognition performance under different lighting conditions.

Expand the dataset with additional identities and diverse facial images.

Evaluate performance using accuracy, precision, recall, and other suitable metrics.

Optimize real-time inference speed.

Develop a graphical user interface.

Explore deployment on edge devices.

 ## 14. Contributors

Developed as an academic group project by a team of five students.

## 15. Acknowledgements
FaceNet research and its facial embedding approach.

VGGFace2 dataset and pre-trained model weights.

The facenet-pytorch library.

PyTorch and OpenCV communities.

Note: This project was developed for academic and educational purposes. Facial images and generated biometric embeddings sho

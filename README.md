# ✍️ Handwritten Character Recognition (HDCR-ML)

A deep learning project that recognizes **handwritten characters** (letters A-Z and digits 0-9) using a **Convolutional Neural Network (CNN)**. Features a beautiful, interactive **Streamlit web interface** where users can draw characters or upload images and get real-time AI predictions.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-99.04%25-00C853?style=for-the-badge)

---

## 📌 What This Project Does

This project provides a complete **end-to-end machine learning pipeline** for handwritten character recognition:

1. **Data Preprocessing** — Combines the [A-Z Handwritten Letters Dataset](https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format) (372,450 samples) with the [MNIST Digits Dataset](http://yann.lecun.com/exdb/mnist/) (70,000 samples) to create a unified **442,450-sample dataset** covering **36 classes** (A-Z + 0-9).

2. **Model Training** — Trains a CNN model that achieves **99.04% test accuracy** on 88,490 test samples.

3. **Interactive Web App** — A Streamlit-based web interface where users can:
   - **Draw** characters directly on an interactive canvas
   - **Upload** images of handwritten characters
   - See **top-3 predictions** with confidence scores in real time

---

## 🧠 Model Architecture

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| Conv2D (32 filters, 5×5) + ReLU | (24, 24, 32) | 832 |
| BatchNormalization | (24, 24, 32) | 128 |
| Conv2D (32 filters, 5×5) + ReLU | (20, 20, 32) | 25,632 |
| BatchNormalization | (20, 20, 32) | 128 |
| MaxPooling2D (2×2) | (10, 10, 32) | 0 |
| Dropout (0.25) | (10, 10, 32) | 0 |
| BatchNormalization | (10, 10, 32) | 128 |
| Flatten | (3200) | 0 |
| Dense (256) + ReLU | (256) | 819,456 |
| Dense (36) + Softmax | (36) | 9,252 |

> **Total Parameters:** 855,556 | **Test Accuracy:** 99.04% | **Test Loss:** 0.0415

---

## 📁 Project Structure

```
hdcr_ml/
├── .streamlit/
│   └── config.toml              # Streamlit theme configuration
├── dataset/                      # Raw CSV data (not tracked in git)
├── models/
│   ├── best_loss_model.h5       # Best model by training loss
│   └── best_val_loss_model.h5   # Best model by validation loss (used in app)
├── numpy/
│   ├── train_data.npy           # Preprocessed training images
│   ├── train_labels.npy         # Training labels (one-hot encoded)
│   ├── test_data.npy            # Preprocessed test images
│   └── test_labels.npy          # Test labels (one-hot encoded)
├── app.py                       # Streamlit web application
├── Application.ipynb            # OpenCV-based live recognition app
├── CNN_architecture.ipynb       # Model building, training & evaluation
├── Data_Preprocessing.ipynb     # Data loading, merging & preprocessing
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

---

## 🔧 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| **tensorflow** | >= 2.15.0 | Deep learning framework (model building, training, inference) |
| **numpy** | >= 1.24.0 | Numerical computations and array operations |
| **pandas** | >= 2.0.0 | Data loading and manipulation (CSV processing) |
| **scikit-learn** | >= 1.3.0 | Train/test splitting, confusion matrix, shuffling |
| **matplotlib** | >= 3.7.0 | Plotting training curves and data visualizations |
| **seaborn** | >= 0.13.0 | Confusion matrix heatmap visualization |
| **opencv-python** | >= 4.8.0 | Image preprocessing (resize, grayscale, thresholding) |
| **streamlit** | >= 1.32.0 | Web application framework for the interactive UI |
| **streamlit-drawable-canvas** | >= 0.9.3 | Drawing canvas component for Streamlit |
| **Pillow** | >= 10.0.0 | Image file handling for uploads |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/hdcr_ml.git
cd hdcr_ml

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

### Running the Notebooks

To retrain the model or preprocess data from scratch:

1. **Download the dataset** — Place `A_Z Handwritten Data.csv` inside a `dataset/` folder
2. **Run `Data_Preprocessing.ipynb`** — Prepares and saves the training/test data
3. **Run `CNN_architecture.ipynb`** — Trains the CNN and saves model weights
4. **Run `Application.ipynb`** — (Optional) OpenCV-based desktop GUI app

---

## 📊 Training Results

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy |
|-------|--------------|-------------------|-----------------|---------------------|
| 1 | 0.1672 | 95.24% | 0.0893 | 97.44% |
| 5 | 0.0331 | 98.93% | 0.0540 | 98.49% |
| 9 | 0.0186 | 99.37% | 0.0415 | **99.04%** |
| 10 | 0.0168 | 99.43% | 0.0441 | 99.00% |

---

## 💡 Use Cases

- **Education** — Helps students learn about CNNs, image classification, and deep learning pipelines
- **Digitization** — Can be extended to digitize handwritten notes, forms, or documents
- **Postal Services** — Recognizing handwritten zip codes and addresses on mail
- **Banking** — Reading handwritten cheque amounts and account numbers
- **Accessibility** — Assisting visually impaired users by converting handwritten text to digital format
- **Research** — A baseline model for handwriting recognition research and experimentation

---

## 🛠️ Tech Stack

- **Deep Learning:** TensorFlow / Keras (CNN)
- **Data Processing:** NumPy, Pandas, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Image Processing:** OpenCV, Pillow
- **Web Framework:** Streamlit
- **Drawing Interface:** streamlit-drawable-canvas

---

## 📄 License

This project is for educational purposes. Feel free to use and modify it for your own learning.

---

<p align="center">
  Built with ❤️ using TensorFlow &amp; Streamlit
</p>

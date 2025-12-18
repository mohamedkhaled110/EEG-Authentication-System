# 🧠 EEG Authentication System

A deep learning-based biometric authentication system using EEG (Electroencephalogram) brain signals. This system uses Convolutional Neural Networks (CNN) to create unique "brain fingerprints" for user identification and verification.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🌟 Features

- **User Enrollment**: Register new users by uploading their EEG data files (.edf format)
- **Authentication**: Verify user identity using brain signal patterns
- **Brain Fingerprinting**: Generate unique 128-dimensional neural embeddings
- **Real-time Visualization**: Interactive charts showing EEG signals and authentication results
- **Pre-trained Model**: Ready-to-use CNN model trained on 109 subjects (99.33% accuracy)

## 🚀 Live Demo

Try the app here: [EEG Authentication System on Streamlit](https://mohamedkhaled110-eeg-authentication-system.streamlit.app)

## 📊 Model Performance

| Metric                 | Value  |
| ---------------------- | ------ |
| Training Accuracy      | 99.83% |
| Validation Accuracy    | 99.33% |
| Subjects Trained       | 109    |
| Fingerprint Dimensions | 128    |

## 🛠️ Technology Stack

- **Deep Learning**: TensorFlow/Keras CNN architecture
- **EEG Processing**: MNE-Python library
- **Web Framework**: Streamlit
- **Visualization**: Plotly
- **Dataset**: PhysioNet EEG Motor Movement/Imagery Dataset

## 📁 Project Structure

```
├── app.py                  # Main Streamlit application
├── models/
│   ├── eeg_auth_model.h5       # Pre-trained CNN model
│   └── fingerprint_model.h5    # Fingerprint extraction model
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Streamlit configuration
└── README.md
```

## 🔧 Installation

### Local Setup

1. Clone the repository:

```bash
git clone https://github.com/mohamedkhaled110/EEG-Authentication-System.git
cd EEG-Authentication-System
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

4. Open your browser at `http://localhost:8501`

## 📝 How It Works

### 1. EEG Signal Processing

- Load EEG data from .edf files using MNE library
- Apply bandpass filtering (0.5-45 Hz)
- Extract epochs and normalize signals

### 2. CNN Feature Extraction

- Multi-layer CNN processes spatial-temporal patterns
- Extracts hierarchical features from brain signals
- Generates 128-dimensional "brain fingerprint"

### 3. Authentication

- Compare user's brain fingerprint with enrolled templates
- Calculate similarity score using cosine similarity
- Threshold-based decision for accept/reject

## 📈 Architecture

```
Input EEG Signal (64 channels × 160 samples)
    ↓
Conv1D Layer (64 filters) + BatchNorm + ReLU
    ↓
Conv1D Layer (128 filters) + BatchNorm + ReLU
    ↓
Conv1D Layer (256 filters) + BatchNorm + ReLU
    ↓
Global Average Pooling
    ↓
Dense Layer (128) → Brain Fingerprint
    ↓
Dense Layer (109) → Classification
```

## 🔒 Security Considerations

- EEG signals are unique biometric identifiers
- Cannot be stolen or replicated like passwords
- Non-invasive and user-friendly
- Provides continuous authentication capability

## 📚 Dataset

This project uses the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/):

- 109 subjects
- 64-channel EEG recordings
- Motor movement and imagery tasks

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Mohamed Khaled**

- GitHub: [@mohamedkhaled110](https://github.com/mohamedkhaled110)

## 🙏 Acknowledgments

- PhysioNet for providing the EEG dataset
- MNE-Python community for EEG processing tools
- Streamlit team for the amazing web framework

---

⭐ Star this repo if you find it useful!

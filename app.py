"""
EEG Authentication System - Futuristic Streamlit App
A CNN-based biometric authentication system using brainwave patterns
"""

import streamlit as st
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_curve, auc
from scipy.spatial.distance import cosine
import plotly.graph_objects as go
import plotly.express as px
import time

# Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = '3'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = '0'

import tensorflow as tf
import mne
mne.set_log_level('ERROR')

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="NeuroAuth - EEG Authentication",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============== FUTURISTIC CSS THEME ==============
st.markdown("""
<style>
    /* Import futuristic font */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');
    
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #0f0f23 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0d1a 0%, #1a1a2e 100%);
        border-right: 1px solid #00f5ff33;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Orbitron', monospace !important;
        background: linear-gradient(90deg, #00f5ff, #7b2cbf, #00f5ff);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient 3s ease infinite;
    }
    
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Regular text */
    p, span, label, .stMarkdown {
        font-family: 'Rajdhani', sans-serif !important;
        color: #b8b8d1;
    }
    
    /* Metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #2d2d44 100%);
        border: 1px solid #00f5ff44;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.1);
    }
    
    [data-testid="stMetricValue"] {
        font-family: 'Orbitron', monospace !important;
        color: #00f5ff !important;
        text-shadow: 0 0 10px rgba(0, 245, 255, 0.5);
    }
    
    [data-testid="stMetricLabel"] {
        font-family: 'Rajdhani', sans-serif !important;
        color: #7b2cbf !important;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    /* Buttons */
    .stButton > button {
        font-family: 'Orbitron', monospace !important;
        background: linear-gradient(135deg, #7b2cbf 0%, #00f5ff 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 15px 30px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 2px;
        transition: all 0.3s ease;
        box-shadow: 0 0 20px rgba(123, 44, 191, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 30px rgba(0, 245, 255, 0.6);
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #7b2cbf, #00f5ff);
        border-radius: 10px;
    }
    
    /* Select boxes */
    .stSelectbox > div > div {
        background: #1a1a2e;
        border: 1px solid #00f5ff44;
        border-radius: 10px;
        color: #e0e0e0;
    }
    
    /* Sliders */
    .stSlider > div > div > div {
        background: #00f5ff;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #2d2d44 100%);
        border: 2px dashed #00f5ff44;
        border-radius: 15px;
        padding: 20px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        font-family: 'Orbitron', monospace !important;
        background: linear-gradient(135deg, #1a1a2e 0%, #2d2d44 100%);
        border: 1px solid #7b2cbf44;
        border-radius: 10px;
        color: #00f5ff !important;
    }
    
    /* Success/Error messages */
    .stSuccess {
        background: linear-gradient(135deg, #0a2e0a 0%, #1a4a1a 100%);
        border: 1px solid #00ff0044;
        border-radius: 10px;
    }
    
    .stError {
        background: linear-gradient(135deg, #2e0a0a 0%, #4a1a1a 100%);
        border: 1px solid #ff000044;
        border-radius: 10px;
    }
    
    /* Custom card class */
    .cyber-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #2d2d44 100%);
        border: 1px solid #00f5ff33;
        border-radius: 20px;
        padding: 25px;
        margin: 10px 0;
        box-shadow: 0 0 30px rgba(0, 245, 255, 0.1);
    }
    
    .glow-text {
        color: #00f5ff;
        text-shadow: 0 0 10px rgba(0, 245, 255, 0.8);
        font-family: 'Orbitron', monospace;
    }
    
    .purple-glow {
        color: #7b2cbf;
        text-shadow: 0 0 10px rgba(123, 44, 191, 0.8);
    }
    
    /* Animated border */
    .animated-border {
        position: relative;
        background: #1a1a2e;
        border-radius: 20px;
        padding: 25px;
    }
    
    .animated-border::before {
        content: '';
        position: absolute;
        top: -2px;
        left: -2px;
        right: -2px;
        bottom: -2px;
        background: linear-gradient(45deg, #00f5ff, #7b2cbf, #00f5ff, #7b2cbf);
        background-size: 400% 400%;
        border-radius: 22px;
        z-index: -1;
        animation: borderGlow 3s ease infinite;
    }
    
    @keyframes borderGlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Brain wave animation */
    .brain-icon {
        font-size: 4rem;
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.1); opacity: 0.8; }
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Orbitron', monospace !important;
        background: linear-gradient(135deg, #1a1a2e 0%, #2d2d44 100%);
        border: 1px solid #00f5ff33;
        border-radius: 10px 10px 0 0;
        color: #b8b8d1;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #7b2cbf 0%, #00f5ff 100%);
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)


# ============== CONFIGURATION ==============
class Config:
    """Configuration settings for the EEG Authentication System"""
    DATASET_PATH = './data'  # Local data path
    RUN_ID = 1
    TARGET_CHANNELS = ['Oz', 'T7', 'Cz']
    WINDOW_SIZE = 160
    STRIDE = 4
    SAMPLE_RATE = 160
    TRAIN_SUBJECTS = range(1, 90)
    TEST_SUBJECTS = range(90, 109)
    BATCH_SIZE = 64
    EPOCHS = 10


# ============== DATA PROCESSING FUNCTIONS ==============
def gram_schmidt(vectors):
    """
    Orthogonalizes channels to remove correlation (Paper Method).
    Args:
        vectors (np.array): Shape (n_samples, n_channels)
    Returns:
        np.array: Orthogonalized vectors
    """
    basis = np.zeros_like(vectors)
    for i in range(vectors.shape[1]):
        v = vectors[:, i]
        u = v.copy()
        for j in range(i):
            prev_u = basis[:, j]
            norm_prev = np.dot(prev_u, prev_u)
            if norm_prev > 1e-10:
                projection = (np.dot(v, prev_u) / norm_prev) * prev_u
                u -= projection
        basis[:, i] = u
    return basis


def create_segments(data, label, window_size, stride):
    """Slice continuous signal into training segments."""
    n_samples = data.shape[0]
    segments = []
    labels = []
    for start in range(0, n_samples - window_size + 1, stride):
        end = start + window_size
        segment = data[start:end, :]
        if segment.shape == (window_size, data.shape[1]):
            segments.append(segment)
            labels.append(label)
    return segments, labels


def load_edf_file(file_path, config):
    """Load and preprocess a single EDF file."""
    try:
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        if raw.info['sfreq'] != config.SAMPLE_RATE:
            raw.resample(config.SAMPLE_RATE, npad="auto", verbose=False)
        
        mne.rename_channels(raw.info, lambda x: x.strip('.'))
        
        # Check if target channels exist
        available_channels = raw.ch_names
        target_found = [ch for ch in config.TARGET_CHANNELS if ch in available_channels]
        
        if len(target_found) < len(config.TARGET_CHANNELS):
            # Try to find similar channels
            return None, f"Missing channels. Available: {available_channels[:10]}"
        
        raw.pick(config.TARGET_CHANNELS)
        data = raw.get_data().T
        
        # Apply Gram-Schmidt & Scaling
        data = gram_schmidt(data)
        scaler = MinMaxScaler(feature_range=(0, 1))
        data = scaler.fit_transform(data)
        
        return data, None
    except Exception as e:
        return None, str(e)


def load_data_for_subjects(subject_list, config, progress_callback=None):
    """Loads, orthogonalizes, and segments data for a list of subjects."""
    all_X = []
    all_y = []
    loaded_count = 0
    
    for i, subject_id in enumerate(subject_list):
        try:
            path = f"{config.DATASET_PATH}/S{subject_id:03d}/S{subject_id:03d}R{config.RUN_ID:02d}.edf"
            if not os.path.exists(path):
                continue
            
            raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
            if raw.info['sfreq'] != config.SAMPLE_RATE:
                raw.resample(config.SAMPLE_RATE, npad="auto", verbose=False)
            
            mne.rename_channels(raw.info, lambda x: x.strip('.'))
            try:
                raw.pick(config.TARGET_CHANNELS)
            except ValueError:
                continue
            
            data = raw.get_data().T
            data = gram_schmidt(data)
            scaler = MinMaxScaler(feature_range=(0, 1))
            data = scaler.fit_transform(data)
            
            X, y = create_segments(data, i, config.WINDOW_SIZE, config.STRIDE)
            all_X.extend(X)
            all_y.extend(y)
            loaded_count += 1
            
            if progress_callback:
                progress_callback(i + 1, len(subject_list), subject_id)
                
        except Exception as e:
            continue
    
    return np.array(all_X), np.array(all_y), loaded_count


# ============== MODEL FUNCTIONS ==============
def build_cnn_model(input_shape, num_classes):
    """Build the CNN model for EEG authentication."""
    inputs = tf.keras.Input(shape=input_shape)
    
    x = tf.keras.layers.Reshape((input_shape[0], input_shape[1], 1))(inputs)
    
    # Block 1
    x = tf.keras.layers.Conv2D(32, kernel_size=(5, 2), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 1))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    # Block 2
    x = tf.keras.layers.Conv2D(64, kernel_size=(3, 2), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 1))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    # Block 3
    x = tf.keras.layers.Conv2D(128, kernel_size=(3, 2), activation="relu", padding="same")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # Fingerprint layer
    features = tf.keras.layers.Dense(128, activation="relu", name="fingerprint_layer")(x)
    
    # Classification head
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(features)
    
    model = tf.keras.Model(inputs, outputs)
    return model


def evaluate_authentication(model, X_test, y_test):
    """Calculates ROC and EER for authentication evaluation."""
    unique_users = np.unique(y_test)
    all_gen_scores = []
    all_imp_scores = []
    
    embeddings = model.predict(X_test, batch_size=128, verbose=0)
    
    for user_idx in unique_users:
        user_indices = np.where(y_test == user_idx)[0]
        impostor_indices = np.where(y_test != user_idx)[0]
        
        split_point = len(user_indices) // 2
        enroll_indices = user_indices[:split_point]
        probe_indices = user_indices[split_point:]
        
        if len(enroll_indices) == 0 or len(probe_indices) == 0:
            continue
        
        enroll_vecs = embeddings[enroll_indices]
        template = np.mean(enroll_vecs, axis=0)
        
        probe_vecs = embeddings[probe_indices]
        for vec in probe_vecs:
            dist = cosine(template, vec)
            all_gen_scores.append(dist)
        
        np.random.shuffle(impostor_indices)
        sel_imp_indices = impostor_indices[:100]
        imp_vecs = embeddings[sel_imp_indices]
        for vec in imp_vecs:
            dist = cosine(template, vec)
            all_imp_scores.append(dist)
    
    y_true = [1] * len(all_gen_scores) + [0] * len(all_imp_scores)
    y_scores = (1 - np.array(all_gen_scores)).tolist() + (1 - np.array(all_imp_scores)).tolist()
    
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
    EER = fpr[eer_idx]
    optimal_threshold = thresholds[eer_idx]
    
    return {
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'eer': EER,
        'threshold': optimal_threshold,
        'gen_scores': all_gen_scores,
        'imp_scores': all_imp_scores
    }


# ============== VISUALIZATION FUNCTIONS ==============
def create_roc_curve(results):
    """Create a futuristic ROC curve visualization."""
    fig = go.Figure()
    
    # ROC curve
    fig.add_trace(go.Scatter(
        x=results['fpr'],
        y=results['tpr'],
        mode='lines',
        name=f'ROC Curve (AUC = {results["roc_auc"]:.3f})',
        line=dict(color='#00f5ff', width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 245, 255, 0.1)'
    ))
    
    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='#7b2cbf', width=2, dash='dash')
    ))
    
    # EER point
    eer_idx = np.nanargmin(np.absolute((1 - results['tpr']) - results['fpr']))
    fig.add_trace(go.Scatter(
        x=[results['fpr'][eer_idx]],
        y=[results['tpr'][eer_idx]],
        mode='markers',
        name=f'EER Point ({results["eer"]*100:.2f}%)',
        marker=dict(color='#ff6b6b', size=15, symbol='star')
    ))
    
    fig.update_layout(
        title=dict(
            text='🔐 Authentication ROC Curve',
            font=dict(size=20, color='#00f5ff')
        ),
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        paper_bgcolor='rgba(26, 26, 46, 0.8)',
        plot_bgcolor='rgba(10, 10, 15, 0.9)',
        font=dict(color='#b8b8d1'),
        legend=dict(
            bgcolor='rgba(26, 26, 46, 0.8)',
            bordercolor='#00f5ff',
            borderwidth=1
        ),
        xaxis=dict(gridcolor='#2d2d44', zerolinecolor='#2d2d44'),
        yaxis=dict(gridcolor='#2d2d44', zerolinecolor='#2d2d44')
    )
    
    return fig


def create_score_distribution(gen_scores, imp_scores):
    """Create score distribution visualization."""
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=gen_scores,
        name='Genuine Users',
        opacity=0.7,
        marker_color='#00f5ff',
        nbinsx=50
    ))
    
    fig.add_trace(go.Histogram(
        x=imp_scores,
        name='Impostors',
        opacity=0.7,
        marker_color='#ff6b6b',
        nbinsx=50
    ))
    
    fig.update_layout(
        title=dict(
            text='📊 Score Distribution Analysis',
            font=dict(size=20, color='#00f5ff')
        ),
        xaxis_title='Cosine Distance',
        yaxis_title='Frequency',
        barmode='overlay',
        paper_bgcolor='rgba(26, 26, 46, 0.8)',
        plot_bgcolor='rgba(10, 10, 15, 0.9)',
        font=dict(color='#b8b8d1'),
        legend=dict(
            bgcolor='rgba(26, 26, 46, 0.8)',
            bordercolor='#00f5ff',
            borderwidth=1
        ),
        xaxis=dict(gridcolor='#2d2d44'),
        yaxis=dict(gridcolor='#2d2d44')
    )
    
    return fig


def create_eeg_visualization(data, channel_names):
    """Create EEG signal visualization."""
    fig = go.Figure()
    
    colors = ['#00f5ff', '#7b2cbf', '#ff6b6b']
    
    for i, (ch_name, color) in enumerate(zip(channel_names, colors)):
        fig.add_trace(go.Scatter(
            y=data[:, i] + i * 1.5,
            mode='lines',
            name=ch_name,
            line=dict(color=color, width=1.5)
        ))
    
    fig.update_layout(
        title=dict(
            text='🧠 EEG Signal Visualization',
            font=dict(size=20, color='#00f5ff')
        ),
        xaxis_title='Samples',
        yaxis_title='Amplitude (Normalized + Offset)',
        paper_bgcolor='rgba(26, 26, 46, 0.8)',
        plot_bgcolor='rgba(10, 10, 15, 0.9)',
        font=dict(color='#b8b8d1'),
        legend=dict(
            bgcolor='rgba(26, 26, 46, 0.8)',
            bordercolor='#00f5ff',
            borderwidth=1
        ),
        xaxis=dict(gridcolor='#2d2d44'),
        yaxis=dict(gridcolor='#2d2d44', showticklabels=False)
    )
    
    return fig


def create_training_history(history):
    """Create training history visualization."""
    fig = go.Figure()
    
    epochs = list(range(1, len(history['loss']) + 1))
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=history['accuracy'],
        mode='lines+markers',
        name='Training Accuracy',
        line=dict(color='#00f5ff', width=2),
        marker=dict(size=8)
    ))
    
    if 'val_accuracy' in history:
        fig.add_trace(go.Scatter(
            x=epochs,
            y=history['val_accuracy'],
            mode='lines+markers',
            name='Validation Accuracy',
            line=dict(color='#7b2cbf', width=2),
            marker=dict(size=8)
        ))
    
    fig.update_layout(
        title=dict(
            text='📈 Training Progress',
            font=dict(size=20, color='#00f5ff')
        ),
        xaxis_title='Epoch',
        yaxis_title='Accuracy',
        paper_bgcolor='rgba(26, 26, 46, 0.8)',
        plot_bgcolor='rgba(10, 10, 15, 0.9)',
        font=dict(color='#b8b8d1'),
        legend=dict(
            bgcolor='rgba(26, 26, 46, 0.8)',
            bordercolor='#00f5ff',
            borderwidth=1
        ),
        xaxis=dict(gridcolor='#2d2d44'),
        yaxis=dict(gridcolor='#2d2d44')
    )
    
    return fig


# ============== PRE-TRAINED MODEL PATH ==============
PRETRAINED_MODEL_PATH = "./models/eeg_auth_model.h5"
PRETRAINED_FINGERPRINT_PATH = "./models/fingerprint_model.h5"


# ============== AUTO-LOAD PRE-TRAINED MODEL ==============
@st.cache_resource
def load_pretrained_model():
    """Load the pre-trained model on startup."""
    try:
        if os.path.exists(PRETRAINED_MODEL_PATH):
            model = tf.keras.models.load_model(PRETRAINED_MODEL_PATH)
            return model
    except Exception as e:
        st.warning(f"Could not load pre-trained model: {e}")
    return None

@st.cache_resource
def load_fingerprint_model():
    """Load the pre-trained fingerprint model on startup."""
    try:
        if os.path.exists(PRETRAINED_FINGERPRINT_PATH):
            model = tf.keras.models.load_model(PRETRAINED_FINGERPRINT_PATH)
            return model
    except Exception as e:
        st.warning(f"Could not load fingerprint model: {e}")
    return None


# ============== SESSION STATE INITIALIZATION ==============
if 'model' not in st.session_state:
    st.session_state.model = load_pretrained_model()
if 'fingerprint_model' not in st.session_state:
    st.session_state.fingerprint_model = load_fingerprint_model()
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'enrolled_users' not in st.session_state:
    st.session_state.enrolled_users = {}
if 'config' not in st.session_state:
    st.session_state.config = Config()


# ============== SIDEBAR ==============
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <div class='brain-icon'>🧠</div>
        <h1 style='font-size: 1.8rem; margin-top: 10px;'>NeuroAuth</h1>
        <p style='color: #7b2cbf; font-size: 0.9rem;'>EEG Authentication System</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Navigation
    page = st.radio(
        "🔮 Navigation",
        ["🏠 Dashboard", "📊 Data Explorer", "🎯 Train Model", "🔐 Authentication", "⚙️ Settings"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # System Status
    st.markdown("### 📡 System Status")
    
    model_status = "🟢 Ready" if st.session_state.model else "🔴 Not Loaded"
    st.markdown(f"**Model:** {model_status}")
    
    enrolled = len(st.session_state.enrolled_users)
    st.markdown(f"**Enrolled Users:** {enrolled}")
    
    st.markdown("---")
    
    st.markdown("""
    <div style='text-align: center; padding: 10px;'>
        <p style='font-size: 0.8rem; color: #666;'>
            Powered by CNN Deep Learning<br>
            v2.0 | 2024
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============== MAIN CONTENT ==============

# Dashboard Page
if page == "🏠 Dashboard":
    st.markdown("""
    <div style='text-align: center; padding: 40px 0;'>
        <h1 style='font-size: 3rem;'>🧠 NeuroAuth</h1>
        <p style='font-size: 1.3rem; color: #7b2cbf;'>
            Next-Generation Biometric Authentication Using Brainwave Patterns
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='cyber-card'>
            <h3 style='text-align: center;'>🔒 Secure</h3>
            <p style='text-align: center;'>
                Brainwave patterns are unique and cannot be stolen or replicated like passwords.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='cyber-card'>
            <h3 style='text-align: center;'>⚡ Fast</h3>
            <p style='text-align: center;'>
                Real-time authentication in milliseconds using optimized CNN architecture.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='cyber-card'>
            <h3 style='text-align: center;'>🎯 Accurate</h3>
            <p style='text-align: center;'>
                State-of-the-art accuracy with low Equal Error Rate (EER).
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Quick Stats
    st.markdown("### 📊 Quick Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Status", "Active" if st.session_state.model else "Inactive")
    with col2:
        st.metric("Enrolled Users", len(st.session_state.enrolled_users))
    with col3:
        st.metric("EEG Channels", len(st.session_state.config.TARGET_CHANNELS))
    with col4:
        st.metric("Window Size", f"{st.session_state.config.WINDOW_SIZE} samples")
    
    # How it works
    st.markdown("### 🔬 How It Works")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class='cyber-card'>
            <h4>1️⃣ Signal Acquisition</h4>
            <p>EEG signals are captured from specific brain regions (Oz, T7, Cz) during rest state.</p>
            
            <h4>2️⃣ Preprocessing</h4>
            <p>Gram-Schmidt orthogonalization removes channel correlations, followed by normalization.</p>
            
            <h4>3️⃣ Feature Extraction</h4>
            <p>A deep CNN extracts unique brainwave fingerprints from the processed signals.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='cyber-card'>
            <h4>4️⃣ Template Creation</h4>
            <p>Multiple samples are averaged to create a robust user template.</p>
            
            <h4>5️⃣ Authentication</h4>
            <p>New samples are compared against stored templates using cosine similarity.</p>
            
            <h4>6️⃣ Decision</h4>
            <p>Access is granted if similarity exceeds the optimal threshold.</p>
        </div>
        """, unsafe_allow_html=True)


# Data Explorer Page
elif page == "📊 Data Explorer":
    st.markdown("## 📊 EEG Data Explorer")
    
    st.markdown("""
    <div class='cyber-card'>
        <p>Upload an EDF file to visualize and analyze EEG signals. The system will automatically 
        extract the target channels and apply preprocessing.</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload EDF File",
        type=['edf'],
        help="Upload an EDF file containing EEG recordings"
    )
    
    if uploaded_file:
        # Save temporarily
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("🔄 Processing EEG data..."):
            data, error = load_edf_file(temp_path, st.session_state.config)
            os.remove(temp_path)
        
        if error:
            st.error(f"❌ Error loading file: {error}")
        else:
            st.success("✅ File loaded successfully!")
            
            # Display info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Samples", data.shape[0])
            with col2:
                st.metric("Channels", data.shape[1])
            with col3:
                st.metric("Duration", f"{data.shape[0]/160:.2f}s")
            
            # Visualize
            fig = create_eeg_visualization(data, st.session_state.config.TARGET_CHANNELS)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show segments
            X, y = create_segments(data, 0, 
                                  st.session_state.config.WINDOW_SIZE,
                                  st.session_state.config.STRIDE)
            st.info(f"📦 Created {len(X)} segments with window size {st.session_state.config.WINDOW_SIZE}")


# Train Model Page
elif page == "🎯 Train Model":
    st.markdown("## 🎯 Model Training")
    
    tab1, tab2 = st.tabs(["📁 Train from Dataset", "📤 Load Pre-trained"])
    
    with tab1:
        st.markdown("""
        <div class='cyber-card'>
            <h4>Training Configuration</h4>
            <p>Configure the training parameters and start the training process.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            dataset_path = st.text_input(
                "Dataset Path",
                value=st.session_state.config.DATASET_PATH,
                help="Path to the PhysioNet EEG dataset"
            )
            
            epochs = st.slider("Epochs", 1, 50, st.session_state.config.EPOCHS)
            batch_size = st.select_slider("Batch Size", [16, 32, 64, 128, 256], value=64)
        
        with col2:
            train_start = st.number_input("Training Subjects Start", 1, 100, 1)
            train_end = st.number_input("Training Subjects End", 2, 109, 89)
            window_size = st.slider("Window Size", 80, 320, 160)
        
        if st.button("🚀 Start Training", use_container_width=True):
            # Update config
            st.session_state.config.DATASET_PATH = dataset_path
            st.session_state.config.EPOCHS = epochs
            st.session_state.config.BATCH_SIZE = batch_size
            st.session_state.config.WINDOW_SIZE = window_size
            st.session_state.config.TRAIN_SUBJECTS = range(train_start, train_end + 1)
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(current, total, subject_id):
                progress = current / total
                progress_bar.progress(progress)
                status_text.text(f"Loading Subject S{subject_id:03d}... ({current}/{total})")
            
            with st.spinner("📥 Loading training data..."):
                X_train, y_train, loaded = load_data_for_subjects(
                    st.session_state.config.TRAIN_SUBJECTS,
                    st.session_state.config,
                    update_progress
                )
            
            if len(X_train) == 0:
                st.error("❌ No data loaded. Check dataset path.")
            else:
                st.success(f"✅ Loaded {len(X_train)} samples from {loaded} subjects")
                
                # Prepare data
                X_train = X_train.astype(np.float32)
                y_train = y_train.astype(np.int32)
                idx = np.arange(len(X_train))
                np.random.shuffle(idx)
                X_train, y_train = X_train[idx], y_train[idx]
                
                # Build model
                status_text.text("🔧 Building model...")
                model = build_cnn_model(
                    (st.session_state.config.WINDOW_SIZE, 3),
                    len(st.session_state.config.TRAIN_SUBJECTS)
                )
                model.compile(
                    optimizer='adam',
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                # Train
                status_text.text("🧠 Training neural network...")
                
                history = model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.1,
                    verbose=0
                )
                
                # Save to session
                st.session_state.model = model
                st.session_state.fingerprint_model = tf.keras.Model(
                    inputs=model.input,
                    outputs=model.get_layer('fingerprint_layer').output
                )
                st.session_state.training_history = history.history
                
                progress_bar.progress(1.0)
                status_text.text("✅ Training complete!")
                
                # Show results
                st.markdown("### 📈 Training Results")
                fig = create_training_history(history.history)
                st.plotly_chart(fig, use_container_width=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Final Accuracy", f"{history.history['accuracy'][-1]*100:.2f}%")
                with col2:
                    if 'val_accuracy' in history.history:
                        st.metric("Validation Accuracy", f"{history.history['val_accuracy'][-1]*100:.2f}%")
    
    with tab2:
        st.markdown("""
        <div class='cyber-card'>
            <p>Load a pre-trained model file (.h5 or SavedModel format)</p>
        </div>
        """, unsafe_allow_html=True)
        
        model_file = st.file_uploader("Upload Model File", type=['h5'])
        
        if model_file and st.button("📥 Load Model"):
            temp_path = f"temp_model.h5"
            with open(temp_path, 'wb') as f:
                f.write(model_file.getbuffer())
            
            try:
                model = tf.keras.models.load_model(temp_path)
                st.session_state.model = model
                st.session_state.fingerprint_model = tf.keras.Model(
                    inputs=model.input,
                    outputs=model.get_layer('fingerprint_layer').output
                )
                st.success("✅ Model loaded successfully!")
                os.remove(temp_path)
            except Exception as e:
                st.error(f"❌ Error loading model: {e}")


# Authentication Page
elif page == "🔐 Authentication":
    st.markdown("## 🔐 Authentication Portal")
    
    if not st.session_state.fingerprint_model:
        st.warning("⚠️ Please train or load a model first!")
    else:
        tab1, tab2, tab3 = st.tabs(["👤 Enroll User", "🔓 Authenticate", "📊 Evaluate System"])
        
        with tab1:
            st.markdown("""
            <div class='cyber-card'>
                <h4>User Enrollment</h4>
                <p>Upload EEG recording to create a unique brainwave template for the user.</p>
            </div>
            """, unsafe_allow_html=True)
            
            user_id = st.text_input("User ID", placeholder="Enter unique user identifier")
            enroll_file = st.file_uploader("Upload Enrollment EDF", type=['edf'], key="enroll")
            
            if enroll_file and user_id and st.button("📝 Enroll User", use_container_width=True):
                temp_path = f"temp_enroll.edf"
                with open(temp_path, 'wb') as f:
                    f.write(enroll_file.getbuffer())
                
                with st.spinner("🔄 Processing enrollment..."):
                    data, error = load_edf_file(temp_path, st.session_state.config)
                    os.remove(temp_path)
                
                if error:
                    st.error(f"❌ Error: {error}")
                else:
                    # Create segments and get embeddings
                    X, _ = create_segments(data, 0, 
                                          st.session_state.config.WINDOW_SIZE,
                                          st.session_state.config.STRIDE)
                    X = np.array(X, dtype=np.float32)
                    
                    embeddings = st.session_state.fingerprint_model.predict(X, verbose=0)
                    template = np.mean(embeddings, axis=0)
                    
                    st.session_state.enrolled_users[user_id] = {
                        'template': template,
                        'num_samples': len(X)
                    }
                    
                    st.success(f"✅ User '{user_id}' enrolled with {len(X)} samples!")
                    
                    # Visualize the signal
                    fig = create_eeg_visualization(data[:500], st.session_state.config.TARGET_CHANNELS)
                    st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown("""
            <div class='cyber-card'>
                <h4>User Authentication</h4>
                <p>Verify identity by comparing new EEG recording against stored template.</p>
            </div>
            """, unsafe_allow_html=True)
            
            if not st.session_state.enrolled_users:
                st.info("📋 No users enrolled yet. Please enroll a user first.")
            else:
                selected_user = st.selectbox(
                    "Select User to Authenticate",
                    list(st.session_state.enrolled_users.keys())
                )
                
                threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.7, 0.01)
                auth_file = st.file_uploader("Upload Authentication EDF", type=['edf'], key="auth")
                
                if auth_file and st.button("🔓 Authenticate", use_container_width=True):
                    temp_path = f"temp_auth.edf"
                    with open(temp_path, 'wb') as f:
                        f.write(auth_file.getbuffer())
                    
                    with st.spinner("🔄 Verifying identity..."):
                        data, error = load_edf_file(temp_path, st.session_state.config)
                        os.remove(temp_path)
                    
                    if error:
                        st.error(f"❌ Error: {error}")
                    else:
                        X, _ = create_segments(data, 0,
                                              st.session_state.config.WINDOW_SIZE,
                                              st.session_state.config.STRIDE)
                        X = np.array(X, dtype=np.float32)
                        
                        embeddings = st.session_state.fingerprint_model.predict(X, verbose=0)
                        probe_template = np.mean(embeddings, axis=0)
                        
                        stored_template = st.session_state.enrolled_users[selected_user]['template']
                        distance = cosine(stored_template, probe_template)
                        similarity = 1 - distance
                        
                        # Show result with animation
                        time.sleep(0.5)
                        
                        col1, col2, col3 = st.columns([1, 2, 1])
                        
                        with col2:
                            if similarity >= threshold:
                                st.markdown(f"""
                                <div style='text-align: center; padding: 40px; 
                                            background: linear-gradient(135deg, #0a2e0a 0%, #1a4a1a 100%);
                                            border: 2px solid #00ff00; border-radius: 20px;'>
                                    <h1 style='color: #00ff00; font-size: 3rem;'>✓</h1>
                                    <h2 style='color: #00ff00;'>ACCESS GRANTED</h2>
                                    <p style='color: #00ff00;'>Identity Verified: {selected_user}</p>
                                    <p style='color: #88ff88;'>Similarity: {similarity*100:.1f}%</p>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown(f"""
                                <div style='text-align: center; padding: 40px;
                                            background: linear-gradient(135deg, #2e0a0a 0%, #4a1a1a 100%);
                                            border: 2px solid #ff0000; border-radius: 20px;'>
                                    <h1 style='color: #ff0000; font-size: 3rem;'>✗</h1>
                                    <h2 style='color: #ff0000;'>ACCESS DENIED</h2>
                                    <p style='color: #ff0000;'>Identity Not Verified</p>
                                    <p style='color: #ff8888;'>Similarity: {similarity*100:.1f}%</p>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        # Similarity gauge
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=similarity * 100,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "Similarity Score", 'font': {'color': '#00f5ff'}},
                            gauge={
                                'axis': {'range': [0, 100], 'tickcolor': '#b8b8d1'},
                                'bar': {'color': '#00f5ff'},
                                'bgcolor': '#1a1a2e',
                                'bordercolor': '#2d2d44',
                                'steps': [
                                    {'range': [0, threshold*100], 'color': 'rgba(255, 107, 107, 0.2)'},
                                    {'range': [threshold*100, 100], 'color': 'rgba(0, 255, 0, 0.2)'}
                                ],
                                'threshold': {
                                    'line': {'color': '#7b2cbf', 'width': 4},
                                    'thickness': 0.75,
                                    'value': threshold * 100
                                }
                            }
                        ))
                        
                        fig.update_layout(
                            paper_bgcolor='rgba(26, 26, 46, 0.8)',
                            font={'color': '#b8b8d1'}
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.markdown("""
            <div class='cyber-card'>
                <h4>System Evaluation</h4>
                <p>Run comprehensive evaluation on test dataset to measure system performance.</p>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                test_start = st.number_input("Test Subjects Start", 1, 109, 90)
            with col2:
                test_end = st.number_input("Test Subjects End", 2, 109, 108)
            
            if st.button("📊 Run Evaluation", use_container_width=True):
                st.session_state.config.TEST_SUBJECTS = range(test_start, test_end + 1)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def update_progress(current, total, subject_id):
                    progress = current / total
                    progress_bar.progress(progress)
                    status_text.text(f"Loading Subject S{subject_id:03d}... ({current}/{total})")
                
                with st.spinner("📥 Loading test data..."):
                    X_test, y_test, loaded = load_data_for_subjects(
                        st.session_state.config.TEST_SUBJECTS,
                        st.session_state.config,
                        update_progress
                    )
                
                if len(X_test) == 0:
                    st.error("❌ No test data loaded. Check dataset path.")
                else:
                    st.success(f"✅ Loaded {len(X_test)} samples from {loaded} subjects")
                    
                    X_test = X_test.astype(np.float32)
                    y_test = y_test.astype(np.int32)
                    
                    status_text.text("🔬 Evaluating authentication performance...")
                    
                    results = evaluate_authentication(
                        st.session_state.fingerprint_model,
                        X_test, y_test
                    )
                    
                    progress_bar.progress(1.0)
                    status_text.text("✅ Evaluation complete!")
                    
                    # Display metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("AUC Score", f"{results['roc_auc']:.4f}")
                    with col2:
                        st.metric("EER", f"{results['eer']*100:.2f}%")
                    with col3:
                        st.metric("Optimal Threshold", f"{results['threshold']:.4f}")
                    
                    # ROC Curve
                    st.markdown("### 📈 ROC Curve")
                    fig_roc = create_roc_curve(results)
                    st.plotly_chart(fig_roc, use_container_width=True)
                    
                    # Score Distribution
                    st.markdown("### 📊 Score Distribution")
                    fig_dist = create_score_distribution(
                        results['gen_scores'],
                        results['imp_scores']
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)


# Settings Page
elif page == "⚙️ Settings":
    st.markdown("## ⚙️ System Settings")
    
    st.markdown("""
    <div class='cyber-card'>
        <h4>EEG Configuration</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Signal Processing")
        
        new_channels = st.multiselect(
            "Target Channels",
            ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
             'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 'Oz'],
            default=st.session_state.config.TARGET_CHANNELS
        )
        
        new_window = st.slider(
            "Window Size (samples)",
            80, 320,
            st.session_state.config.WINDOW_SIZE
        )
        
        new_stride = st.slider(
            "Stride (samples)",
            1, 32,
            st.session_state.config.STRIDE
        )
        
        new_sample_rate = st.selectbox(
            "Sample Rate (Hz)",
            [128, 160, 256, 512],
            index=[128, 160, 256, 512].index(st.session_state.config.SAMPLE_RATE)
        )
    
    with col2:
        st.markdown("#### Training Parameters")
        
        new_epochs = st.slider(
            "Default Epochs",
            1, 100,
            st.session_state.config.EPOCHS
        )
        
        new_batch = st.select_slider(
            "Default Batch Size",
            [16, 32, 64, 128, 256],
            value=st.session_state.config.BATCH_SIZE
        )
        
        new_path = st.text_input(
            "Dataset Path",
            value=st.session_state.config.DATASET_PATH
        )
    
    if st.button("💾 Save Settings", use_container_width=True):
        st.session_state.config.TARGET_CHANNELS = new_channels
        st.session_state.config.WINDOW_SIZE = new_window
        st.session_state.config.STRIDE = new_stride
        st.session_state.config.SAMPLE_RATE = new_sample_rate
        st.session_state.config.EPOCHS = new_epochs
        st.session_state.config.BATCH_SIZE = new_batch
        st.session_state.config.DATASET_PATH = new_path
        
        st.success("✅ Settings saved successfully!")
    
    st.markdown("---")
    
    st.markdown("""
    <div class='cyber-card'>
        <h4>Model Management</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.session_state.model and st.button("💾 Save Model", use_container_width=True):
            st.session_state.model.save("eeg_auth_model.h5")
            st.success("✅ Model saved as 'eeg_auth_model.h5'")
    
    with col2:
        if st.button("🗑️ Clear All Data", use_container_width=True):
            st.session_state.model = None
            st.session_state.fingerprint_model = None
            st.session_state.enrolled_users = {}
            st.session_state.training_history = None
            st.success("✅ All data cleared!")
            st.rerun()
    
    # System info
    st.markdown("---")
    st.markdown("### 📋 System Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"**TensorFlow:** {tf.__version__}")
    with col2:
        st.info(f"**NumPy:** {np.__version__}")
    with col3:
        st.info(f"**MNE:** {mne.__version__}")


# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px; color: #666;'>
    <p>🧠 NeuroAuth - EEG Authentication System | Built with Streamlit & TensorFlow</p>
    <p style='font-size: 0.8rem;'>Secure • Fast • Accurate</p>
</div>
""", unsafe_allow_html=True)

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false" # Fix for transformers/tokenizers

import matplotlib
matplotlib.use('Agg') # Fix for Matplotlib threading crash

import streamlit as st
import matplotlib.pyplot as plt
# ... rest of your code

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st


# --- 1. Load Resources (Cached for Performance) ---

@st.cache_resource
def load_imdb_model():
    """Loads the pre-trained Keras model."""
    try:
        # Ensure 'simple_rnn_imdb.h5' is in the same directory
        model = load_model('simple_rnn_imdb.h5')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_word_indices():
    """Loads the IMDB word index and creates the reverse index."""
    try:
        word_index = imdb.get_word_index()
        reverse_word_index = {value: key for key, value in word_index.items()}
        return word_index, reverse_word_index
    except Exception as e:
        st.error(f"Error loading word index: {e}")
        return None, None

# Load resources
model = load_imdb_model()
word_index, reverse_word_index = load_word_indices()


# --- 2. Helper Functions ---

def decode_review(encoded_review):
    """
    Decodes a list of integers back into a text review.
    Note: The indices are offset by 3 because 0, 1, and 2 are reserved
    indices for 'padding', 'start of sequence', and 'unknown'.
    """
    if reverse_word_index is None:
        return ""
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

def preprocess_text(text):
    """
    Preprocesses raw user input text to match the model's expected input format.
    1. Converts to lowercase.
    2. Splits into words.
    3. Maps words to integers using the IMDB word_index (handling unknown words).
    4. Pads the sequence to a fixed length of 500.
    """
    if word_index is None:
        return None
    
    words = text.lower().split()
    # 2 is the index for unknown words in this specific mapping logic
    # +3 handles the reserved indices offset
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    
    # Pad sequences to ensure consistent input length for the RNN
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review


# --- 3. Streamlit UI Layout ---

st.set_page_config(page_title="IMDB Sentiment Analysis", page_icon="🎬")

st.title('🎬 IMDB Movie Review Sentiment Analysis')
st.markdown("""
This app uses a **Simple RNN** (Recurrent Neural Network) trained on the IMDB dataset 
to classify movie reviews as either **Positive** or **Negative**.
""")

st.write('---')
st.subheader('Enter a Movie Review')

# Text Area for User Input
user_input = st.text_area(
    'Type or paste a review here...', 
    height=150,
    placeholder="e.g., This movie was absolutely fantastic! The acting was great and the plot kept me hooked."
)

# Classify Button
if st.button('Classify Review', type='primary'):
    if not user_input.strip():
        st.warning('Please enter a valid movie review text.')
    elif model is None or word_index is None:
        st.error("Model or resources could not be loaded. Please check files.")
    else:
        with st.spinner('Analyzing sentiment...'):
            # Preprocess the input
            preprocessed_input = preprocess_text(user_input)
            
            # Make Prediction
            prediction = model.predict(preprocessed_input)
            
            # Since the output layer is sigmoid, prediction is a probability between 0 and 1
            score = prediction[0][0]
            sentiment = 'Positive' if score > 0.5 else 'Negative'
            
            # Display Result
            st.write('---')
            st.subheader('Results')
            
            col1, col2 = st.columns(2)
            
            with col1:
                if sentiment == 'Positive':
                    st.success(f"**Sentiment:** {sentiment} 😃")
                else:
                    st.error(f"**Sentiment:** {sentiment} 😞")
            
            with col2:
                st.info(f"**Confidence Score:** {score:.4f}")
            
            # Interpretation Guide
            st.caption(f"*Scores close to 1.0 indicate high positivity. Scores close to 0.0 indicate high negativity.*")

# Optional: Add a footer or sidebar info
st.sidebar.title("About")
st.sidebar.info("This model is built using TensorFlow/Keras and deployed with Streamlit.")
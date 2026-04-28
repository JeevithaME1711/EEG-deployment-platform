import gradio as gr
import tensorflow as tf
import numpy as np
import shutil
import os

def process_and_predict(model_file, eeg_data_file):
    if model_file is None or eeg_data_file is None:
        return "Please upload both the Model and the EEG Data."

    # 1. Load the uploaded model dynamically
    try:
        # TRICK: Keras 3 is strict about file extensions. 
        # We copy the uploaded .pkl file and save it temporarily as a .keras file.
        temp_model_path = "temp_uploaded_model.keras"
        shutil.copy(model_file.name, temp_model_path)
        
        # Now we load the copied file, which has the correct extension
        model = tf.keras.models.load_model(temp_model_path)
        
    except Exception as e:
        return f"Error loading model. Details: {str(e)}"

    # 2. Load the EEG Data
    try:
        # Assuming the user uploads a CSV of their EEG readings
        data = np.genfromtxt(eeg_data_file.name, delimiter=',')
        
        # Your model likely expects a specific 3D shape like (Batch, 1, 72). 
        # We reshape it safely to avoid crashing.
        data = data.reshape(-1, 1, 865509) 
        
        # 3. Make Prediction
        predictions = model.predict(data)
        
        # Format the output for the user
        return f"✅ Model loaded successfully!\n\nPredicted User IDs (Raw Array):\n{predictions.tolist()}"
        
    except Exception as e:
        return f"Error processing EEG data. Details: {str(e)}"

# Build the Frontend User Interface
with gr.Blocks() as interface:
    gr.Markdown("# 🧠 Universal EEG User Identification Platform")
    gr.Markdown("Upload any trained EEG model and raw EEG data (.csv) to get user identification predictions. This platform automatically generates an API for developers.")
    
    with gr.Row():
        model_input = gr.File(label="1. Upload Trained Model (.pkl / .h5 / .keras)")
        data_input = gr.File(label="2. Upload EEG Data (.csv)")
    
    predict_btn = gr.Button("Run Prediction", variant="primary")
    output_text = gr.Textbox(label="Prediction Result", lines=6)
    
    predict_btn.click(fn=process_and_predict, inputs=[model_input, data_input], outputs=output_text)

# Launch the app
if __name__ == "__main__":
    interface.launch(theme=gr.themes.Soft())
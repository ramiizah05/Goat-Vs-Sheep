from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2 
import os

app = Flask(__name__, template_folder="templates")

# Load model
model = tf.keras.models.load_model("goat_sheep_model.keras")

@app.route("/", methods=['GET','POST'])
def index():
    if request.method == 'GET':
        return render_template("index.html")
    
    elif request.method == 'POST':
        # Check if image file exists
        if 'image' not in request.files:
            return "No images uploaded"
        
        file = request.files['image']
        if file.filename == '':
            return "No file selected"
        
        # Save uploaded file temporarily
        temp_path = "temp_upload.jpg"
        file.save(temp_path)
        
        try:
            # Read and preprocess image
            test_img = cv2.imread(temp_path)
            
            # Convert BGR to RGB (OpenCV uses BGR, model expects RGB)
            test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
            
            # FIXED: Resize to 224x224 (not 255x255)
            test_img = cv2.resize(test_img, (224, 224))
            
            # Normalize and add batch dimension
            test_img = np.expand_dims(test_img / 255.0, 0)
            
            # Make prediction
            raw_pred = model.predict(test_img, verbose=0)
            
            # FIXED: Correct logic (goat=0, sheep=1)
            prediction_value = raw_pred[0][0]
            
            if prediction_value < 0.5:
                result = "Goat"
                confidence = (1 - prediction_value) * 100
            else:
                result = "Sheep"
                confidence = prediction_value * 100
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            return render_template("result.html", 
                                 result=result, 
                                 confidence=f"{confidence:.1f}%")
        
        except Exception as e:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return f"Error processing image: {str(e)}"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5555, debug=True)
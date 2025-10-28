
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Initialize the summarization model (this might take a moment on first run)
logger.info("Loading summarization model...")
try:
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    logger.info("Model loaded successfully!")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    summarizer = None

@app.route('/')
def home():
    return jsonify({
        "message": "Text Summarizer API is running!",
        "endpoints": {
            "/summarize": "POST - Summarize text",
            "/health": "GET - Check API health"
        }
    })

@app.route('/health')
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": summarizer is not None
    })

@app.route('/summarize', methods=['POST'])
def summarize():
    try:
        # Get the text from request
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "No text provided"}), 400
        
        text = data['text']
        
        # Validate text length
        if len(text.strip()) < 50:
            return jsonify({"error": "Text too short. Please provide at least 50 characters."}), 400
        
        if len(text) > 10000:
            return jsonify({"error": "Text too long. Please provide less than 10,000 characters."}), 400
        
        # Check if model is loaded
        if summarizer is None:
            return jsonify({"error": "Model not loaded. Please restart the server."}), 500
        
        # Get summary length preference
        max_length = data.get('max_length', 150)
        min_length = data.get('min_length', 50)
        
        logger.info(f"Summarizing text of length: {len(text)}")
        
        # Generate summary
        summary = summarizer(
            text, 
            max_length=max_length, 
            min_length=min_length, 
            do_sample=False
        )
        
        result = {
            "original_length": len(text),
            "summary": summary[0]['summary_text'],
            "summary_length": len(summary[0]['summary_text']),
            "compression_ratio": f"{(len(summary[0]['summary_text']) / len(text) * 100):.1f}%"
        }
        
        logger.info("Summary generated successfully")
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error during summarization: {str(e)}")
        return jsonify({"error": f"Summarization failed: {str(e)}"}), 500

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Text Summarizer API Server")
    print("="*50)
    print("Server running on: http://localhost:5000")
    print("Frontend should connect to: http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

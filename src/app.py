from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
import io, os
from caption import run_learned_captioner, run_fallback, MODEL_PATH
app = Flask(__name__, static_folder="demo_ui", template_folder="demo_ui")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/caption', methods=['POST'])
def caption_api():
    if 'file' not in request.files:
        return jsonify({"error":"no file"}), 400
    f = request.files['file']
    img = Image.open(io.BytesIO(f.read())).convert('RGB')
    # try learned model first
    try:
        if os.path.exists(MODEL_PATH):
            c = run_learned_captioner(img, device='cpu', checkpoint_path=str(MODEL_PATH))
            return jsonify({"caption":c})
    except Exception as e:
        app.logger.warning("learned model failed: %s", e)

    # fallback
    caption, meta = run_fallback(img, device='cpu')
    return jsonify({"caption":caption, "meta": meta})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)


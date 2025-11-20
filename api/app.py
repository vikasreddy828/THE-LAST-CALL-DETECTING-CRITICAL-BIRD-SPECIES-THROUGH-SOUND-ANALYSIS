# api/app.py
import os
import re
import sys
import uuid
import json
import shutil
import pathlib
import tempfile
import subprocess
from flask import Flask, request, jsonify, send_from_directory, abort
from flask_cors import CORS

# PROJECT ROOT: birddddddd/
ROOT = pathlib.Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT / "uploads"
CHECKPOINT = ROOT / "checkpoints" / "best.pth"
STATIC_DIR = ROOT / "static"

UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
CORS(app)  # allow requests from your React/dev server or the browser

# regex to parse lines like:
#   Barn_Owl                       prob: 0.3243
PROB_LINE = re.compile(r'^\s*(?P<label>.+?)\s+prob:\s*(?P<prob>[0-9]*\.?[0-9]+)\s*$')

def call_predict(python_exe, audio_path, checkpoint_path, topk=8):
    """
    Calls: python -m src.predict --audio <audio_path> --checkpoint <checkpoint> --topk <topk>
    Returns: (stdout, stderr, returncode)
    """
    cmd = [
        python_exe, "-m", "src.predict",
        "--audio", str(audio_path),
        "--checkpoint", str(checkpoint_path),
        "--topk", str(topk)
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.stdout, proc.stderr, proc.returncode

def parse_predict_stdout(stdout):
    """
    Parse the textual output from src.predict to extract ordered predictions.
    Returns list of (label, prob) in order.
    """
    preds = []
    for line in stdout.splitlines():
        m = PROB_LINE.match(line)
        if m:
            label = m.group("label").strip()
            prob = float(m.group("prob"))
            preds.append((label, prob))
    return preds

@app.route("/api/predict", methods=["POST"])
def api_predict():
    # single file under form field "audio"
    if "audio" not in request.files:
        return jsonify({"error": "no audio file sent (field name 'audio')"}), 400
    f = request.files["audio"]
    if f.filename == "":
        return jsonify({"error": "empty filename"}), 400

    # save to uploads with a uuid name (keep extension)
    original = pathlib.Path(f.filename).name
    ext = original.split(".")[-1] if "." in original else "wav"
    fname = f"{uuid.uuid4().hex}.{ext}"
    dest = UPLOAD_DIR / fname
    f.save(dest)

    # call the predict script using the same python executable that runs Flask (so venv is used)
    python_exe = sys.executable

    # ensure checkpoint exists
    if not CHECKPOINT.exists():
        return jsonify({"error": f"checkpoint not found: {CHECKPOINT}"}), 500

    stdout, stderr, rc = call_predict(python_exe, dest, CHECKPOINT, topk=8)
    if rc != 0:
        # Do not return raw stdout/stderr to the client; return a generic error message.
        return jsonify({"error": "prediction failed"}), 500

    preds = parse_predict_stdout(stdout)
    if not preds:
        # No predictions parsed — return generic error without raw stdout.
        return jsonify({"error":"no predictions parsed"}), 500

    top_label, top_prob = preds[0]
    response = {
        "top": {"label": top_label, "prob": top_prob},
        "predictions": [{"label": p, "prob": pr} for p, pr in preds]
    }

    # optional: remove file after use (comment out if you want to keep uploads)
    try:
        dest.unlink()
    except Exception:
        pass

    return jsonify(response)

@app.route("/uploads/<path:fn>", methods=["GET"])
def serve_upload(fn):
    # for debugging only: serve files from uploads
    return send_from_directory(str(UPLOAD_DIR), fn)

#
# Static UI serving
#
def safe_send_static(filename):
    """
    Serve a file from STATIC_DIR only if it exists inside that directory.
    Prevent path-traversal by resolving paths and checking containment.
    """
    candidate = (STATIC_DIR / filename).resolve()
    try:
        static_resolved = STATIC_DIR.resolve()
    except Exception:
        return None
    # ensure candidate is inside the static directory
    if not str(candidate).startswith(str(static_resolved)):
        return None
    if not candidate.exists() or not candidate.is_file():
        return None
    # compute the relative path to pass to send_from_directory
    rel = candidate.relative_to(static_resolved)
    return send_from_directory(str(static_resolved), str(rel))

@app.route("/", methods=["GET"])
def index():
    # serve index.html from static/
    resp = safe_send_static("index.html")
    if resp is None:
        return ("index.html not found. Create static/index.html in the project root."), 404
    return resp

@app.route("/static/<path:fn>", methods=["GET"])
def static_assets(fn):
    # serve other static files (css, js). For dev only.
    resp = safe_send_static(fn)
    if resp is None:
        abort(404)
    return resp


@app.route('/api_static/<path:fn>', methods=['GET'])
def api_static_assets(fn):
    """
    Serve files from the `api/static` folder for development convenience.
    This avoids duplicating binary assets like `bird.jpeg` between folders.
    """
    api_static_dir = (ROOT / 'api' / 'static')
    candidate = (api_static_dir / fn).resolve()
    try:
        api_static_resolved = api_static_dir.resolve()
    except Exception:
        abort(404)
    # Prevent path traversal
    if not str(candidate).startswith(str(api_static_resolved)):
        abort(404)
    if not candidate.exists() or not candidate.is_file():
        abort(404)
    rel = candidate.relative_to(api_static_resolved)
    return send_from_directory(str(api_static_resolved), str(rel))

if __name__ == "__main__":
    # Run dev server on port 8000
    # Note: this is a development server. Use a proper WSGI server in production.
    app.run(host="0.0.0.0", port=8000, debug=True)

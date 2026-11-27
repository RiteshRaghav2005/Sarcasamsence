"""PART 4 - Web server (Flask). Run:  python app.py   then open http://127.0.0.1:5000"""
import os, sys, threading, webbrowser
from flask import Flask, jsonify, request, send_from_directory

from engine import store
from engine.pipeline import SarcasmEngine

ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(ROOT, "static"), static_url_path="/static")

store.init()
engine = SarcasmEngine()
engine.load_or_train()
_lock = threading.Lock()


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/status")
def status():
    return jsonify(engine.status())


@app.post("/api/analyze")
def analyze():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "Please enter some text."}), 400
    if len(text) > 1500:
        return jsonify({"error": "Text too long (max 1500 characters)."}), 400
    res = engine.analyze(text, explain=True)
    res["id"] = store.add_history(text, res["verdict"], res["score"], res["emotion"]["top"])
    return jsonify(res)


@app.post("/api/batch")
def batch():
    texts = (request.get_json(silent=True) or {}).get("texts", [])
    texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()][:500]
    if not texts:
        return jsonify({"error": "No text found."}), 400
    out = []
    for t in texts:
        r = engine.analyze(t[:1500], explain=False)
        out.append({"text": t, "verdict": r["verdict"], "score": r["score"],
                    "emotion": r["emotion"]["top"], "confidence": r["confidence"]})
    return jsonify({"results": out})


@app.post("/api/feedback")
def feedback():
    d = request.get_json(silent=True) or {}
    text, label = (d.get("text") or "").strip(), d.get("label")
    if not text or label not in (0, 1):
        return jsonify({"error": "text and label (0/1) required"}), 400
    store.add_feedback(text, label)
    return jsonify({"ok": True, "pending": store.feedback_count()})


@app.post("/api/retrain")
def retrain():
    with _lock:
        ev = engine.train()
    return jsonify({"ok": True, "eval": ev})


@app.get("/api/history")
def history():
    return jsonify({"rows": store.history(100)})


@app.post("/api/history/clear")
def history_clear():
    store.clear_history()
    return jsonify({"ok": True})


@app.get("/api/eval")
def evaluation():
    return jsonify(engine.bundle["eval"])


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    url = f"http://127.0.0.1:{port}"
    print(f"\n  SarcasmSense AI is running (offline)  ->  {url}\n")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False)

"""One-command launcher:  python run.py
Trains the models if they are missing or incompatible with your scikit-learn version, then starts
the app and opens it in your browser. Needs only: pip install pandas scikit-learn joblib"""
import subprocess
import sys
import webbrowser
from http.server import HTTPServer
from pathlib import Path

HERE = Path(__file__).parent


def ensure_models():
    try:
        import core
        if len(core.BUNDLES) == 2:
            return
    except Exception as e:
        print("Saved models could not be loaded (" + type(e).__name__ + "), retraining...")
    print("Training models (takes a minute)...")
    subprocess.check_call([sys.executable, "train.py"], cwd=HERE)


if __name__ == "__main__":
    import os
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    ensure_models()
    sys.modules.pop("core", None)  # reload with fresh models
    import simple_server
    for port in range(8000, 8011):
        try:
            server = HTTPServer(("127.0.0.1", port), simple_server.H)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port between 8000 and 8010.")
    url = f"http://127.0.0.1:{port}"
    print(f"\nLifeCheck is running at {url}  (press Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")

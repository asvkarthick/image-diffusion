"""DiffuseEdit v1.0.1 - makes sure the scripts run with the tested packages."""
import os
import sys
from importlib.metadata import PackageNotFoundError, version

# transformers would otherwise import TensorFlow / Flax if the system has them
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

WANTED = {"torch": "2.8.0", "diffusers": "0.35.2", "transformers": "4.57.1", "peft": "0.17.1",
          "onnx": "1.19.1", "onnxruntime": "1.27.0" if sys.version_info >= (3, 11) else "1.23.2"}


def check():
    wrong = []
    for name, want in WANTED.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            have = "not installed"
        if have.split("+")[0] != want:  # "2.8.0+cu128" counts as 2.8.0
            wrong.append(f"  {name:13} found: {have:16} needed: {want}")
    if wrong:
        sys.exit("Wrong Python environment: " + sys.executable + "\n" + "\n".join(wrong) + """

Fix it in the tools folder:
  python3 -m venv venv
  source venv/bin/activate            (Windows: venv\\Scripts\\activate)
  python -m pip install -r requirements.txt
""")

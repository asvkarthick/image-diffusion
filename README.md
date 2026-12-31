# DiffuseEdit 1.0.1

Android app (Kotlin) that edits a photo from a text instruction. A diffusion
model (InstructPix2Pix + LCM-LoRA) runs on the phone; the app has no internet
permission. Made for the Google Pixel 8 (Android 10+, arm64).

**Full guide with diagrams: open `docs/DiffuseEdit_Guide.html`.**

The model weights (about 1.4 GB) are not in this zip. You create them once.

## Steps

Needs: Python 3.10-3.13, about 16 GB RAM, 20 GB disk, Android Studio, USB cable.

1. Make the model (downloads from Hugging Face)

       cd tools
       python3 -m venv venv
       source venv/bin/activate        # Windows: venv\Scripts\activate
       pip install -r requirements.txt
       which python                    # must end in tools/venv/bin/python
       python export_model.py --out model_out

2. Try it on the PC

       python preview_on_pc.py --model model_out --image photo.jpg --prompt "make it snowy"

3. Turn on USB debugging on the phone, then build and install

       cd ../android
       ./gradlew installDebug          # or open this folder in Android Studio, press Run

4. Copy the model

       adb push ../tools/model_out/diffuse-edit-model-lcm-v1.0.1.zip /sdcard/Download/

5. In the app: **Import model zip**, choose the file. Then pick a photo, type an
   instruction, tap **Generate**. Works in airplane mode.

## Folders

    android/          Android Studio project
    tools/            model export, compression, PC preview
    docs/             HTML guide and SVG diagrams

## Not tested yet

The Gradle build, the screen, the speed and the picture quality on a real
Pixel 8. See "What was tested" in the guide.

## Changes

- 1.0.1 (2026-12-30): fixed installation on Python 3.10; the scripts now stop
  with clear instructions when they run outside the virtual environment
- 1.0.0 (2026-12-30): first version

# Deepfake Detector

**A deepfake detection comparison tool.** Runs **offline**: upload a **primary** image and an optional **comparison** image. Each file gets **seven** pixel-level cues—including an **FFT high-frequency share** alongside JPEG mismatch, edges/texture, lightness jitter, Laplacian sharpness, noise residual, and 8×8 block spread—plus EXIF adjustment and **ELA-style** JPEG-resave previews. Outputs side-by-side tables, cue chart, largest-gap hint (two images). For exploration and comparison, **not** a validated fake/real classifier. Large files are scaled internally (max 1024 px on the long edge).

## Run

```bash
cd ~/Desktop/lgst2420-finalproject
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|------|---------|
| `app.py` | UI + logic |
| `requirements.txt` | Dependencies |

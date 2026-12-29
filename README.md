# AI Image Lab (DCGAN + CNN detector)

Real-vs-generated image detection and DCGAN image generation on CIFAR-10, with a Streamlit UI.

## Files
- `models.py`: generator, discriminator, detector
- `train.py`: download data, train DCGAN, build balanced splits, train and evaluate CNN
- `app.py`: Streamlit app (inference and results)

## Train on Google Colab (T4 GPU)
Upload `models.py` and `train.py`, run `!python train.py`, then
`!zip -r results.zip checkpoints/generator.pt checkpoints/detector.pt outputs` and download it.
Unzip it into this folder. Colab deletes files when the session ends.

## Run locally (Python 3.10)
    python -m venv .venv
    .venv\Scripts\activate        (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python train.py               (slow without a GPU)
    streamlit run app.py

## Data split
DCGAN: 50,000 CIFAR-10 training images. Detector: the 10,000 test images split 7000/1500/1500,
each with an equal number of separately generated fakes. All fakes come from one generator.

## GitHub
    git init
    git add .
    git commit -m "AI Image Lab"
    git branch -M main
    git remote add origin https://github.com/YOUR_NAME/ai-image-lab.git
    git push -u origin main

## Deploy
On share.streamlit.io choose the repo and `app.py`. Commit `checkpoints/generator.pt`,
`checkpoints/detector.pt` and `outputs/`; the cloud does not train or create them.
If a file is too large for GitHub, use Git LFS or a release download.
Free hosting has limited CPU and memory, so train on Colab, not on the server.

## Limitations and future work
Not a universal AI detector. Future: more generators, larger images, more data.

## Screenshots
Add screenshots of each page here.

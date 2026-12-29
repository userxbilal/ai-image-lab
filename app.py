import io, json, os, zipfile
import pandas as pd, plotly.express as px, streamlit as st, torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from models import Z, generator, detector

st.set_page_config(page_title="AI Image Lab", layout="wide")

@st.cache_resource
def load(name):  # None if the model has not been trained yet
    path = f"checkpoints/{name}.pt"
    if not os.path.exists(path):
        return None
    model = generator() if name == "generator" else detector()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()

def missing():
    st.warning("Model not found. Run `python train.py`, then put the files in checkpoints/.")

def png(img):
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()

st.title("AI Image Lab")
st.caption("Detect AI-generated images. Create new images with deep learning.")
page = st.sidebar.radio("Go to", ["Home", "AI image detector", "DCGAN generator",
                                  "Model performance", "About"])

if page == "Home":
    a, b = st.columns(2)
    a.subheader("Image detector"); a.write("Ready" if load("detector") else "Not trained")
    b.subheader("Image generator"); b.write("Ready" if load("generator") else "Not trained")
    st.write("Dataset: CIFAR-10 (32×32 colour images, 10 classes). Use the sidebar to start.")

elif page == "AI image detector":
    model = load("detector")
    st.info("Trained only on CIFAR-10 real images vs this project’s DCGAN images. "
            "It is not a universal AI detector, and confidence is not proof of authenticity.")
    if model is None:
        missing(); st.stop()
    st.session_state.setdefault("key", 0); st.session_state.setdefault("history", [])
    f = st.file_uploader("Upload an image", ["jpg", "jpeg", "png"], key=st.session_state.key)
    if f:
        try:
            if f.size > 5 * 1024 * 1024:
                raise ValueError("File is larger than 5 MB.")
            img = Image.open(f).convert("RGB")
        except Exception as e:
            st.error(f"Could not read this image. {e}"); st.stop()
        st.image(img, width=256)
        if st.button("Analyze image"):
            x = to_tensor(img.resize((32, 32))) * 2 - 1
            with torch.no_grad():
                ai = torch.sigmoid(model(x[None])).item()
            label = "AI-GENERATED" if ai > 0.5 else "REAL IMAGE"
            (st.error if ai > 0.5 else st.success)(f"Prediction: {label} ({max(ai, 1-ai):.1%})")
            st.write(f"Real: {1-ai:.1%}, AI-generated: {ai:.1%}")
            st.write("The CNN compared the 32×32 pixel patterns with what it learned from both classes.")
            st.plotly_chart(px.bar(x=["Real", "AI-generated"], y=[1-ai, ai], range_y=[0, 1]))
            st.session_state.history.append({"file": f.name, "result": label, "ai_probability": ai})
        if st.button("Analyze another image"):
            st.session_state.key += 1; st.rerun()
    if st.session_state.history:
        st.subheader("History"); st.dataframe(pd.DataFrame(st.session_state.history))

elif page == "DCGAN generator":
    model = load("generator")
    if model is None:
        missing(); st.stop()
    n = st.slider("Number of images", 1, 32, 8)
    seed = st.number_input("Random seed", 0, 999999, 42)
    if st.button("Generate images"):
        noise = torch.randn(n, Z, 1, 1, generator=torch.Generator().manual_seed(int(seed)))
        with torch.no_grad():
            st.session_state.images = [to_pil_image((x + 1) / 2) for x in model(noise)]
    if "images" in st.session_state:
        cols, z = st.columns(4), io.BytesIO()
        with zipfile.ZipFile(z, "w") as zf:
            for i, img in enumerate(st.session_state.images):
                zf.writestr(f"image_{i+1}.png", png(img))
                cols[i % 4].image(img, width=160)
                cols[i % 4].download_button("Download", png(img), f"image_{i+1}.png", key=f"d{i}")
        st.download_button("Download all as ZIP", z.getvalue(), "images.zip")

elif page == "Model performance":
    if not os.path.exists("outputs/metrics.json"):
        st.warning("No results yet. Run `python train.py` first."); st.stop()
    m = json.load(open("outputs/metrics.json"))
    for col, (k, v) in zip(st.columns(5), m["test"].items()):
        col.metric(k, f"{v:.3f}")
    st.write("Accuracy: share of correct answers. Precision: how often “AI” calls are right. "
             "Recall: share of AI images found. F1: balance of the two. ROC-AUC: class separation.")
    st.subheader("Training and validation accuracy")
    st.line_chart(pd.DataFrame({"train": m["train_acc"], "validation": m["val_acc"]}))
    for file, title in [("confusion", "Confusion matrix"), ("roc", "ROC curve"),
                        ("gan_loss", "GAN losses (low loss does not mean better images)"),
                        ("samples", "Generated samples")]:
        if os.path.exists(f"outputs/{file}.png"):
            st.subheader(title); st.image(f"outputs/{file}.png", width=500)

else:
    st.markdown("""
**CNN:** a network that finds patterns in images using convolution filters.

**GAN:** a generator makes images from noise while a discriminator tries to catch them.

**DCGAN:** a GAN built from convolution layers. It does not take text prompts.

**Detector:** a separate CNN trained on real (0) and generated (1) images.

**Limitations:** tiny 32×32 images, one dataset, one generator. Photos from other AI tools
or cameras may be classified wrongly.
""")

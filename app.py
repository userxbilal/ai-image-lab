import base64, io, json, os, time, zipfile
import pandas as pd, plotly.express as px, streamlit as st, torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from models import Z, generator, detector

st.set_page_config(page_title="AI Image Lab", layout="wide")

st.markdown("""<style>
.stApp{background:linear-gradient(#221d52 0 390px,#eef0f8 390px)}
header[data-testid="stHeader"]{background:transparent;color:#fff}
.block-container{max-width:1000px;padding-top:3rem}
.hero{color:#fff;margin-bottom:12px}.hero h1{color:#fff;font-size:3rem;padding:0}
.st-key-nav button{width:100%;min-height:72px;border-radius:14px;background:#ffffff1a;color:#fff;border:1px solid #ffffff44}
.st-key-nav button p{font-size:1.05rem;font-weight:700}
.st-key-nav button[kind="primary"]{background:#fff;color:#e8496a;border-color:#fff}
.st-key-panel{background:#fff;border-radius:20px;padding:28px;box-shadow:0 14px 40px #221d5226}
.st-key-go button{width:100%;min-height:50px;font-weight:700;border-radius:12px}
[data-testid="stFileUploader"] section{border:2px dashed #9b96c9;border-radius:14px}
.shot{position:relative;overflow:hidden;border-radius:14px;background:#eef0f8;text-align:center}
.shot img{max-width:100%;max-height:420px}
.shot.on::after{content:"";position:absolute;left:0;right:0;top:-70px;height:70px;
 background:linear-gradient(transparent,#e8496a55);border-bottom:3px solid #e8496a;animation:sweep 1.2s linear infinite}
.shot.on::before{content:"";position:absolute;inset:0;
 background:repeating-linear-gradient(0deg,#e8496a22 0 1px,transparent 1px 18px),
 repeating-linear-gradient(90deg,#e8496a22 0 1px,transparent 1px 18px)}
@keyframes sweep{to{top:100%}}
.ring{width:220px;height:220px;margin:10px auto;border-radius:50%;display:grid;place-items:center}
.ring div{width:180px;height:180px;border-radius:50%;background:#fff;display:flex;flex-direction:column;
 align-items:center;justify-content:center;font-size:2.8rem;font-weight:800}
.ring small{font-size:.9rem;font-weight:400}
.verdict{text-align:center;font-size:1.8rem;font-weight:800}
</style>""", unsafe_allow_html=True)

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

def shot(img, scanning=False):
    data = base64.b64encode(png(img)).decode()
    return f'<div class="shot {"on" if scanning else ""}"><img src="data:image/png;base64,{data}"></div>'

st.markdown('<div class="hero"><h1>AI Image Lab</h1>Make new images with DCGAN, or check one with the detector.</div>',
            unsafe_allow_html=True)
st.session_state.setdefault("page", "Generator")
with st.container(key="nav"):
    for col, name in zip(st.columns(4), ["Generator", "Detector", "Performance", "About"]):
        if col.button(name, key=name, type="primary" if st.session_state.page == name else "secondary"):
            st.session_state.page = name; st.rerun()
page = st.session_state.page

with st.container(key="panel"):
    if page == "Generator":
        model = load("generator")
        if model is None:
            missing(); st.stop()
        left, right = st.columns([2, 3], gap="large")
        with left:
            n = st.slider("Number of images", 1, 16, 12)
            seed = st.number_input("Random seed", 0, 999999, 42)
            with st.container(key="go"):
                clicked = st.button("Generate", type="primary")
        if clicked or "images" not in st.session_state:
            noise = torch.randn(n, Z, 1, 1, generator=torch.Generator().manual_seed(int(seed)))
            with torch.no_grad():
                st.session_state.images = [to_pil_image((x + 1) / 2) for x in model(noise)]
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as zf:
            for i, img in enumerate(st.session_state.images):
                zf.writestr(f"image_{i+1}.png", png(img))
        left.download_button("Download all (ZIP)", z.getvalue(), "images.zip", use_container_width=True)
        with right:
            cols = st.columns(4)
            for i, img in enumerate(st.session_state.images):
                cols[i % 4].image(img, use_container_width=True)
                cols[i % 4].download_button("Save", png(img), f"image_{i+1}.png", key=f"d{i}")

    elif page == "Detector":
        model = load("detector")
        if model is None:
            missing(); st.stop()
        left, right = st.columns(2, gap="large")
        f = left.file_uploader("Upload your image", ["jpg", "jpeg", "png"])
        if not f:
            right.info("Upload an image to see its AI score.")
        else:
            try:
                if f.size > 5 * 1024 * 1024:
                    raise ValueError("File is larger than 5 MB.")
                img = Image.open(f).convert("RGB")
            except Exception as e:
                st.error(f"Could not read this image. {e}"); st.stop()
            view = left.empty()
            if st.session_state.get("scanned") != f.file_id:
                view.markdown(shot(img, True), unsafe_allow_html=True)
                with right, st.spinner("Scanning image..."):
                    time.sleep(2.5)
                st.session_state.scanned = f.file_id
            view.markdown(shot(img), unsafe_allow_html=True)
            x = to_tensor(img.resize((32, 32))) * 2 - 1
            with torch.no_grad():
                ai = torch.sigmoid(model(x[None])).item()
            color, text = ("#d9364f", "Looks AI-generated") if ai > 0.5 else ("#14805e", "Looks real")
            right.markdown(f'''<div class="ring" style="background:conic-gradient({color} {ai*360}deg,#eef0f8 0)">
<div style="color:{color}">{ai:.0%}<small>AI score</small></div></div>
<div class="verdict" style="color:{color}">{text}</div>''', unsafe_allow_html=True)
            right.caption(f"Real {1-ai:.1%}, AI-generated {ai:.1%}")
        st.divider()
        st.caption("An estimate, not proof. The detector only learned CIFAR-10 photos and this project\u2019s "
                   "DCGAN images, so it can be wrong on other pictures and other AI tools.")

    elif page == "Performance":
        if not os.path.exists("outputs/metrics.json"):
            st.warning("No results yet. Run `python train.py` first."); st.stop()
        m = json.load(open("outputs/metrics.json"))
        for col, (k, v) in zip(st.columns(5), m["test"].items()):
            col.metric(k, f"{v:.3f}")
        st.line_chart(pd.DataFrame({"train": m["train_acc"], "validation": m["val_acc"]}))
        cols = st.columns(2)
        for i, name in enumerate(["confusion", "roc", "gan_loss", "samples"]):
            if os.path.exists(f"outputs/{name}.png"):
                cols[i % 2].image(f"outputs/{name}.png", caption=name.replace("_", " "))

    else:
        st.markdown("""
**CNN:** a network that finds patterns in images using convolution filters.

**GAN:** a generator makes images from noise while a discriminator tries to catch them.

**DCGAN:** a GAN built from convolution layers. It does not take text prompts.

**Detector:** a separate CNN trained on real (0) and generated (1) images.

**Limitations:** tiny 32×32 images, one dataset, one generator. Photos from other AI tools
or cameras may be classified wrongly.
""")

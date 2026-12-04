from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18


MODEL_URL = "https://github.com/KanterLabs/rps-classifier/releases/download/v1.0.0/rps_final.pth"
MODEL_PATH = Path(__file__).with_name("rps_final.pth")
MODEL_SHA256 = "ad46afff25e075b89d502c9037fb8794c3438f45dccf84d036fa5d080287186c"
MODEL_BYTES = 44_790_347


@st.cache_resource(show_spinner=False)
def load_model():
    try:
        with MODEL_PATH.open("rb") as source:
            weights = source.read(MODEL_BYTES + 1)
    except FileNotFoundError:
        with urlopen(MODEL_URL, timeout=30) as source:
            weights = source.read(MODEL_BYTES + 1)
    if len(weights) != MODEL_BYTES or sha256(weights).hexdigest() != MODEL_SHA256:
        raise ValueError("Checkpoint checksum mismatch")

    checkpoint = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["classes"])
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["normalization_mean"], checkpoint["normalization_std"]),
    ])
    return model.eval(), classes, checkpoint["image_size"], normalize


def main():
    st.set_page_config(page_title="Rock Paper Scissors")
    st.title("Rock Paper Scissors")
    upload = st.file_uploader("Upload a hand photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=20)
    if upload is None:
        return

    try:
        with Image.open(upload) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        st.error("This image couldn’t be opened. Try another photo.")
        return

    st.image(photo, width=320)
    with st.spinner("Classifying…"):
        try:
            model, classes, size, normalize = load_model()
        except (OSError, ValueError):
            st.error("Couldn’t load the model. Try uploading again.")
            return
        crop = ImageOps.fit(photo, (size, size), Image.Resampling.LANCZOS)
        with torch.inference_mode():
            outputs = model(normalize(crop).unsqueeze(0))
            percentages = torch.softmax(outputs, dim=1).squeeze(0)

    top_index = percentages.argmax().item()
    top_label = classes[top_index]
    top_pct = percentages[top_index].item() * 100

    st.subheader(f"Prediction: {top_label.title()} ({top_pct:.1f}%)")

    for name, pct in sorted(
        zip(classes, percentages.tolist()),
        key=lambda pair: pair[1],
        reverse=True,
    ):
        st.write(f"**{name.title()}**: {pct * 100:.1f}%")
        st.progress(min(max(pct, 0.0), 1.0))

if __name__ == "__main__":
    main()

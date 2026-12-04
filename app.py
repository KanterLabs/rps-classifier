from io import BytesIO

import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from model_artifact import read_weights


@st.cache_resource(show_spinner=False)
def load_model():
    checkpoint = torch.load(BytesIO(read_weights()), map_location="cpu", weights_only=True)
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

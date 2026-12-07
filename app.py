import random
from hashlib import sha256
from io import BytesIO

import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from model_artifact import read_weights

MOVES = ("rock", "paper", "scissors")
# Each key beats its value.
BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}


@st.cache_resource(show_spinner=False)
def load_model():
    # Load the checkpoint once; Streamlit reuses it across reruns.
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


def winner(player, computer):
    """Return 'player', 'computer', or 'tie'."""
    if player == computer:
        return "tie"
    return "player" if BEATS[player] == computer else "computer"


def about_section():
    with st.expander("About this model"):
        st.markdown(
            "**Model:** ResNet-18 pretrained on ImageNet (about 11.2M parameters). The pretrained "
            "backbone is frozen and only a small 3-class output layer was trained.\n\n"
            "**Trained on:** 541 phone photos of our own and volunteers' hands (350 train, 86 validation, "
            "105 test), labeled rock, paper, or scissors by us.\n\n"
            "**Test score:** 81.9% accuracy and 0.818 macro-F1 for this model on 105 held-out "
            "photos. Across 3 random seeds the test accuracy was 83.8% ± 1.6%. "
            "Guessing the most common class scores 37.1%.\n\n"
            "**Known weakness:** It often mistakes paper and rock for scissors (12 of its 20 test "
            "mistakes). It was trained on one collection of photos, so new backgrounds, lighting, "
            "or hands can lower accuracy. Hold your hand close, centered, and fully in frame."
        )


def main():
    st.set_page_config(page_title="Rock Paper Scissors")
    st.title("Rock Paper Scissors")
    st.write("Show your move to the camera or upload a photo. The computer picks a random move.")

    camera_tab, upload_tab = st.tabs(["Take a photo", "Upload a photo"])
    with camera_tab:
        camera = st.camera_input("Show rock, paper, or scissors")
    with upload_tab:
        upload = st.file_uploader(
            "Upload a hand photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=20
        )

    about_section()

    source = camera or upload
    if source is None:
        return

    data = source.getvalue()
    try:
        with Image.open(BytesIO(data)) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        st.error("This image couldn’t be opened. Try another photo.")
        return

    st.image(photo, width=320)
    with st.spinner("Classifying…"):
        try:
            model, classes, size, normalize = load_model()
        except (OSError, ValueError):
            st.error("Couldn’t load the model. Try again.")
            return
        crop = ImageOps.fit(photo, (size, size), Image.Resampling.LANCZOS)
        with torch.inference_mode():
            outputs = model(normalize(crop).unsqueeze(0))
            percentages = torch.softmax(outputs, dim=1).squeeze(0)

    top_index = percentages.argmax().item()
    player_move = classes[top_index].lower()
    top_pct = percentages[top_index].item() * 100

    # Pick the computer's move once per photo so reruns don't change it.
    photo_id = sha256(data).hexdigest()
    if st.session_state.get("photo_id") != photo_id:
        st.session_state["photo_id"] = photo_id
        st.session_state["computer_move"] = random.choice(MOVES)
    computer_move = st.session_state["computer_move"]

    st.subheader(f"You played: {player_move.title()} ({top_pct:.1f}% confident)")
    st.subheader(f"Computer played: {computer_move.title()}")

    result = winner(player_move, computer_move)
    if result == "tie":
        st.info("It’s a tie!")
    elif result == "player":
        st.success(f"You win! {player_move.title()} beats {computer_move}.")
    else:
        st.error(f"Computer wins! {computer_move.title()} beats {player_move}.")
    if top_pct < 60:
        st.caption("The model isn’t very sure about this photo. Try a clearer shot of your hand.")

    st.markdown("**Model confidence**")
    for name, pct in sorted(zip(classes, percentages.tolist()), key=lambda p: p[1], reverse=True):
        st.write(f"**{name.title()}**: {pct * 100:.1f}%")
        st.progress(min(max(pct, 0.0), 1.0))


if __name__ == "__main__":
    main()

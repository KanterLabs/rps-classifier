from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


MODEL_URL = "https://github.com/KanterLabs/rps-classifier/releases/download/v1.0.0/rps_final.pth"
MODEL_PATH = Path(__file__).with_name("rps_final.pth")
MODEL_SHA256 = "ad46afff25e075b89d502c9037fb8794c3438f45dccf84d036fa5d080287186c"
MODEL_BYTES = 44_790_347


def read_weights():
    try:
        with MODEL_PATH.open("rb") as source:
            weights = source.read(MODEL_BYTES + 1)
    except FileNotFoundError:
        with urlopen(MODEL_URL, timeout=30) as source:
            weights = source.read(MODEL_BYTES + 1)
    if len(weights) != MODEL_BYTES or sha256(weights).hexdigest() != MODEL_SHA256:
        raise ValueError("Checkpoint checksum mismatch")
    return weights


if __name__ == "__main__":
    MODEL_PATH.write_bytes(read_weights())

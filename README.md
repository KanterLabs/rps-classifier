# Rock Paper Scissors
Colab Notbook https://colab.research.google.com/drive/1g89J-Vgf8I6DYqmMetd_UyFIwSqes3ju?usp=sharing

Upload a hand photo and the model guesses rock, paper, or scissors.

Run with Python 3.12:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Local runs download the model weights from the GitHub release on the first
prediction. Container builds verify and bundle those same weights.

## Hosted app

Coolify builds [the Compose application](compose.yaml) from pushes to `main`.
The hosted app is available at [rps.shanekanterman.dev](https://rps.shanekanterman.dev/).

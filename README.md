Colab Notbook https://colab.research.google.com/drive/1g89J-Vgf8I6DYqmMetd_UyFIwSqes3ju?usp=sharing

# Rock Paper Scissors Hand-Gesture Classifier

CSC 451 final project by Shane Kanterman, Hailey Fox-Fagundes, and Francis Fahey.

## Problem and intended user
The model predicts rock, paper, or scissors from a photo of a hand. The Streamlit app lets a player take or upload a photo, the computer picks a random move, and the app shows who won along with the model's confidence for each class. It is meant for students and friends who want a quick game against the computer, and as a demo of a small gesture classifier.

## Data
- **Source and collection:** 541 phone photos, one gesture per photo. All three team members took photos of their own hands and of the hands of other volunteers. The prepared dataset is a zip kept in Google Drive and is not in this repo.
- **Labels:** Each photo's label comes from the class folder it was saved in (rock, paper, scissors).
- **Cleaning, with counts:** 541 source photos, 0 excluded. We corrected photo orientation (EXIF), center-cropped to 224 x 224, and ran an exact-duplicate check and a cross-split near-duplicate check. Both flagged zero photos, so nothing was removed.
- **Final class counts:**

| Split | Paper | Rock | Scissors | Total |
|---|---|---|---|---|
| Train | 101 | 129 | 120 | 350 |
| Validation | 18 | 31 | 37 | 86 |
| Test | 32 | 39 | 34 | 105 |
| All | 151 | 199 | 191 | 541 |

- **Split:** Within each gesture, photos are ordered by capture time. Train, validation, and test are successive, later blocks, so the test photos are the newest. The split was made before any training. Limitation: we did not split by person or session, so the same person's hand, location, or background can appear in more than one split. Photos came from several photographers and volunteers, but we did not record who took or appears in each photo.
- **Privacy:** The photos show hands only. They are stored privately in Google Drive and are not published in this repo.

## Model
ResNet-18 pretrained on ImageNet, input 224 x 224 RGB. The 1000-class output layer is replaced with a 3-class linear layer. Total parameters: 11,178,051. We freeze the pretrained backbone, cache its features once, and train only the output layer (1,539 trainable parameters, optionally with dropout in front of it). We chose it because it is small, pretrained, and fits the free Colab limits. Training only the output layer is fast and works with a few hundred photos.

## Training setup
- Hardware: Google Colab (the saved run used a GPU). Feature extraction runs once; each of the five experiments then trains the output layer for 20 epochs in under half a second.
- Time estimate for a full run: epoch time x 10 x number of epochs is negligible here, since one 20-epoch run took 0.26 to 0.46 seconds on cached features.
- Final settings: AdamW, learning rate 0.003, batch size 32, no dropout, weight decay 0.01, 20 epochs, best checkpoint chosen at epoch 19 by validation macro-F1 (lower validation loss breaks ties). Seed 42 for the exported model.
- Reproducibility: seeds 42, 123, and 456 are fixed in the notebook. The model and results are saved to Drive by `notebooks/RPS_Final_Model.ipynb`.

## Experiment log
Five runs on the same split, changing one setting at a time from the reference run (seed 42). Selection used validation macro-F1 only.

| Run | What changed | Key settings | Best val macro-F1 | Val loss | Best epoch (of 20) | Train time |
|---|---|---|---|---|---|---|
| 1 Reference | Starting point | lr 0.001, batch 32, dropout 0, AdamW | 0.785 | 0.685 | 10 | 0.45 s |
| 2 Higher learning rate | lr 0.001 -> 0.003 | lr 0.003, batch 32, dropout 0, AdamW | **0.820** | **0.533** | 19 | 0.39 s |
| 3 Larger batch | batch 32 -> 64 | lr 0.001, batch 64, dropout 0, AdamW | 0.774 | 0.645 | 19 | 0.26 s |
| 4 Dropout | dropout 0 -> 0.25 | lr 0.001, batch 32, dropout 0.25, AdamW | 0.783 | 0.676 | 12 | 0.46 s |
| 5 SGD with momentum | optimizer AdamW -> SGD | lr 0.001, batch 32, dropout 0, SGD momentum 0.9 | 0.787 | 0.610 | 20 | 0.33 s |

We chose run 2 because it had the best validation macro-F1 and the lowest validation loss. It covers four factors: learning rate, batch size, dropout, and optimizer.

## Results
Test set (105 photos), used once after the settings were chosen:

| Model | Correct | Accuracy | Macro-F1 |
|---|---|---|---|
| Majority class (always rock) | 39 / 105 | 37.1% | 0.181 |
| Logistic regression on 32 x 32 pixels | 48 / 105 | 45.7% | 0.458 |
| ResNet-18 (seed 42, the deployed model) | 86 / 105 | 81.9% | 0.818 |

Three seeds of the final setup:

| Seed | Correct | Accuracy | Macro-F1 |
|---|---|---|---|
| 42 | 86 | 81.9% | 0.818 |
| 123 | 89 | 84.8% | 0.847 |
| 456 | 89 | 84.8% | 0.848 |
| **Mean ± std** | | **83.8% ± 1.6%** | **0.838 ± 0.017** |

Per class for the deployed model (precision / recall / F1): paper 0.86 / 0.75 / 0.80, rock 0.91 / 0.79 / 0.85, scissors 0.72 / 0.91 / 0.81.

The learning curve shows training loss falling to about 0.12 while validation loss levels off around 0.53 to 0.55. The widening gap means the model overfits somewhat, which is expected with 350 training photos, but validation loss did not rise.

## Error analysis and limitations
The model got 20 of 105 test photos wrong. Paper -> scissors (6) and rock -> scissors (6) account for 12 of the 20 errors, so it over-predicts scissors (scissors recall is 0.91 but precision only 0.72). The other errors are paper -> rock (2), rock -> paper (2), scissors -> paper (2), and scissors -> rock (1).

In the wrong examples we see these patterns:
- Many mistakes are photos taken from above on busy or patterned backgrounds.
- Several wrong paper photos show the hand angled or the fingers close together.
- Several wrong rock photos show a small fist near the edge of the frame, partly cropped, or blurred.
- One paper photo is strongly motion-blurred.

Limitations: the test photos come from the same collection as the training photos and may share a person or location, the dataset is small (541 photos), the backbone was frozen and no data augmentation was used, and the 105-photo test set means one photo changes accuracy by about one percentage point.

## How to run
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Python 3.12. The app downloads the model weights from the GitHub release on first use (see `model_artifact.py`). To retrain: open `notebooks/RPS_Final_Model.ipynb` in Colab, choose Runtime -> Run all, and allow the Drive mount. It needs `RPS_Final_Data.zip` in `My Drive/Colab Notebooks`.

## Deployment
Coolify builds [the Compose application](compose.yaml) from pushes to `main`.
The hosted app is available at [rps.shanekanterman.dev](https://rps.shanekanterman.dev/).

## Team contributions
All three team members (Shane Kanterman, Hailey Fox-Fagundes, and Francis Fahey) collected photos for the dataset.

## AI tool use
We used AI tools for parts of this project. An AI tool helped write the code in the notebook that loads the dataset from Google Drive. Claude helped with the app's game logic and camera input.

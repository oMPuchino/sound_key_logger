# ASCA – Acoustic Side-Channel Attack on keyboards

University research project: can a deep-learning model tell which key was pressed
just from the sound of the keyboard, recorded by a normal microphone?

The project goes from recording and labelling our own dataset to a live demo that
listens to the microphone and reconstructs the typed text. Along the way we tried
several model architectures and kept notes of what worked and what did not.

> **Ethics.** This is a security research and teaching project. All recordings were
> made by the team on our own keyboards. Do not use it to record other people
> without their consent: in the EU that would breach the GDPR, and audio-based
> inference about people can also fall under the AI Act.

## Pipeline

```
microphone ─► KAD (keystroke detector) ─► onset alignment ─► Mel spectrogram ─► CNN ─► text
                  binary CNN, sliding window       librosa         128 Mel bands    19 letters + space
```

1. **Dataset recording** – `src/record_dataset.py` shows words on screen, records the
   audio and logs each key press with its timestamp (`pynput`) into a CSV.
2. **Keystroke detection (KAD)** – a small binary CNN (`src/train_kad.py`) slides over
   the audio and flags windows that contain a key press.
3. **Alignment** – around each detection, `librosa.onset` finds the exact attack of
   the click so every sample is cut at the same point.
4. **Classification** – each cut is turned into a normalised Mel spectrogram and
   classified into 20 classes (19 letters + space) by a CNN whose hyper-parameters were chosen with Keras-Tuner
   (Bayesian optimisation, `src/train_cnn.py`). A separate model detects the space
   bar (`src/train_space_detector.py`).
5. **Live demo** – `demo/live_demo.py` runs the whole chain on the microphone.

## Repository layout

| Folder | What is inside |
|---|---|
| `src/` | Dataset recording and training of the final models |
| `demo/` | Real-time demo |
| `eval/` | Confusion matrix, t-SNE and LDA maps, architecture comparison, end-to-end test with a significance test |
| `experiments/` | Architectures we tried and did not keep (see below) |
| `tools/` | Model diagram rendering |
| `data/` | Label CSVs and validation metadata (WAV files are not versioned) |
| `models/` | Final trained models (`.h5`) and class list |
| `results/` | Figures produced by the scripts |

All scripts find their files through `paths.py`, so they can be run from any folder.

## What we tried

| Approach | Script(s) | Outcome |
|---|---|---|
| Single CNN tuned with Keras-Tuner | `src/train_cnn.py` | **Final model** |
| Stacking: 5 different CNNs + meta-model | `experiments/train_ensemble_5.py`, `train_stacking_meta.py` | Used in the end-to-end test |
| One-vs-rest: 20 key specialists + meta-model | `experiments/train_ovr_*.py` | Tried, not kept |
| ECOC: 20 binary "code" models | `experiments/train_ecoc.py` | Tried, not kept |
| Hierarchical: keyboard zone router + zone specialists | `experiments/train_hierarchical.py` | Tried, not kept |
| Sequence model (RNN) on whole words | `experiments/record_rnn_dataset.py` | Dataset recorder only |

`eval/compare_architectures_keys.py` and `eval/compare_architectures_words.py`
compare these architectures on the same held-out recordings (per key and per word).

## Results

<!-- TODO: fill in with the figures from the final report -->

- **End-to-end test** (`eval/evaluate_end_to_end.py`): 50 recordings of words that
  were never used for training. The metric is character similarity between the
  typed word and the reconstructed one (`difflib`), with a 95 % confidence interval
  and a two-proportion z-test against the single-CNN baseline.
- `results/matriz_confusion_cnn.png` is computed on recording 3, which was also part
  of the training data, so it shows which keys the model confuses, **not** the
  test accuracy.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python demo/live_demo.py      # live demo with the included models
```

To retrain, record new data with `src/record_dataset.py` (WAV files go to `data/`)
and run the scripts in `src/` in this order: `train_kad.py`, `train_cnn.py`,
`train_space_detector.py`.

The code comments and the interface are in Spanish, as in the original project.

## Contributors

Team project for the Artificial Intelligence course (UFV, 2025–2026). The four of us
worked together on every stage, from recording the dataset to the live demo:

- Alejandro Olmo Mego
- David Vinagrero
- Jaime Martínez de Irujo
- Erik Terrón

## License

MIT – see [LICENSE](LICENSE).

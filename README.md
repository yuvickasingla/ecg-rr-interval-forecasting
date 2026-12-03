# RR interval forecasting

PyTorch study of ECG-derived RR forecasting on PhysioNet BIDMC. WFDB records include waveforms, numerics, and manual breath annotations. The breath annotations are not R-peak labels, so this pipeline detects R peaks from ECG with NeuroKit2. Respiration can be filtered and sampled at beat times.

## Run

```bash
pip install -r requirements.txt
python src/data.py --download
python src/train.py --model lstm --horizon 5 --window 30 --loss hrv --epochs 40
python src/train.py --model gru --horizon 5 --window 30 --epochs 40
python src/train.py --model transformer --horizon 5 --window 30 --epochs 40
python src/evaluate.py --horizon 5 --checkpoint outputs/lstm_h5_w30_resp0_hrv.pt
python src/experiments.py --experiment respiration
streamlit run app.py
```

The Streamlit app is organized for a short project presentation: **Project overview** explains the question and workflow, **Explore a forecast** shows one saved model on a selected patient, and **Results & method** summarizes baseline scores, HRV errors, and study limitations. Set the results and data folders in the sidebar if they are not in their default locations. The alternate implementation remains archived under `alternate_project_review/` for reference; its scores are not directly comparable because its preprocessing and patient splits differ.

Point `--output_dir` and the app sidebar at a Google Drive folder in Colab. GPU is used when available; CPU works for local demos. `data.py` handles data; `hrv.py` wraps NeuroKit2; `models.py` defines architectures; `losses.py` defines objectives; `train.py` trains; `evaluate.py` compares; `experiments.py` runs compact ablations; `app.py` reads saved artifacts. See `colab_run.ipynb` for the notebook sequence.

Patient-wise partitions prevent window leakage. HRV from eight-minute recordings has limitations, especially LF power. ICU patients are not healthy controls; short-term RR forecasting may be close to persistence. Anomaly flags are a demonstration, not a clinical detector. Cite the BIDMC dataset paper and PhysioNet.

## Repository contents

This repository contains the project source and a Colab notebook. Patient recordings, trained model checkpoints, generated result files, and the submitted report are intentionally excluded. Download the BIDMC dataset from [PhysioNet](https://physionet.org/content/bidmc/1.0.0/) and train or evaluate models to create local outputs before opening the Streamlit demo. The dataset's manual annotations label breaths, not ECG R peaks. Please follow the dataset license and cite the dataset and its original paper when using it.

The notebook does not launch a public tunnel. To run the interface locally from the project folder, use `streamlit run app.py` after installing the requirements and creating the expected data and model outputs.

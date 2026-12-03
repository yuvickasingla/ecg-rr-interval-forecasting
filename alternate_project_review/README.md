# Second implementation

This folder contains the project's independently developed second pipeline. It includes its own data processing, model, training, evaluation, and experiment modules. Its checkpoints use a different format from the main implementation.

The root Streamlit app's **Compare implementations** page reads the aggregate H5 score table and example forecast figures in `outputs/`. It does not load this implementation's checkpoints. The two sets of scores use different patient splits and preprocessing details, so treat them as descriptive rather than a controlled head-to-head comparison.

To train or evaluate this implementation, install this folder's `requirements.txt`, download the public BIDMC dataset from PhysioNet, and follow its module CLI options. Generated data, checkpoints, and patient-level outputs are not included in this repository.

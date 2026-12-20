# SiP_gas_sensing
This is the code for the article

## Overview
 These codes were written for a scientific paper 'High-performance infrared spectroscopy in a centimetre-scale photonic package' and demo of the results. The codes enable reproduction of key results including spectral reconstruction and concentration prediction.

## Usage notice 
 - Unauthorized use of this code and database for other purpose is prohibited.
 - This code is provided for academic verification purposes only. Commercial use or application beyond the described scope requires explicit permission.
 - The database  for demo, not code, is for demonstrating the operation of the model, and unauthorized or commercial use is prohibited. 
 - For non-commercial purposes or use of the database for research, please contact the author of the paper.

### Software dependencies and operating systems (including version numbers)
- **Operating systems**: Windows 10 (64-bit)
- **Key packages**:
  - python == 3.9.12
  - tensorflow == 2.15.0
  - keras == 3.9.2
  - numpy
  - scikit-learn
  - matplotlib

### Any required non‑standard hardware
- None (runs on any standard desktop/laptop).  

## How to install
Tested on Windows 10 (64-bit). Run all commands from the **repository root** (the folder that contains `single_reconstruct.py`). PowerShell, Command Prompt, and Git Bash are all fine; use the activate command that matches your shell.

1. Open a terminal in the project directory:
```sh
cd /path/to/pythonSiP
```

2. Create a virtual environment:
```sh
python -m venv .venv
```

3. Activate the virtual environment:
```sh
# PowerShell
.\.venv\Scripts\Activate.ps1

# Command Prompt
.venv\Scripts\activate.bat

# Git Bash
source .venv/Scripts/activate
```
If PowerShell blocks `Activate.ps1` (`running scripts is disabled on this system`), either switch to Command Prompt and run `activate.bat`

4. Confirm that `python` points into `.venv`:
```sh
python -c "import sys; print(sys.executable)"
```

5. Upgrade pip:
```sh
python -m pip install --upgrade pip
```

6. Install dependencies. Install TensorFlow first, then Keras 3.9.2 (this order is required):
```sh
pip install tensorflow==2.15.0
pip install numpy scikit-learn matplotlib
pip install keras==3.9.2
```
pip may warn that TensorFlow 2.15.0 requires `keras<2.16`. That warning can be ignored if the next step prints Keras 3.9.2.

7. Verify installation:
```sh
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__} installed')"
python -c "import keras; print(f'Keras {keras.__version__} installed')"
```

8. Typical install time: about 15–30 minutes, depending on download speed and disk performance.

9. Demo (CH4 spectral reconstruction). First build the train/val/test splits, then train:
```sh
python dataset_single.py
python single_reconstruct.py
```
Example output (wall time varies between machines and runs):
```
Total training time: 709.25 Seconds
```
Expected run time: about 4–10 seconds per epoch on a typical CPU (often tens of minutes in total).


10. Optional follow-up after reconstruction:
```sh
python single_predict.py
```

Multi-gas (CH4 / CO / NH3) end-to-end prediction:
```sh
python dataset_multi.py
python multi_predict.py
```

## Single-gas detection
 - Data ----Code Implementation in `dataset_single.py`----
1. Time-Domain Signals in `raw_data/20241216/O_ch4_experimentData_20241216_slidingAverage.pkl`
2. Reference Spectra in `raw_data/20241216/commercialSpectrum_20241216_slidingAverage.pkl`
3. Gas Concentration (100 measurements per concentration)
 - Spectral reconstruction ----Code Implementation in `single_reconstruct.py`----
 - Concentration prediction ----Code Implementation in `single_predict.py`----

## Multi-gas detection
 - Data ----Code Implementation in `dataset_multi.py`----
1. Time-Domain Signals in `raw_data/20250401/threeComponentTrainingSet_sliding20250401.npy`
2. Gas Concentration (60 measurements per concentration)
 - Concentration prediction(end-to-end) ----Code Implementation in `multi_predict.py`----

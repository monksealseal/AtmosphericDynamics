# AtmosphericDynamics

Data-driven ensemble weather forecasting using ECMWF's **aifs-ens-v1** model. Retrieves real-time initial conditions from [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) and runs inference via the [anemoi-inference](https://anemoi-inference.readthedocs.io/en/latest/) package to produce global ensemble weather forecasts.

## What it does

- Downloads the latest analysis fields (surface, soil, pressure-level) from ECMWF Open Data
- Interpolates from a regular lat-lon grid to the model's N320 reduced Gaussian grid
- Runs the AIFS-ENS v1 graph neural network model to produce a multi-step forecast
- Outputs atmospheric fields (temperature, wind, humidity, pressure, etc.) at 6-hour intervals
- Optionally visualizes forecast fields on a global map

The model is inherently stochastic: different noise is applied internally so each run produces a different forecast from the same initial conditions. Operationally, ECMWF runs 51 members (1 control + 50 perturbed).

## Requirements

- Python 3.10+
- CUDA-capable GPU (recommended; CPU mode available but slow)
- ~8 GB GPU memory (reducible with chunking; see notebook notes)

## Setup

```bash
# Clone the repository
git clone https://github.com/monksealseal/AtmosphericDynamics.git
cd AtmosphericDynamics

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Command-line script

```bash
# Run a 120-hour forecast on GPU (default)
python run_forecast.py

# 48-hour forecast on CPU
python run_forecast.py --lead-time 48 --device cpu

# Plot mean sea level pressure from the final timestep
python run_forecast.py --plot msl

# Use perturbed initial conditions (ensemble member 5)
python run_forecast.py --ensemble-number 5
```

### Jupyter notebook

Open `run_AIFS_ENS_v1.ipynb` in Jupyter or Google Colab. The notebook walks through each step with explanations. If running locally with dependencies already installed, the pip install cells are commented out.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/monksealseal/AtmosphericDynamics/blob/main/run_AIFS_ENS_v1.ipynb)

### Memory optimization

To reduce GPU memory usage, set these environment variables before running:

```python
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['ANEMOI_INFERENCE_NUM_CHUNKS'] = '16'
```

## Study aid

`index.html` is a standalone offline study tool for vector calculus and atmospheric dynamics concepts. Open it directly in a browser -- no server needed.

## Output fields

The model produces 100 atmospheric fields per timestep including:

| Field | Description |
|-------|-------------|
| `msl` | Mean sea level pressure |
| `2t` | 2-metre temperature |
| `10u`, `10v` | 10-metre wind components |
| `t_{level}` | Temperature at pressure levels |
| `u_{level}`, `v_{level}` | Wind components at pressure levels |
| `q_{level}` | Specific humidity at pressure levels |
| `z_{level}` | Geopotential at pressure levels |

## References

- [ECMWF AIFS documentation](https://www.ecmwf.int/en/forecasts/documentation-and-support/data-driven-forecasts)
- [anemoi-inference documentation](https://anemoi-inference.readthedocs.io/en/latest/)
- [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data)
- [Model checkpoint on Hugging Face](https://huggingface.co/ecmwf/aifs-ens-1.0)

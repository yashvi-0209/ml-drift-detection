ML Drift Detection:
A Python project demonstrating **data and concept drift detection** in a machine learning pipeline with automatic retraining.

## Project Overview
- Generates synthetic streaming data with injected drift
- Trains a baseline logistic regression model
- Detects data drift using the KS test and concept drift using F1 score drops
- Automatically retrains the model when drift is detected

## Files

- `config.py`: configuration constants  
- `data_generation.py`: generate synthetic data  
- `train_model.py`: train baseline model  
- `drift_detection.py`: drift detection functions  
- `retraining.py`: retraining logic  
- `stream_simulation.py`: main streaming simulation  
- `utils.py`: helper functions  
- `requirements.txt`: dependencies  

## How to Run

1. Create and activate a virtual environment
2. Install dependencies: `pip install -r requirements.txt`
3. Run in order:
   ```bash
      python data_generation.py
   python train_model.py
   python stream_simulation.py

## Notes
- Synthetic data is used for reproducibility
- Retraining triggers whenever drift is detected

   
   python data_generation.py
   python train_model.py
   python stream_simulation.py

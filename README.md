# Churn prediction — end-to-end ML project

This project implements an end-to-end churn prediction pipeline prepared for production real-time scoring. I trained a binary classification model to predict customer churn and exported it for inference. I also implemented a label-free monitoring approach for model/data stability.

## What was done
- Trained a CatBoost classifier with hyperparameter tuning and exported the final model to ONNX for portable inference.  
- Implemented a single-call `get_score(dict_input)` inference function compatible with real-time pipelines.  
- Built production monitoring based on Population Stability Index (PSI) to detect feature and prediction drift without access to true labels.

## Technologies
Python, Pandas, NumPy, scikit-learn, CatBoost, Optuna, ONNX / onnxruntime, Matplotlib / Seaborn.
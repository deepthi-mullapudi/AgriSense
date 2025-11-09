# Setup Instructions for ML Project Dashboard

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Model Files Exist**
   
   Make sure these files are present:
   - ✅ `ml_project_greeshma/models/best_model.pkl`
   - ✅ `ML_Project_jhansi/decision_tree_model.pkl`
   - ✅ `ML_Project_jhansi/knn_model.pkl`
   - ✅ `ML_Project_jhansi/preprocessing.pkl`
   - ✅ `Crop Yield Prediction_deepthi/yield_predictor_model2.pkl`
   - ✅ `Crop Yield Prediction_deepthi/scaler2.pkl`
   - ✅ `ML_project_sukhmanii/fertilizer_recommendation_pipeline.pkl`
   - ✅ `ML_project_sukhmanii/mlp_pipeline.pkl`

3. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## Best Model Selection

The application automatically selects the best model for each project:

### 1. Crop Recommendation
- **Best Model**: SVM (98.86% accuracy)
- **Location**: Already saved in `best_model.pkl`
- **Selection**: Automatic from saved file

### 2. Food Price Prediction
- **Models Available**: Decision Tree, KNN
- **Selection**: Currently defaults to Decision Tree
- **To Improve**: You can run the training pipeline and save accuracy info, or the app will use Decision Tree by default

### 3. Crop Yield Prediction
- **Model**: Random Forest Regressor
- **Selection**: Single model, no selection needed

### 4. Fertilizer Recommendation
- **Best Model**: Selected from grid search (Random Forest or MLP)
- **Location**: Saved in `fertilizer_recommendation_pipeline.pkl`
- **Selection**: Already optimized and saved

### 5. Rice Disease Classification
- **Model**: Custom MLP (Multi-Layer Perceptron)
- **Selection**: Single model, no selection needed

## Troubleshooting

### Import Errors
If you get import errors for custom classes (MLP, etc.):
- Make sure you're running from the project root directory
- The `model_loaders.py` handles dynamic imports automatically

### Model Not Found
If a model file is missing:
- Check the file paths in `model_loaders.py`
- Ensure you've run the training scripts for each project
- Verify the folder structure matches the expected paths

### Image Processing Errors
For rice disease classification:
- Ensure `scikit-image` is installed: `pip install scikit-image`
- Supported formats: JPG, JPEG, PNG

## Project Structure

```
ml_project_dashboard1/
├── app.py                          # Main Streamlit app
├── model_loaders.py                # Model loading utilities
├── requirements.txt                # Dependencies
├── README.md                       # Documentation
├── SETUP_INSTRUCTIONS.md          # This file
│
├── ml_project_greeshma/           # Crop Recommendation
│   └── models/
│       └── best_model.pkl
│
├── ML_Project_jhansi/              # Food Price Prediction
│   ├── decision_tree_model.pkl
│   ├── knn_model.pkl
│   └── preprocessing.pkl
│
├── Crop Yield Prediction_deepthi/  # Crop Yield
│   ├── yield_predictor_model2.pkl
│   └── scaler2.pkl
│
└── ML_project_sukhmanii/           # Fertilizer & Rice Disease
    ├── fertilizer_recommendation_pipeline.pkl
    └── mlp_pipeline.pkl
```

## Features

✅ Automatic best model selection based on accuracy  
✅ User-friendly Streamlit interface  
✅ Real-time predictions  
✅ Support for all 4 projects  
✅ Image upload for rice disease classification  
✅ Detailed prediction results with model information  

## Next Steps

1. Run `streamlit run app.py`
2. Navigate through projects using the sidebar
3. Enter data and get predictions
4. View model accuracy information for each prediction


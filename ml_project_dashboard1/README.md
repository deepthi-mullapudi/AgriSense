# ML Project Dashboard

A comprehensive Streamlit web application that integrates 4 different machine learning projects with automatic best model selection based on accuracy.

## 🌾 Projects Included

1. **Crop Recommendation System** - Recommends the best crop based on soil and weather conditions
   - Models: SVM, Logistic Regression
   - Best Model: Automatically selected based on accuracy (SVM: 98.86%)

2. **Food Price Prediction** - Predicts food price categories (Low/Medium/High)
   - Models: Decision Tree, KNN
   - Best Model: Automatically selected based on accuracy

3. **Crop Yield Prediction** - Predicts crop yield in tons per hectare
   - Model: Random Forest Regressor

4. **Fertilizer Recommendation** - Recommends optimal fertilizer for crops
   - Models: Random Forest, MLP
   - Best Model: Automatically selected based on accuracy

5. **Rice Disease Classification** - Classifies rice diseases from images
   - Model: Custom MLP (Multi-Layer Perceptron)

## 🚀 Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure all model files are in place:**
   - `ml_project_greeshma/models/best_model.pkl`
   - `ML_Project_jhansi/decision_tree_model.pkl`
   - `ML_Project_jhansi/knn_model.pkl`
   - `ML_Project_jhansi/preprocessing.pkl`
   - `Crop Yield Prediction_deepthi/yield_predictor_model2.pkl`
   - `Crop Yield Prediction_deepthi/scaler2.pkl`
   - `ML_project_sukhmanii/fertilizer_recommendation_pipeline.pkl`
   - `ML_project_sukhmanii/mlp_pipeline.pkl`

## 📱 Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 🎯 Features

- **Automatic Best Model Selection**: The system automatically selects the best performing model based on accuracy for each prediction task
- **User-Friendly Interface**: Clean, modern UI with intuitive forms for each project
- **Real-time Predictions**: Get instant predictions with detailed results
- **Multi-Project Support**: All 4 projects accessible from a single dashboard

## 📊 Project Structure

```
ml_project_dashboard1/
├── app.py                    # Main Streamlit application
├── model_loaders.py          # Model loading utilities with best model selection
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── ml_project_greeshma/     # Crop Recommendation Project
├── ML_Project_jhansi/        # Food Price Prediction Project
├── Crop Yield Prediction_deepthi/  # Crop Yield Prediction Project
└── ML_project_sukhmanii/    # Fertilizer & Rice Disease Projects
```

## 🔧 How Best Model Selection Works

1. **Crop Recommendation**: Loads `best_model.pkl` which already contains the best model (SVM with 98.86% accuracy)

2. **Food Price Prediction**: 
   - Loads both Decision Tree and KNN models
   - Selects the best one based on stored accuracy information
   - Defaults to Decision Tree if accuracy info is not available

3. **Fertilizer Recommendation**: 
   - The saved pipeline already contains the best model from grid search
   - Automatically uses the optimized model

4. **Rice Disease Classification**: 
   - Uses the trained MLP model saved in the pipeline

## 📝 Usage Examples

### Crop Recommendation
Enter soil nutrients (N, P, K), temperature, humidity, pH, and rainfall to get crop recommendations.

### Food Price Prediction
Enter location details, commodity information, and date to predict price category.

### Crop Yield Prediction
Enter crop type, region, soil type, weather conditions, and farming practices to predict yield.

### Fertilizer Recommendation
Enter soil properties, crop type, and environmental conditions to get fertilizer recommendations.

### Rice Disease Classification
Upload an image of a rice leaf to classify the disease type.

## ⚠️ Troubleshooting

- **Model not found errors**: Ensure all `.pkl` files are in their respective project folders
- **Import errors**: Make sure all dependencies are installed: `pip install -r requirements.txt`
- **Image processing errors**: For rice disease classification, ensure `scikit-image` is installed

## 🤝 Contributing

This is a dashboard application integrating multiple ML projects. Each project folder contains its own models and data.

## 📄 License

This project is for educational purposes.


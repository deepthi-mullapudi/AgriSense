import streamlit as st
import sys
import os
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add project directories to path
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "ml_project_greeshma"))
sys.path.append(str(Path(__file__).parent / "ML_Project_jhansi"))
sys.path.append(str(Path(__file__).parent / "ML_project_sukhmanii"))
sys.path.append(str(Path(__file__).parent / "Crop Yield Prediction_deepthi"))

# Import model loaders
from model_loaders import (
    load_crop_recommendation_model,
    load_food_price_model,
    load_fertilizer_model,
    load_crop_yield_model,
    load_rice_disease_model
)

# Page configuration
st.set_page_config(
    page_title="ML Project Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .project-card {
        padding: 1.5rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">🌾 ML Project Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Select Project",
        [
            "🏠 Home",
            "🌱 Crop Recommendation",
            "💰 Food Price Prediction",
            "🌾 Crop Yield Prediction",
            "🧪 Fertilizer Recommendation",
            "🌾 Rice Disease Classification"
        ]
    )
    
    if page == "🏠 Home":
        show_home()
    elif page == "🌱 Crop Recommendation":
        show_crop_recommendation()
    elif page == "💰 Food Price Prediction":
        show_food_price()
    elif page == "🌾 Crop Yield Prediction":
        show_crop_yield()
    elif page == "🧪 Fertilizer Recommendation":
        show_fertilizer()
    elif page == "🌾 Rice Disease Classification":
        show_rice_disease()

def show_home():
    st.markdown("""
    <div style='text-align: center; padding: 2rem;'>
        <h2>Welcome to ML Project Dashboard</h2>
        <p style='font-size: 1.2rem;'>Select a project from the sidebar to make predictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class='project-card'>
            <h3>🌱 Crop Recommendation</h3>
            <p>Get the best crop recommendation based on soil and weather conditions</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='project-card'>
            <h3>💰 Food Price Prediction</h3>
            <p>Predict food price categories (Low/Medium/High) based on location and commodity</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='project-card'>
            <h3>🌾 Crop Yield Prediction</h3>
            <p>Predict crop yield in tons per hectare based on various factors</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='project-card'>
            <h3>🧪 Fertilizer Recommendation</h3>
            <p>Get optimal fertilizer recommendations for your crops</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='project-card'>
            <h3>🌾 Rice Disease Classification</h3>
            <p>Classify rice diseases from images using deep learning</p>
        </div>
        """, unsafe_allow_html=True)

def show_crop_recommendation():
    st.header("🌱 Crop Recommendation System")
    
    try:
        pipeline = load_crop_recommendation_model()
        if pipeline:
            st.success(f"✅ Model loaded: {pipeline['best_model']} (Accuracy: {pipeline['accuracy']:.4f})")
            
            st.subheader("Enter Soil and Weather Conditions")
            
            col1, col2 = st.columns(2)
            
            with col1:
                N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=150.0, value=90.0, step=1.0)
                P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=150.0, value=42.0, step=1.0)
                K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0, step=1.0)
                temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=22.5, step=0.1)
            
            with col2:
                humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
                ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.4, step=0.1)
                rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0, step=1.0)
            
            if st.button("🌾 Predict Best Crop", type="primary"):
                data = {
                    "N": N,
                    "P": P,
                    "K": K,
                    "temperature": temperature,
                    "humidity": humidity,
                    "ph": ph,
                    "rainfall": rainfall
                }
                
                df = pd.DataFrame([data])
                scaled = pipeline["scaler"].transform(df)
                pred = pipeline["model"].predict(scaled)
                label = pipeline["encoder"].inverse_transform(pred)[0]
                
                st.success(f"🎯 **Recommended Crop: {label}**")
                st.info(f"Model Used: {pipeline['best_model']} | Accuracy: {pipeline['accuracy']:.2%}")
        else:
            st.error("Failed to load model. Please check model files.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Make sure the model files exist in ml_project_greeshma/models/")

def show_food_price():
    st.header("💰 Food Price Prediction System")
    
    try:
        predictor = load_food_price_model()
        if predictor:
            st.success("✅ Models loaded successfully")
            
            st.subheader("Enter Food Price Details")
            
            col1, col2 = st.columns(2)
            
            with col1:
                date = st.date_input("Date")
                admin1 = st.text_input("State/Admin1", value="Delhi")
                admin2 = st.text_input("District/Admin2", value="Delhi")
                market = st.text_input("Market", value="Delhi")
                latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=28.666667, step=0.000001)
            
            with col2:
                longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=77.216667, step=0.000001)
                category = st.text_input("Category", value="cereals and tubers")
                commodity = st.text_input("Commodity", value="Rice")
                unit = st.text_input("Unit", value="KG")
            
            if st.button("💰 Predict Price Category", type="primary"):
                input_data = {
                    'date': str(date),
                    'admin1': admin1,
                    'admin2': admin2,
                    'market': market,
                    'latitude': latitude,
                    'longitude': longitude,
                    'category': category,
                    'commodity': commodity,
                    'unit': unit
                }
                
                # Get best model based on accuracy
                best_model_name = predictor.get_best_model()
                prediction, category = predictor.predict_single(input_data, best_model_name)
                
                st.success(f"🎯 **Predicted Price Category: {category}**")
                st.info(f"Model Used: {best_model_name}")
                
                # Show interpretation
                st.markdown("### 📊 Price Range Interpretation")
                st.write(f"**Low (0):** USD price < ${predictor.preprocessing['p33']:.4f}")
                st.write(f"**Medium (1):** ${predictor.preprocessing['p33']:.4f} <= USD price < ${predictor.preprocessing['p67']:.4f}")
                st.write(f"**High (2):** USD price >= ${predictor.preprocessing['p67']:.4f}")
        else:
            st.error("Failed to load models. Please check model files.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Make sure the model files exist in ML_Project_jhansi/")

def show_crop_yield():
    st.header("🌾 Crop Yield Prediction System")
    
    try:
        model_data = load_crop_yield_model()
        if model_data:
            st.success("✅ Model loaded successfully")
            
            st.subheader("Enter Crop and Environmental Data")
            
            col1, col2 = st.columns(2)
            
            with col1:
                region = st.selectbox("Region", ["North", "South", "East", "West"])
                soil_type = st.selectbox("Soil Type", ["Loamy", "Sandy", "Clay", "Silty", "Peaty", "Chalky"])
                crop = st.selectbox("Crop", ["Wheat", "Rice", "Corn", "Barley", "Soybean", "Potato"])
                rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=2000.0, value=500.0, step=10.0)
                temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.1)
            
            with col2:
                fertilizer_used = st.selectbox("Fertilizer Used", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                irrigation_used = st.selectbox("Irrigation Used", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                weather_condition = st.selectbox("Weather Condition", ["Sunny", "Rainy", "Cloudy"])
                days_to_harvest = st.number_input("Days to Harvest", min_value=30, max_value=365, value=120, step=1)
            
            if st.button("🌾 Predict Crop Yield", type="primary"):
                input_data = {
                    'Region': region,
                    'Soil_Type': soil_type,
                    'Crop': crop,
                    'Rainfall_mm': rainfall,
                    'Temperature_Celsius': temperature,
                    'Fertilizer_Used': fertilizer_used,
                    'Irrigation_Used': irrigation_used,
                    'Weather_Condition': weather_condition,
                    'Days_to_Harvest': days_to_harvest
                }
                
                df = pd.DataFrame([input_data])
                
                # The scaler is a ColumnTransformer that handles preprocessing
                try:
                    # Get feature names if available
                    if hasattr(model_data['scaler'], 'feature_names_in_'):
                        scaler_cols = model_data['scaler'].feature_names_in_
                    else:
                        scaler_cols = list(input_data.keys())
                    
                    # Transform using the ColumnTransformer
                    scaled = model_data['scaler'].transform(df[scaler_cols])
                    prediction = model_data['model'].predict(scaled)[0]
                    
                    st.success(f"🎯 **Predicted Yield: {prediction:.2f} tons per hectare**")
                except Exception as e:
                    st.error(f"Prediction error: {str(e)}")
                    st.info("Make sure the input data format matches the training data")
        else:
            st.error("Failed to load model. Please check model files.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Make sure the model files exist in Crop Yield Prediction_deepthi/")

def show_fertilizer():
    st.header("🧪 Fertilizer Recommendation System")
    
    try:
        pipeline = load_fertilizer_model()
        if pipeline:
            st.success("✅ Model loaded successfully")
            
            st.subheader("Enter Crop and Soil Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                district = st.text_input("District Name", value="Pune")
                soil_color = st.selectbox("Soil Color", ["Black", "Red", "Brown", "Yellow", "White"])
                nitrogen = st.number_input("Nitrogen", min_value=0.0, max_value=200.0, value=100.0, step=1.0)
                phosphorus = st.number_input("Phosphorus", min_value=0.0, max_value=200.0, value=50.0, step=1.0)
                potassium = st.number_input("Potassium", min_value=0.0, max_value=200.0, value=100.0, step=1.0)
            
            with col2:
                ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
                rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=3000.0, value=1200.0, step=10.0)
                temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=20.0, step=0.1)
                crop = st.text_input("Crop", value="Sugarcane")
            
            if st.button("🧪 Recommend Fertilizer", type="primary"):
                new_data = {
                    'District_Name': district,
                    'Soil_color': soil_color,
                    'Nitrogen': nitrogen,
                    'Phosphorus': phosphorus,
                    'Potassium': potassium,
                    'pH': ph,
                    'Rainfall': rainfall,
                    'Temperature': temperature,
                    'Crop': crop
                }
                
                # Process data
                new_df = pd.DataFrame([new_data])
                new_data_ohe = pd.get_dummies(new_df)
                X_processed = new_data_ohe.reindex(columns=pipeline['feature_columns'], fill_value=0)
                
                if pipeline.get('numerical_cols'):
                    X_processed[pipeline['numerical_cols']] = pipeline['scaler'].transform(
                        X_processed[pipeline['numerical_cols']]
                    )
                
                X_new = X_processed.values
                prediction_index = pipeline['model'].predict(X_new)[0]
                prediction_name = pipeline['label_encoder_target'].inverse_transform([prediction_index])[0]
                
                st.success(f"🎯 **Recommended Fertilizer: {prediction_name}**")
        else:
            st.error("Failed to load model. Please check model files.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Make sure the model files exist in ML_project_sukhmanii/")

def show_rice_disease():
    st.header("🌾 Rice Disease Classification System")
    
    try:
        pipeline = load_rice_disease_model()
        if pipeline:
            st.success("✅ Model loaded successfully")
            
            st.subheader("Upload Rice Leaf Image")
            
            uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
            
            if uploaded_file is not None:
                # Display image
                st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
                
                if st.button("🔍 Classify Disease", type="primary"):
                    # Save uploaded file temporarily
                    import tempfile
                    import cv2
                    try:
                        from skimage.feature import hog, graycomatrix, graycoprops, local_binary_pattern
                    except ImportError:
                        st.error("scikit-image is required for image processing. Please install it: pip install scikit-image")
                        return
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name
                    
                    try:
                        # Extract features
                        img = cv2.imread(tmp_path, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            st.error("Could not read image. Please upload a valid image.")
                        else:
                            img = cv2.resize(img, (128, 128))
                            
                            # Extract features (same as training)
                            def extract_hog(img):
                                hog_features, _ = hog(img, orientations=9, pixels_per_cell=(8, 8),
                                                      cells_per_block=(2, 2), block_norm='L2-Hys',
                                                      visualize=True, transform_sqrt=True)
                                return hog_features
                            
                            def extract_glcm_features(img):
                                glcm = graycomatrix(img, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
                                features = [
                                    graycoprops(glcm, 'contrast')[0, 0],
                                    graycoprops(glcm, 'dissimilarity')[0, 0],
                                    graycoprops(glcm, 'homogeneity')[0, 0],
                                    graycoprops(glcm, 'energy')[0, 0],
                                    graycoprops(glcm, 'correlation')[0, 0]
                                ]
                                return features
                            
                            def extract_lbp_features(img):
                                lbp = local_binary_pattern(img, P=8, R=1, method='uniform')
                                (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
                                hist = hist.astype("float")
                                hist /= (hist.sum() + 1e-6)
                                return hist
                            
                            def extract_statistical_features(img):
                                mean = np.mean(img)
                                var = np.var(img)
                                skew = np.mean((img - mean)**3) / (np.std(img)**3 + 1e-6)
                                kurt = np.mean((img - mean)**4) / (np.std(img)**4 + 1e-6)
                                hist = np.histogram(img.ravel(), 256, [0,256])[0]
                                hist_norm = hist.astype("float") / (hist.sum() + 1e-6)
                                entropy = -np.sum(hist_norm * np.log2(hist_norm + 1e-6))
                                return [mean, var, skew, kurt, entropy]
                            
                            hog_f = extract_hog(img)
                            glcm_f = extract_glcm_features(img)
                            lbp_f = extract_lbp_features(img)
                            stat_f = extract_statistical_features(img)
                            
                            features = np.hstack([hog_f, glcm_f, lbp_f, stat_f])
                            features_2d = features.reshape(1, -1)
                            
                            # Scale and transform
                            scaled_features = pipeline['scaler'].transform(features_2d)
                            pca_features = pipeline['pca'].transform(scaled_features)
                            
                            # Predict
                            prediction_index = pipeline['model'].predict(pca_features)[0]
                            prediction_name = pipeline['label_encoder'].inverse_transform([prediction_index])[0]
                            
                            st.success(f"🎯 **Predicted Disease: {prediction_name}**")
                            st.info(f"Available Classes: {', '.join(pipeline['class_names'])}")
                    finally:
                        os.unlink(tmp_path)
        else:
            st.error("Failed to load model. Please check model files.")
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Make sure the model files exist in ML_project_sukhmanii/")
        import traceback
        st.code(traceback.format_exc())

if __name__ == "__main__":
    main()


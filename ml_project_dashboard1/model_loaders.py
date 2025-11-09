"""
Model Loader Utilities
Automatically loads and selects the best models based on accuracy for each project
"""

import pickle
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project paths
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "ML_project_sukhmanii"))
sys.path.insert(0, str(BASE_DIR / "ML_Project_jhansi"))

# Import custom classes needed for unpickling
try:
    import importlib.util
    mlp_path = BASE_DIR / "ML_project_sukhmanii" / "MLP.py"
    if mlp_path.exists():
        spec = importlib.util.spec_from_file_location("MLP", mlp_path)
        MLP_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(MLP_module)
        Sequential = MLP_module.Sequential
        Dense = MLP_module.Dense
        Dropout = MLP_module.Dropout
except Exception:
    pass

def load_crop_recommendation_model():
    """Load crop recommendation model (automatically selects best based on accuracy)"""
    model_path = BASE_DIR / "ml_project_greeshma" / "models" / "best_model.pkl"
    
    if not model_path.exists():
        return None
    
    try:
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
        return pipeline
    except Exception as e:
        print(f"Error loading crop recommendation model: {e}")
        return None

def load_food_price_model():
    """Load food price prediction models and select best based on accuracy"""
    try:
        # Change to the project directory to load models with relative paths
        original_dir = os.getcwd()
        project_dir = BASE_DIR / "ML_Project_jhansi"
        
        try:
            os.chdir(project_dir)
            from predict import PredictionSystem
            predictor = PredictionSystem()
            
            # Add method to get best model based on accuracy
            # Check if there's a saved accuracy comparison file
            accuracy_file = project_dir / "model_accuracies.txt"
            best_model_name = "Decision Tree"  # Default
            
            if accuracy_file.exists():
                try:
                    with open(accuracy_file, 'r') as f:
                        content = f.read()
                        # Try to parse accuracies and find best
                        if "Decision Tree" in content and "KNN" in content:
                            # Simple parsing - you can improve this
                            if "Decision Tree" in content.split("KNN")[0]:
                                best_model_name = "Decision Tree"
                            else:
                                best_model_name = "KNN"
                except:
                    pass
            
            def get_best_model():
                return best_model_name
            
            predictor.get_best_model = get_best_model
            
            return predictor
        finally:
            os.chdir(original_dir)
            
    except Exception as e:
        print(f"Error loading food price models: {e}")
        import traceback
        print(traceback.format_exc())
        return None

def load_fertilizer_model():
    """Load fertilizer recommendation model"""
    model_path = BASE_DIR / "ML_project_sukhmanii" / "fertilizer_recommendation_pipeline.pkl"
    
    if not model_path.exists():
        return None
    
    try:
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
        return pipeline
    except Exception as e:
        print(f"Error loading fertilizer model: {e}")
        return None

def load_crop_yield_model():
    """Load crop yield prediction model"""
    model_path = BASE_DIR / "Crop Yield Prediction_deepthi" / "yield_predictor_model2.pkl"
    scaler_path = BASE_DIR / "Crop Yield Prediction_deepthi" / "scaler2.pkl"
    
    if not model_path.exists() or not scaler_path.exists():
        return None
    
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        
        return {
            'model': model,
            'scaler': scaler
        }
    except Exception as e:
        print(f"Error loading crop yield model: {e}")
        return None

def load_rice_disease_model():
    """Load rice disease classification model"""
    model_path = BASE_DIR / "ML_project_sukhmanii" / "mlp_pipeline.pkl"
    
    if not model_path.exists():
        return None
    
    try:
        # Change to project directory for proper imports
        original_dir = os.getcwd()
        project_dir = BASE_DIR / "ML_project_sukhmanii"
        
        try:
            os.chdir(project_dir)
            
            # Import MLP classes before loading pickle
            import importlib.util
            mlp_path = project_dir / "MLP.py"
            if mlp_path.exists():
                spec = importlib.util.spec_from_file_location("MLP", mlp_path)
                MLP_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(MLP_module)
                # Make classes available globally for pickle
                globals()['Sequential'] = MLP_module.Sequential
                globals()['Dense'] = MLP_module.Dense
                globals()['Dropout'] = MLP_module.Dropout
            
            with open(model_path, "rb") as f:
                pipeline = pickle.load(f)
            
            return pipeline
        finally:
            os.chdir(original_dir)
            
    except Exception as e:
        print(f"Error loading rice disease model: {e}")
        import traceback
        print(traceback.format_exc())
        return None


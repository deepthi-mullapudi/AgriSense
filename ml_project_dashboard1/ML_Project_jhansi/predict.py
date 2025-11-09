import numpy as np
import pandas as pd
import pickle
from datetime import datetime

class PredictionSystem:
    def __init__(self):
        self.models = {}
        self.preprocessing = None
        self.load_trained_models()
    
    def load_trained_models(self):
        """Load all trained models and preprocessing objects"""
        print("="*60)
        print("LOADING TRAINED MODELS")
        print("="*60)
        
        try:
            # Load Decision Tree
            with open('decision_tree_model.pkl', 'rb') as f:
                self.models['Decision Tree'] = pickle.load(f)
                print("✓ Decision Tree model loaded")
            
            # Load KNN
            with open('knn_model.pkl', 'rb') as f:
                self.models['KNN'] = pickle.load(f)
                print("✓ KNN model loaded")
            
            # Load preprocessing
            with open('preprocessing.pkl', 'rb') as f:
                self.preprocessing = pickle.load(f)
                print("✓ Preprocessing objects loaded")
            
            print("\n✅ All models loaded successfully!")
            print(f"Available models: {list(self.models.keys())}")
            
        except FileNotFoundError as e:
            print(f"\n❌ Error: {e}")
            print("Make sure you've run the training pipeline first!")
            raise
    
    def preprocess_input(self, input_data):
        """Preprocess input data same as training"""
        # Convert to DataFrame
        df = pd.DataFrame([input_data])
        
        # Process date
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        
        # Encode categorical features
        for col in ['admin1', 'admin2', 'market', 'category', 'commodity', 'unit']:
            try:
                df[col + '_encoded'] = self.preprocessing['label_encoders'][col].transform(df[col].astype(str))
            except ValueError:
                print(f"⚠️ Warning: '{df[col].values[0]}' not seen during training for {col}")
                df[col + '_encoded'] = 0
        
        # Extract features in correct order
        X = df[self.preprocessing['feature_columns']].values
        
        # Scale features
        X_scaled = self.preprocessing['scaler'].transform(X)
        
        return X_scaled
    
    def predict_single(self, input_data, model_name='Decision Tree'):
        """Make prediction for single sample"""
        print("\n" + "="*60)
        print(f"MAKING PREDICTION - {model_name}")
        print("="*60)
        
        # Display input
        print("\n📋 INPUT DATA:")
        print("-" * 60)
        for key, value in input_data.items():
            print(f"  {key:15s}: {value}")
        
        # Preprocess
        X_scaled = self.preprocess_input(input_data)
        
        # Predict
        model = self.models[model_name]
        prediction = model.predict(X_scaled)[0]
        
        # Get category name
        categories = ['Low', 'Medium', 'High']
        category_name = categories[prediction]
        
        # Display results
        print("\n" + "🎯" + "="*58)
        print("PREDICTION RESULTS")
        print("="*60)
        print(f"\n  Model Used:       {model_name}")
        print(f"  Predicted Class:  {prediction}")
        print(f"  Category:         {category_name}")
        
        print(f"\n📊 PRICE RANGE INTERPRETATION:")
        print("-" * 60)
        print(f"  Low (0):    USD price < ${self.preprocessing['p33']:.4f}")
        print(f"  Medium (1): ${self.preprocessing['p33']:.4f} <= USD price < ${self.preprocessing['p67']:.4f}")
        print(f"  High (2):   USD price >= ${self.preprocessing['p67']:.4f}")
        
        print(f"\n✅ FINAL PREDICTION: This item is in the '{category_name}' price category")
        print("="*60)
        
        return prediction, category_name
    
    def predict_both_models(self, input_data):
        """Compare predictions from both models"""
        print("\n" + "🔥"*30)
        print("COMPARING BOTH MODELS")
        print("🔥"*30)
        
        results = {}
        
        for model_name in self.models.keys():
            prediction, category = self.predict_single(input_data, model_name)
            results[model_name] = {
                'prediction': prediction,
                'category': category
            }
        
        # Summary comparison
        print("\n" + "📊" + "="*58)
        print("COMPARISON SUMMARY")
        print("="*60)
        
        for model_name, result in results.items():
            print(f"\n  {model_name:15s}: {result['category']} ({result['prediction']})")
        
        # Agreement check
        predictions = [r['prediction'] for r in results.values()]
        if len(set(predictions)) == 1:
            print(f"\n✅ Both models AGREE: {results['Decision Tree']['category']}")
        else:
            print(f"\n⚠️ Models DISAGREE:")
            for model_name, result in results.items():
                print(f"     {model_name}: {result['category']}")
        
        print("="*60)
        
        return results
    
    def interactive_prediction(self):
        """Interactive prediction interface"""
        print("\n" + "🎮"*30)
        print("INTERACTIVE PREDICTION MODE")
        print("🎮"*30)
        
        print("\nEnter the details for prediction:")
        print("-" * 60)
        
        # Get input
        date = input("Date (YYYY-MM-DD) [default: 2024-01-15]: ").strip() or "2024-01-15"
        admin1 = input("State/Admin1 [default: Delhi]: ").strip() or "Delhi"
        admin2 = input("District/Admin2 [default: Delhi]: ").strip() or "Delhi"
        market = input("Market [default: Delhi]: ").strip() or "Delhi"
        latitude = float(input("Latitude [default: 28.666667]: ").strip() or "28.666667")
        longitude = float(input("Longitude [default: 77.216667]: ").strip() or "77.216667")
        category = input("Category [default: cereals and tubers]: ").strip() or "cereals and tubers"
        commodity = input("Commodity [default: Rice]: ").strip() or "Rice"
        unit = input("Unit [default: KG]: ").strip() or "KG"
        
        input_data = {
            'date': date,
            'admin1': admin1,
            'admin2': admin2,
            'market': market,
            'latitude': latitude,
            'longitude': longitude,
            'category': category,
            'commodity': commodity,
            'unit': unit
        }
        
        # Compare both models
        self.predict_both_models(input_data)
        
        # Ask for another
        print("\n" + "-"*60)
        again = input("\nMake another prediction? (yes/no): ").strip().lower()
        if again in ['yes', 'y']:
            self.interactive_prediction()
    
    def batch_predict(self, csv_path, output_path='predictions_output.csv'):
        """Predict for entire CSV file"""
        print("\n" + "📁"*30)
        print("BATCH PREDICTION MODE")
        print("📁"*30)
        
        # Load data
        print(f"\nLoading data from: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(df)} rows")
        
        # Predict with both models
        print("\nMaking predictions...")
        predictions_dt = []
        predictions_knn = []
        
        for idx, row in df.iterrows():
            input_data = row.to_dict()
            
            # Decision Tree
            X_scaled = self.preprocess_input(input_data)
            pred_dt = self.models['Decision Tree'].predict(X_scaled)[0]
            predictions_dt.append(pred_dt)
            
            # KNN
            pred_knn = self.models['KNN'].predict(X_scaled)[0]
            predictions_knn.append(pred_knn)
            
            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(df)} samples...")
        
        # Add predictions to dataframe
        categories = ['Low', 'Medium', 'High']
        df['prediction_dt'] = predictions_dt
        df['category_dt'] = [categories[p] for p in predictions_dt]
        df['prediction_knn'] = predictions_knn
        df['category_knn'] = [categories[p] for p in predictions_knn]
        df['models_agree'] = df['prediction_dt'] == df['prediction_knn']
        
        # Save
        df.to_csv(output_path, index=False)
        print(f"\n✅ Predictions saved to: {output_path}")
        
        # Summary
        print("\n" + "="*60)
        print("BATCH PREDICTION SUMMARY")
        print("="*60)
        print(f"\nTotal samples: {len(df)}")
        print(f"\nDecision Tree predictions:")
        print(df['category_dt'].value_counts())
        print(f"\nKNN predictions:")
        print(df['category_knn'].value_counts())
        print(f"\nModel agreement: {df['models_agree'].sum()} / {len(df)} ({df['models_agree'].mean()*100:.2f}%)")
        print("="*60)
        
        return df


def demo_predictions():
    """Run demo predictions with sample data"""
    predictor = PredictionSystem()
    
    print("\n" + "🎬"*30)
    print("RUNNING DEMO PREDICTIONS")
    print("🎬"*30)
    
    # Sample 1: Rice in Delhi
    print("\n" + "▶️"*30)
    print("SAMPLE 1: Rice in Delhi")
    print("▶️"*30)
    
    sample1 = {
        'date': '2024-01-15',
        'admin1': 'Delhi',
        'admin2': 'Delhi',
        'market': 'Delhi',
        'latitude': 28.666667,
        'longitude': 77.216667,
        'category': 'cereals and tubers',
        'commodity': 'Rice',
        'unit': 'KG'
    }
    
    predictor.predict_both_models(sample1)
    
    # Sample 2: Oil in Gujarat
    print("\n" + "▶️"*30)
    print("SAMPLE 2: Oil (mustard) in Ahmedabad")
    print("▶️"*30)
    
    sample2 = {
        'date': '2024-06-20',
        'admin1': 'Gujarat',
        'admin2': 'Ahmadabad',
        'market': 'Ahmedabad',
        'latitude': 23.033333,
        'longitude': 72.616667,
        'category': 'oil and fats',
        'commodity': 'Oil (mustard)',
        'unit': 'KG'
    }
    
    predictor.predict_both_models(sample2)
    
    # Sample 3: Sugar
    print("\n" + "▶️"*30)
    print("SAMPLE 3: Sugar in Mumbai")
    print("▶️"*30)
    
    sample3 = {
        'date': '2024-12-10',
        'admin1': 'Maharashtra',
        'admin2': 'Mumbai city',
        'market': 'Mumbai',
        'latitude': 19.076,
        'longitude': 72.877,
        'category': 'miscellaneous food',
        'commodity': 'Sugar',
        'unit': 'KG'
    }
    
    predictor.predict_both_models(sample3)


def main():
    """Main function with menu"""
    print("\n" + "🤖"*30)
    print("ML PREDICTION SYSTEM")
    print("🤖"*30)
    
    try:
        predictor = PredictionSystem()
        
        while True:
            print("\n" + "="*60)
            print("MENU - Choose an option:")
            print("="*60)
            print("1. Run Demo Predictions (3 samples)")
            print("2. Interactive Prediction (enter your own data)")
            print("3. Batch Prediction (from CSV file)")
            print("4. Single Prediction - Decision Tree only")
            print("5. Single Prediction - KNN only")
            print("6. Exit")
            print("="*60)
            
            choice = input("\nEnter your choice (1-6): ").strip()
            
            if choice == '1':
                demo_predictions()
            
            elif choice == '2':
                predictor.interactive_prediction()
            
            elif choice == '3':
                csv_path = input("Enter CSV file path: ").strip()
                output_path = input("Enter output file path [predictions_output.csv]: ").strip() or "predictions_output.csv"
                predictor.batch_predict(csv_path, output_path)
            
            elif choice == '4':
                # Quick single prediction with DT
                sample = {
                    'date': '2024-01-15',
                    'admin1': 'Delhi',
                    'admin2': 'Delhi',
                    'market': 'Delhi',
                    'latitude': 28.666667,
                    'longitude': 77.216667,
                    'category': 'cereals and tubers',
                    'commodity': 'Rice',
                    'unit': 'KG'
                }
                predictor.predict_single(sample, 'Decision Tree')
            
            elif choice == '5':
                # Quick single prediction with KNN
                sample = {
                    'date': '2024-01-15',
                    'admin1': 'Delhi',
                    'admin2': 'Delhi',
                    'market': 'Delhi',
                    'latitude': 28.666667,
                    'longitude': 77.216667,
                    'category': 'cereals and tubers',
                    'commodity': 'Rice',
                    'unit': 'KG'
                }
                predictor.predict_single(sample, 'KNN')
            
            elif choice == '6':
                print("\n👋 Thanks for using the prediction system!")
                break
            
            else:
                print("\n❌ Invalid choice. Please enter 1-6.")
    
    except FileNotFoundError:
        print("\n❌ ERROR: Model files not found!")
        print("Please run the training pipeline first:")
        print("  python main_pipeline.py")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")


if __name__ == "__main__":
    main()
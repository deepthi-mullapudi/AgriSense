import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import warnings
import pickle
warnings.filterwarnings('ignore')

# Import your custom classifiers
from decision_tree import DecisionTreeClassifier
from knn import KNeighborsClassifier

class MLPipeline:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.p33 = None
        self.p67 = None
        self.trained_models = {}
        
    def load_data(self):
        """Load the dataset"""
        print("="*50)
        print("STEP 1: LOADING DATA")
        print("="*50)
        self.df = pd.read_csv(self.data_path)
        
        # Remove header row if it contains metadata (starts with #)
        if self.df.iloc[0]['date'] == '#date' or str(self.df.iloc[0]['date']).startswith('#'):
            print("Removing metadata header row...")
            self.df = self.df.iloc[1:].reset_index(drop=True)
        
        # Convert numeric columns to proper types
        numeric_cols = ['latitude', 'longitude', 'price', 'usdprice']
        for col in numeric_cols:
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        
        # Drop rows with missing critical values
        print(f"Original shape: {self.df.shape}")
        self.df = self.df.dropna(subset=['usdprice', 'latitude', 'longitude'])
        print(f"After removing missing values: {self.df.shape}")
        
        print(f"Dataset loaded successfully!")
        print(f"\nFirst few rows:")
        print(self.df.head())
        print(f"\nColumn names: {list(self.df.columns)}")
        print(f"\nData types after conversion:")
        print(self.df.dtypes)
        return self.df
    
    def exploratory_analysis(self):
        """Perform EDA"""
        print("\n" + "="*50)
        print("STEP 2: EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
        print("\nData Types:")
        print(self.df.dtypes)
        
    def create_price_categories(self):
        """Create 3 price categories based on percentiles"""
        print("\n" + "="*50)
        print("STEP 3: CREATING PRICE CATEGORIES")
        print("="*50)
        
        # Use usdprice for classification (more stable than local currency)
        prices = self.df['usdprice']
        
        # Calculate percentiles
        self.p33 = prices.quantile(0.33)
        self.p67 = prices.quantile(0.67)
        
        print(f"\nPrice Distribution:")
        print(f"Min: ${prices.min():.4f}")
        print(f"33rd percentile: ${self.p33:.4f}")
        print(f"67th percentile: ${self.p67:.4f}")
        print(f"Max: ${prices.max():.4f}")
        
        # Create categories: 0=Low, 1=Medium, 2=High
        self.df['price_category'] = pd.cut(prices, 
                                            bins=[-np.inf, self.p33, self.p67, np.inf],
                                            labels=[0, 1, 2])
        
        print(f"\nPrice Categories Created:")
        print(f"Low (0): USD price < ${self.p33:.4f}")
        print(f"Medium (1): ${self.p33:.4f} <= USD price < ${self.p67:.4f}")
        print(f"High (2): USD price >= ${self.p67:.4f}")
        
        print(f"\nCategory Distribution:")
        print(self.df['price_category'].value_counts().sort_index())
        
        return self.df
    
    def visualize_data(self):
        """Create visualizations"""
        print("\n" + "="*50)
        print("STEP 4: DATA VISUALIZATION")
        print("="*50)
        
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Price distribution
        plt.subplot(3, 3, 1)
        plt.hist(self.df['usdprice'], bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('USD Price')
        plt.ylabel('Frequency')
        plt.title('Price Distribution')
        plt.grid(True, alpha=0.3)
        
        # 2. Category distribution
        plt.subplot(3, 3, 2)
        cat_counts = self.df['price_category'].value_counts().sort_index()
        plt.bar(['Low', 'Medium', 'High'], cat_counts.values, color=['green', 'orange', 'red'], alpha=0.7)
        plt.xlabel('Price Category')
        plt.ylabel('Count')
        plt.title('Price Category Distribution')
        plt.grid(True, alpha=0.3)
        
        # 3. Price by commodity
        plt.subplot(3, 3, 3)
        top_commodities = self.df['commodity'].value_counts().head(10).index
        commodity_prices = self.df[self.df['commodity'].isin(top_commodities)].groupby('commodity')['usdprice'].mean().sort_values()
        commodity_prices.plot(kind='barh', color='steelblue', alpha=0.7)
        plt.xlabel('Average USD Price')
        plt.title('Top 10 Commodities by Price')
        plt.grid(True, alpha=0.3)
        
        # 4. Price by category (commodity category)
        plt.subplot(3, 3, 4)
        category_prices = self.df.groupby('category')['usdprice'].mean().sort_values()
        category_prices.plot(kind='barh', color='coral', alpha=0.7)
        plt.xlabel('Average USD Price')
        plt.title('Price by Commodity Category')
        plt.grid(True, alpha=0.3)
        
        # 5. Price over time
        plt.subplot(3, 3, 5)
        self.df['date'] = pd.to_datetime(self.df['date'])
        time_prices = self.df.groupby(self.df['date'].dt.year)['usdprice'].mean()
        plt.plot(time_prices.index, time_prices.values, marker='o', linewidth=2, markersize=6)
        plt.xlabel('Year')
        plt.ylabel('Average USD Price')
        plt.title('Price Trend Over Time')
        plt.grid(True, alpha=0.3)
        
        # 6. Geographic distribution
        plt.subplot(3, 3, 6)
        state_counts = self.df['admin1'].value_counts().head(10)
        state_counts.plot(kind='bar', color='purple', alpha=0.7)
        plt.xlabel('State')
        plt.ylabel('Number of Records')
        plt.title('Top 10 States by Records')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # 7. Box plot by category
        plt.subplot(3, 3, 7)
        categories_to_plot = ['Low', 'Medium', 'High']
        data_to_plot = [self.df[self.df['price_category'] == i]['usdprice'].values for i in range(3)]
        plt.boxplot(data_to_plot, labels=categories_to_plot)
        plt.ylabel('USD Price')
        plt.title('Price Distribution by Category')
        plt.grid(True, alpha=0.3)
        
        # 8. Scatter plot - latitude vs price
        plt.subplot(3, 3, 8)
        colors = ['green', 'orange', 'red']
        for i, cat in enumerate(['Low', 'Medium', 'High']):
            data = self.df[self.df['price_category'] == i]
            plt.scatter(data['latitude'], data['usdprice'], alpha=0.5, s=10, 
                       c=colors[i], label=cat)
        plt.xlabel('Latitude')
        plt.ylabel('USD Price')
        plt.title('Geographic Price Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 9. Price by unit
        plt.subplot(3, 3, 9)
        unit_prices = self.df.groupby('unit')['usdprice'].mean().sort_values(ascending=False).head(10)
        unit_prices.plot(kind='barh', color='teal', alpha=0.7)
        plt.xlabel('Average USD Price')
        plt.title('Price by Unit')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')
        print("Visualization saved as 'data_visualization.png'")
        plt.show()
    
    def preprocess_data(self):
        """Preprocess the data"""
        print("\n" + "="*50)
        print("STEP 5: DATA PREPROCESSING")
        print("="*50)
        
        # Convert date to datetime and extract features
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df['year'] = self.df['date'].dt.year
        self.df['month'] = self.df['date'].dt.month
        self.df['day'] = self.df['date'].dt.day
        
        # Select features for modeling
        self.feature_columns = ['latitude', 'longitude', 'year', 'month', 'day']
        categorical_features = ['admin1', 'admin2', 'market', 'category', 'commodity', 'unit']
        
        # Encode categorical variables
        print("\nEncoding categorical variables...")
        for col in categorical_features:
            le = LabelEncoder()
            self.df[col + '_encoded'] = le.fit_transform(self.df[col].astype(str))
            self.label_encoders[col] = le
            self.feature_columns.append(col + '_encoded')
        
        # Prepare features and target
        X = self.df[self.feature_columns].values
        y = self.df['price_category'].values.astype(int)
        
        print(f"\nFeatures shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Feature columns: {self.feature_columns}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nTrain set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        print(f"Train label distribution: {np.bincount(self.y_train)}")
        print(f"Test label distribution: {np.bincount(self.y_test)}")
        
        # Scale features
        print("\nScaling features...")
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def compute_correlation_matrix(self):
        """Compute and visualize correlation matrix"""
        print("\n" + "="*50)
        print("STEP 6: CORRELATION ANALYSIS")
        print("="*50)
        
        # Select numeric columns for correlation
        numeric_cols = ['latitude', 'longitude', 'year', 'month', 'day', 
                       'admin1_encoded', 'admin2_encoded', 'market_encoded',
                       'category_encoded', 'commodity_encoded', 'unit_encoded',
                       'price', 'usdprice', 'price_category']
        
        corr_data = self.df[numeric_cols]
        correlation_matrix = corr_data.corr()
        
        # Visualize correlation matrix
        plt.figure(figsize=(14, 12))
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix of Features', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        print("Correlation matrix saved as 'correlation_matrix.png'")
        plt.show()
        
        # Print strongest correlations with target
        target_corr = correlation_matrix['price_category'].abs().sort_values(ascending=False)
        print("\nStrongest correlations with price_category:")
        print(target_corr[1:11])  # Top 10 (excluding itself)
        
        return correlation_matrix
    
    def train_models(self):
        """Train both classifiers"""
        print("\n" + "="*50)
        print("STEP 7: MODEL TRAINING")
        print("="*50)
        
        # 1. Train Decision Tree
        print("\n" + "-"*50)
        print("TRAINING DECISION TREE CLASSIFIER")
        print("-"*50)
        dt_model = DecisionTreeClassifier(max_depth=10, min_samples_split=20)
        dt_model.fit(self.X_train, self.y_train)
        self.trained_models['Decision Tree'] = dt_model
        print("✓ Decision Tree training completed!")
        
        # 2. Train KNN
        print("\n" + "-"*50)
        print("TRAINING KNN CLASSIFIER")
        print("-"*50)
        knn_model = KNeighborsClassifier(n_neighbors=5)
        knn_model.fit(self.X_train, self.y_train)
        self.trained_models['KNN'] = knn_model
        print("✓ KNN training completed!")
        
        return self.trained_models
    
    def test_models(self):
        """Test trained models on test set"""
        print("\n" + "="*50)
        print("STEP 8: MODEL TESTING")
        print("="*50)
        
        results = {}
        
        for model_name, model in self.trained_models.items():
            print(f"\n{'-'*50}")
            print(f"TESTING {model_name}")
            print(f"{'-'*50}")
            
            # Make predictions on test set
            predictions = model.predict(self.X_test)
            accuracy = np.mean(predictions == self.y_test)
            
            print(f"\nTest Set Performance:")
            print(f"Accuracy: {accuracy*100:.2f}%")
            print(f"\nClassification Report:")
            print(classification_report(self.y_test, predictions, 
                                       target_names=['Low', 'Medium', 'High'],
                                       digits=4))
            
            # Calculate per-class metrics
            cm = confusion_matrix(self.y_test, predictions)
            print(f"\nConfusion Matrix:")
            print(cm)
            
            results[model_name] = {
                'model': model,
                'predictions': predictions,
                'accuracy': accuracy,
                'confusion_matrix': cm
            }
        
        return results
    
    def predict_new_data(self, model_name, new_data_dict):
        """
        Make predictions on new/unseen data
        
        Parameters:
        -----------
        model_name : str
            Name of the model to use ('Decision Tree' or 'KNN')
        new_data_dict : dict
            Dictionary with keys matching the original columns
            Example: {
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
        
        Returns:
        --------
        prediction : int (0=Low, 1=Medium, 2=High)
        category_name : str ('Low', 'Medium', 'High')
        """
        print("\n" + "="*50)
        print("MAKING PREDICTION ON NEW DATA")
        print("="*50)
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(self.trained_models.keys())}")
        
        # Convert new data to DataFrame
        new_df = pd.DataFrame([new_data_dict])
        
        print("\nInput Data:")
        print(new_df.T)
        
        # Process the new data same as training data
        new_df['date'] = pd.to_datetime(new_df['date'])
        new_df['year'] = new_df['date'].dt.year
        new_df['month'] = new_df['date'].dt.month
        new_df['day'] = new_df['date'].dt.day
        
        # Encode categorical features
        for col in ['admin1', 'admin2', 'market', 'category', 'commodity', 'unit']:
            # Handle unseen categories
            try:
                new_df[col + '_encoded'] = self.label_encoders[col].transform(new_df[col].astype(str))
            except ValueError:
                # If category not seen during training, use most common category
                print(f"Warning: '{new_df[col].values[0]}' not seen in training for {col}, using fallback")
                new_df[col + '_encoded'] = 0
        
        # Extract features in correct order
        X_new = new_df[self.feature_columns].values
        
        # Scale features
        X_new_scaled = self.scaler.transform(X_new)
        
        # Make prediction
        model = self.trained_models[model_name]
        prediction = model.predict(X_new_scaled)[0]
        
        category_names = ['Low', 'Medium', 'High']
        category_name = category_names[prediction]
        
        print(f"\n{'='*50}")
        print(f"PREDICTION RESULT ({model_name})")
        print(f"{'='*50}")
        print(f"Predicted Category: {prediction} ({category_name})")
        print(f"\nPrice Range Interpretation:")
        print(f"  Low (0):    USD price < ${self.p33:.4f}")
        print(f"  Medium (1): ${self.p33:.4f} <= USD price < ${self.p67:.4f}")
        print(f"  High (2):   USD price >= ${self.p67:.4f}")
        print(f"\n✓ This commodity is predicted to be in the '{category_name}' price range")
        
        return prediction, category_name
    
    def predict_batch(self, model_name, csv_path):
        """
        Make predictions on a batch of new data from CSV
        
        Parameters:
        -----------
        model_name : str
            Name of the model to use
        csv_path : str
            Path to CSV file with new data
        
        Returns:
        --------
        predictions_df : DataFrame with original data + predictions
        """
        print("\n" + "="*50)
        print("BATCH PREDICTION")
        print("="*50)
        
        # Load new data
        new_data = pd.read_csv(csv_path)
        print(f"Loaded {len(new_data)} samples for prediction")
        
        predictions = []
        
        for idx, row in new_data.iterrows():
            data_dict = row.to_dict()
            pred, cat_name = self.predict_new_data(model_name, data_dict)
            predictions.append({'prediction': pred, 'category': cat_name})
            
            if (idx + 1) % 100 == 0:
                print(f"Processed {idx + 1}/{len(new_data)} samples...")
        
        # Add predictions to dataframe
        pred_df = pd.DataFrame(predictions)
        result_df = pd.concat([new_data, pred_df], axis=1)
        
        # Save results
        output_path = 'predictions_output.csv'
        result_df.to_csv(output_path, index=False)
        print(f"\n✓ Predictions saved to '{output_path}'")
        
        # Summary
        print(f"\nPrediction Summary:")
        print(result_df['category'].value_counts())
        
        return result_df
    
    def plot_confusion_matrices(self, results):
        """Plot confusion matrices for both models"""
        print("\n" + "="*50)
        print("STEP 9: CONFUSION MATRICES")
        print("="*50)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        for idx, (model_name, result) in enumerate(results.items()):
            cm = result['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Low', 'Medium', 'High'],
                       yticklabels=['Low', 'Medium', 'High'])
            axes[idx].set_title(f'{model_name}\nAccuracy: {result["accuracy"]*100:.2f}%', 
                              fontsize=12, pad=10)
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("Confusion matrices saved as 'confusion_matrices.png'")
        plt.show()
    
    def compare_models(self, results):
        """Compare model performance"""
        print("\n" + "="*50)
        print("STEP 10: MODEL COMPARISON")
        print("="*50)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = list(results.keys())
        accuracies = [results[m]['accuracy']*100 for m in models]
        
        bars = ax.bar(models, accuracies, color=['steelblue', 'coral'], alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylim([0, 100])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("Model comparison saved as 'model_comparison.png'")
        plt.show()
        
        # Print summary
        print("\nFinal Results Summary:")
        print("-" * 50)
        for model_name, result in results.items():
            print(f"{model_name}: {result['accuracy']*100:.2f}%")
        
        best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
        print(f"\nBest Model: {best_model[0]} with {best_model[1]['accuracy']*100:.2f}% accuracy")
    
    def save_models(self):
        """Save trained models and preprocessing objects"""
        print("\n" + "="*50)
        print("SAVING MODELS")
        print("="*50)
        
        # Save models
        for model_name, model in self.trained_models.items():
            filename = f"{model_name.lower().replace(' ', '_')}_model.pkl"
            with open(filename, 'wb') as f:
                pickle.dump(model, f)
            print(f"✓ Saved {model_name} to '{filename}'")
        
        # Save preprocessing objects
        preprocessing = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns,
            'p33': self.p33,
            'p67': self.p67
        }
        
        with open('preprocessing.pkl', 'wb') as f:
            pickle.dump(preprocessing, f)
        print("✓ Saved preprocessing objects to 'preprocessing.pkl'")
    
    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        print("\n" + "="*60)
        print("COMPLETE MACHINE LEARNING PIPELINE")
        print("COMMODITY PRICE CLASSIFICATION PROJECT")
        print("="*60)
        
        # Execute all steps
        self.load_data()
        self.exploratory_analysis()
        self.create_price_categories()
        self.visualize_data()
        self.preprocess_data()
        self.compute_correlation_matrix()
        self.train_models()
        results = self.test_models()
        self.plot_confusion_matrices(results)
        self.compare_models(results)
        self.save_models()
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nGenerated Files:")
        print("1. data_visualization.png")
        print("2. correlation_matrix.png")
        print("3. confusion_matrices.png")
        print("4. model_comparison.png")
        print("5. decision_tree_model.pkl")
        print("6. knn_model.pkl")
        print("7. preprocessing.pkl")
        
        return results


if __name__ == "__main__":
    # ========================================
    # PHASE 1: TRAIN AND TEST
    # ========================================
    pipeline = MLPipeline('wfp_food_prices_ind.csv')  # Replace with your CSV file path
    results = pipeline.run_complete_pipeline()
    
    # ========================================
    # PHASE 2: PREDICTIONS ON NEW DATA
    # ========================================
    
    print("\n\n" + "="*60)
    print("DEMONSTRATION: PREDICTIONS ON NEW DATA")
    print("="*60)
    
    # Example 1: Single prediction
    print("\n--- Example 1: Single Prediction ---")
    new_sample = {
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
    
    # Predict using Decision Tree
    pred_dt, cat_dt = pipeline.predict_new_data('Decision Tree', new_sample)
    
    # Predict using KNN
    pred_knn, cat_knn = pipeline.predict_new_data('KNN', new_sample)
    
    # Example 2: Multiple predictions
    print("\n--- Example 2: Multiple Predictions ---")
    
    samples = [
        {
            'date': '2024-06-20',
            'admin1': 'Gujarat',
            'admin2': 'Ahmadabad',
            'market': 'Ahmedabad',
            'latitude': 23.033333,
            'longitude': 72.616667,
            'category': 'oil and fats',
            'commodity': 'Oil (mustard)',
            'unit': 'KG'
        },
        {
            'date': '2024-12-10',
            'admin1': 'Maharashtra',
            'admin2': 'Mumbai',
            'market': 'Mumbai',
            'latitude': 19.076,
            'longitude': 72.877,
            'category': 'miscellaneous food',
            'commodity': 'Sugar',
            'unit': 'KG'
        }
    ]
    
    for i, sample in enumerate(samples, 1):
        print(f"\n{'*'*40}")
        print(f"Sample {i}:")
        pred, cat = pipeline.predict_new_data('Decision Tree', sample)
    
    # Example 3: Batch prediction (if you have a new CSV file)
    # Uncomment the line below if you have a CSV file with new data
    # predictions_df = pipeline.predict_batch('Decision Tree', 'new_data.csv')
    
    print("\n\n" + "="*60)
    print("ALL OPERATIONS COMPLETED!")
    print("="*60)
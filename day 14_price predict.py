import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class VehiclePriceMLModel:
    def __init__(self):
        self.trained_model = None
        self.feature_scaler = StandardScaler()
        self.encoders = {}
        self.input_features = []
        self.cat_cols = ['make', 'model', 'fuel', 'transmission', 'trim', 'body', 
                        'exterior_color', 'interior_color', 'drivetrain']
        self.num_cols = ['year', 'cylinders', 'mileage', 'doors']
        
    def load_dataset(self, file_path):
        """Load vehicle dataset and perform initial analysis"""
        print(f"Dataset loading initiated...")
        self.data = pd.read_csv( "C:\\Users\\PC\\OneDrive\\Desktop\\tr103 vehicle price predict\\dataset.csv")
        
        print(f"Data dimensions: {self.data.shape}")
        print("\n=== Data Overview ===")
        print(self.data.info())
        
        print("\n=== Numerical Summary ===")
        print(self.data.describe())
        
        print("\n=== Null Value Count ===")
        null_counts = self.data.isnull().sum()
        print(null_counts[null_counts > 0])
        
        # Generate visualizations
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        axes[0,0].hist(self.data['price'], bins=40, color='skyblue', alpha=0.8)
        axes[0,0].set_title('Vehicle Price Distribution')
        axes[0,0].set_xlabel('Price ($)')
        
        axes[0,1].scatter(self.data['year'], self.data['price'], alpha=0.5, color='orange')
        axes[0,1].set_title('Year vs Price Correlation')
        axes[0,1].set_xlabel('Manufacturing Year')
        
        axes[1,0].scatter(self.data['mileage'], self.data['price'], alpha=0.5, color='green')
        axes[1,0].set_title('Mileage vs Price Relationship')
        axes[1,0].set_xlabel('Vehicle Mileage')
        
        popular_brands = self.data['make'].value_counts().head(8)
        axes[1,1].bar(popular_brands.index, popular_brands.values, color='purple', alpha=0.7)
        axes[1,1].set_title('Popular Vehicle Brands')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        return self.data
    
    def data_preparation(self):
        """Clean and prepare dataset for ML training"""
        print("\n=== Data Preparation Phase ===")
        
        processed_data = self.data.copy()
        
        # Handle missing numerical values
        num_imputer = SimpleImputer(strategy='median')
        for feature in self.num_cols:
            if feature in processed_data.columns:
                processed_data[feature] = num_imputer.fit_transform(processed_data[[feature]]).flatten()
        
        # Handle missing categorical values
        cat_imputer = SimpleImputer(strategy='most_frequent')
        for feature in self.cat_cols:
            if feature in processed_data.columns:
                processed_data[feature] = cat_imputer.fit_transform(processed_data[[feature]]).flatten()
        
        # Feature engineering from engine specification
        if 'engine' in processed_data.columns:
            processed_data['engine_capacity'] = processed_data['engine'].str.extract('(\d+\.?\d*)').astype(float)
            processed_data['engine_capacity'].fillna(processed_data['engine_capacity'].median(), inplace=True)
            self.num_cols.append('engine_capacity')
        
        # Calculate vehicle age
        current_year = 2024
        processed_data['vehicle_age'] = current_year - processed_data['year']
        self.num_cols.append('vehicle_age')
        
        # Transform categorical data to numerical
        for feature in self.cat_cols:
            if feature in processed_data.columns:
                encoder = LabelEncoder()
                processed_data[feature + '_coded'] = encoder.fit_transform(processed_data[feature].astype(str))
                self.encoders[feature] = encoder
        
        # Construct feature matrix
        selected_features = []
        
        # Add encoded categorical features
        for feature in self.cat_cols:
            if feature in processed_data.columns:
                selected_features.append(feature + '_coded')
        
        # Add numerical features
        for feature in self.num_cols:
            if feature in processed_data.columns:
                selected_features.append(feature)
        
        self.input_features = selected_features
        feature_matrix = processed_data[selected_features]
        target_values = processed_data['price']
        
        # Outlier removal using statistical approach
        z_threshold = 3
        target_zscore = np.abs((target_values - target_values.mean()) / target_values.std())
        valid_indices = target_zscore < z_threshold
        feature_matrix = feature_matrix[valid_indices]
        target_values = target_values[valid_indices]
        
        print(f"Total features utilized: {len(selected_features)}")
        print(f"Final dataset size: {len(feature_matrix)}")
        
        return feature_matrix, target_values
    
    def model_training(self, features, targets):
        """Train and evaluate different ML algorithms"""
        print("\n=== Model Training Process ===")
        
        # Data splitting (65% train, 35% test)
        X_train, X_test, y_train, y_test = train_test_split(
            features, targets, test_size=0.35, random_state=123
        )
        
        # Feature scaling
        X_train_normalized = self.feature_scaler.fit_transform(X_train)
        X_test_normalized = self.feature_scaler.transform(X_test)
        
        # Algorithm comparison
        algorithms = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=123, n_jobs=-1),
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=123),
            'LinearRegression': LinearRegression()
        }
        
        optimal_model = None
        highest_score = 0
        performance_metrics = {}
        
        for algo_name, algorithm in algorithms.items():
            print(f"\nTraining {algo_name} model...")
            
            # Model fitting and prediction
            if algo_name == 'LinearRegression':
                algorithm.fit(X_train_normalized, y_train)
                predictions = algorithm.predict(X_test_normalized)
            else:
                algorithm.fit(X_train, y_train)
                predictions = algorithm.predict(X_test)
            
            # Performance evaluation
            r2_metric = r2_score(y_test, predictions)
            rmse_metric = np.sqrt(mean_squared_error(y_test, predictions))
            mae_metric = mean_absolute_error(y_test, predictions)
            
            performance_metrics[algo_name] = {
                'algorithm': algorithm,
                'r2_score': r2_metric,
                'rmse': rmse_metric,
                'mae': mae_metric,
                'accuracy_percent': r2_metric * 100
            }
            
            print(f"R² Coefficient: {r2_metric:.4f}")
            print(f"RMSE: ${rmse_metric:,.2f}")
            print(f"MAE: ${mae_metric:,.2f}")
            print(f"Model Accuracy: {r2_metric*100:.2f}%")
            
            if r2_metric > highest_score:
                highest_score = r2_metric
                optimal_model = algorithm
                self.trained_model = algorithm
        
        # Store evaluation data
        self.test_features = X_test
        self.test_targets = y_test
        self.test_features_normalized = X_test_normalized
        
        print(f"\n=== Optimal Model Selection ===")
        best_algo_name = [name for name, metrics in performance_metrics.items() 
                         if metrics['r2_score'] == highest_score][0]
        print(f"Selected Algorithm: {best_algo_name}")
        print(f"Achieved Accuracy: {highest_score*100:.2f}%")
        
        return performance_metrics
    
    def visualize_performance(self):
        """Generate model performance visualizations"""
        if self.trained_model is None:
            print("Model not trained yet!")
            return
        
        # Generate predictions for visualization
        if isinstance(self.trained_model, LinearRegression):
            test_predictions = self.trained_model.predict(self.test_features_normalized)
        else:
            test_predictions = self.trained_model.predict(self.test_features)
        
        plt.figure(figsize=(12, 5))
        
        # Prediction accuracy plot
        plt.subplot(1, 2, 1)
        plt.scatter(self.test_targets, test_predictions, alpha=0.6, color='coral')
        perfect_line = [self.test_targets.min(), self.test_targets.max()]
        plt.plot(perfect_line, perfect_line, 'r--', linewidth=2)
        plt.xlabel('Actual Vehicle Price')
        plt.ylabel('Predicted Vehicle Price')
        plt.title('Prediction Accuracy Visualization')
        
        # Error distribution plot
        plt.subplot(1, 2, 2)
        prediction_errors = self.test_targets - test_predictions
        plt.scatter(test_predictions, prediction_errors, alpha=0.6, color='lightblue')
        plt.axhline(y=0, color='red', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Prediction Errors')
        plt.title('Error Distribution Analysis')
        
        plt.tight_layout()
        plt.show()
        
        # Feature importance visualization
        if hasattr(self.trained_model, 'feature_importances_'):
            plt.figure(figsize=(10, 6))
            importance_data = pd.DataFrame({
                'features': self.input_features,
                'importance_score': self.trained_model.feature_importances_
            }).sort_values('importance_score', ascending=False)
            
            plt.bar(importance_data['features'][:12], importance_data['importance_score'][:12], 
                   color='teal', alpha=0.8)
            plt.title('Feature Importance Ranking')
            plt.xlabel('Vehicle Features')
            plt.ylabel('Importance Score')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
    
    def predict_vehicle_price(self, vehicle_specs):
        """Generate price prediction for individual vehicle"""
        if self.trained_model is None:
            print("Model requires training first!")
            return None
        
        # Convert input to DataFrame
        input_df = pd.DataFrame([vehicle_specs])
        
        # Data processing for prediction
        processed_input = input_df.copy()
        
        # Handle missing numerical features
        for col in self.num_cols:
            if col not in processed_input.columns:
                if col == 'vehicle_age':
                    processed_input[col] = 2024 - processed_input.get('year', 2015)
                elif col == 'engine_capacity':
                    processed_input[col] = 2.5  # default engine size
                else:
                    processed_input[col] = 0
        
        # Calculate vehicle age
        if 'year' in processed_input.columns:
            processed_input['vehicle_age'] = 2024 - processed_input['year']
        
        # Extract engine capacity if available
        if 'engine' in processed_input.columns:
            capacity = pd.to_numeric(processed_input['engine'].str.extract('(\d+\.?\d*)')[0], errors='coerce')
            processed_input['engine_capacity'] = capacity.fillna(2.5)
        
        # Encode categorical features
        for col in self.cat_cols:
            if col in processed_input.columns:
                if col in self.encoders:
                    encoder = self.encoders[col]
                    try:
                        processed_input[col + '_coded'] = encoder.transform(processed_input[col].astype(str))
                    except ValueError:
                        # Handle unknown categories
                        processed_input[col + '_coded'] = 0
                else:
                    processed_input[col + '_coded'] = 0
            else:
                processed_input[col + '_coded'] = 0
        
        # Prepare prediction input
        prediction_input = processed_input[self.input_features].fillna(0)
        
        # Generate prediction
        if isinstance(self.trained_model, LinearRegression):
            scaled_input = self.feature_scaler.transform(prediction_input)
            price_prediction = self.trained_model.predict(scaled_input)[0]
        else:
            price_prediction = self.trained_model.predict(prediction_input)[0]
        
        return max(0, price_prediction)  # Ensure positive price
    
    def interactive_price_prediction(self):
        """Interactive system for price prediction"""
        print("\n=== Vehicle Price Prediction Interface ===")
        print("Provide vehicle specifications for price estimation:")
        
        vehicle_info = {}
        
        # Collect user inputs
        vehicle_info['name'] = input("Vehicle Name (optional): ") or "Generic Vehicle"
        vehicle_info['make'] = input("Manufacturer (Toyota, Ford, etc.): ") or "Toyota"
        vehicle_info['model'] = input("Model Name (Camry, Explorer, etc.): ") or "Camry"
        vehicle_info['year'] = int(input("Manufacturing Year: ") or 2020)
        vehicle_info['mileage'] = int(input("Total Mileage: ") or 45000)
        vehicle_info['cylinders'] = int(input("Engine Cylinders (4, 6, 8): ") or 4)
        vehicle_info['fuel'] = input("Fuel Type (Gasoline/Diesel/Electric): ") or "Gasoline"
        vehicle_info['transmission'] = input("Transmission Type (Automatic/Manual): ") or "Automatic"
        vehicle_info['body'] = input("Body Type (SUV/Sedan/Truck): ") or "Sedan"
        vehicle_info['doors'] = int(input("Door Count: ") or 4)
        vehicle_info['drivetrain'] = input("Drive Type (AWD/FWD/RWD): ") or "FWD"
        vehicle_info['trim'] = input("Trim Level: ") or "Standard"
        vehicle_info['exterior_color'] = input("External Color: ") or "White"
        vehicle_info['interior_color'] = input("Internal Color: ") or "Black"
        vehicle_info['engine'] = input("Engine Details (2.0L I4): ") or "2.0L I4"
        
        # Calculate prediction
        estimated_price = self.predict_vehicle_price(vehicle_info)
        
        if estimated_price:
            print(f"\n=== Price Estimation Result ===")
            print(f"Estimated Vehicle Price: ${estimated_price:,.2f}")
        else:
            print("Unable to generate prediction!")

def execute_prediction_system():
    # Initialize prediction system
    price_predictor = VehiclePriceMLModel()
    
    # Get dataset file path
    dataset_path = input("Specify vehicle dataset CSV file path: ")
    
    try:
        # Load and analyze dataset
        dataset = price_predictor.load_dataset(dataset_path)
        
        # Prepare data for training
        features, targets = price_predictor.data_preparation()
        
        # Train ML models
        model_results = price_predictor.model_training(features, targets)
        
        # Visualize results
        price_predictor.visualize_performance()
        
        # Verify accuracy requirement
        maximum_accuracy = max([result['accuracy_percent'] for result in model_results.values()])
        if maximum_accuracy >= 80:
            print(f"\n SUCCESS: Model accuracy {maximum_accuracy:.2f}% meets requirement (≥80%)")
        else:
            print(f"\n NOTICE: Model accuracy {maximum_accuracy:.2f}% below target (80%)")
            print("Consider additional feature engineering or data collection")
        
        # Interactive prediction loop
        while True:
            user_choice = input("\nPredict vehicle price? (y/n): ").strip().lower()
            if user_choice == 'y':
                price_predictor.interactive_price_prediction()
            elif user_choice == 'n':
                print("Thank you for using the prediction system!")
                break
            else:
                print("Please enter 'y' for yes or 'n' for no")
        
    except FileNotFoundError:
        print(f"Error: Dataset file '{dataset_path}' not found. Verify file path.")
    except Exception as error:
        print(f"System Error: {str(error)}")

if __name__ == "__main__":
    execute_prediction_system()


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """
    Load and preprocess the heart disease dataset
    Replace 'dataset.csv' with your actual file path in VS Code
    """
    # Load the dataset 
    df = pd.read_csv("C:\\Users\\PC\\OneDrive\\Desktop\\tr103 -heart disease project\\heart_dataset.csv")  # Update this path for your VS Code environment
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print("\nDataset info:")
    print(df.info())
    print("\nFirst few rows:")
    print(df.head())
    
    # Check for missing values
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # Handle missing values if any (replace with median for numerical columns)
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].median(), inplace=True)
    
    return df

def train_models(X_train, X_test, y_train, y_test):
    """
    Train multiple models and return the best one
    """
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    # Scale features for models that need it
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nTraining and evaluating models:")
    print("-" * 50)
    
    for name, model in models.items():
        if name in ['Logistic Regression', 'SVM']:
            # Use scaled data for these models
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            # Use original data for Random Forest
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"{name} Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name
            if name in ['Logistic Regression', 'SVM']:
                best_scaler = scaler
            else:
                best_scaler = None
    
    print(f"\nBest Model: {best_model_name} with accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    return best_model, best_scaler, best_model_name, best_accuracy

def get_user_input():
    """
    Get manual input from user for all features
    """
    print("\n" + "="*60)
    print("HEART DISEASE PREDICTION - PATIENT DATA INPUT")
    print("="*60)
    
    print("\nPlease enter the following patient information:")
    
    # Age
    while True:
        try:
            age = int(input("\n1. Age (years, e.g., 45): "))
            if 1 <= age <= 120:
                break
            else:
                print("Please enter a valid age between 1 and 120")
        except ValueError:
            print("Please enter a valid number")
    
    # Sex
    while True:
        try:
            print("\n2. Sex:")
            print("   0 = Female")
            print("   1 = Male")
            sex = int(input("   Enter choice (0 or 1): "))
            if sex in [0, 1]:
                break
            else:
                print("Please enter 0 for Female or 1 for Male")
        except ValueError:
            print("Please enter a valid number")
    
    # Chest Pain Type
    while True:
        try:
            print("\n3. Chest Pain Type:")
            print("   1 = Typical angina")
            print("   2 = Atypical angina") 
            print("   3 = Non-anginal pain")
            print("   4 = Asymptomatic")
            chest_pain = int(input("   Enter choice (1-4): "))
            if chest_pain in [1, 2, 3, 4]:
                break
            else:
                print("Please enter a number between 1 and 4")
        except ValueError:
            print("Please enter a valid number")
    
    # Resting Blood Pressure
    while True:
        try:
            resting_bp = int(input("\n4. Resting Blood Pressure (mmHg, e.g., 120): "))
            if 80 <= resting_bp <= 250:
                break
            else:
                print("Please enter a valid blood pressure between 80 and 250 mmHg")
        except ValueError:
            print("Please enter a valid number")
    
    # Cholesterol
    while True:
        try:
            cholesterol = int(input("\n5. Cholesterol level (mg/dl, e.g., 200): "))
            if 0 <= cholesterol <= 600:
                break
            else:
                print("Please enter a valid cholesterol level between 0 and 600 mg/dl")
        except ValueError:
            print("Please enter a valid number")
    
    # Fasting Blood Sugar
    while True:
        try:
            print("\n6. Fasting Blood Sugar > 120 mg/dl:")
            print("   0 = No (≤ 120 mg/dl)")
            print("   1 = Yes (> 120 mg/dl)")
            fasting_bs = int(input("   Enter choice (0 or 1): "))
            if fasting_bs in [0, 1]:
                break
            else:
                print("Please enter 0 or 1")
        except ValueError:
            print("Please enter a valid number")
    
    # Resting ECG
    while True:
        try:
            print("\n7. Resting ECG:")
            print("   0 = Normal")
            print("   1 = ST-T wave abnormality")
            print("   2 = Left ventricular hypertrophy")
            resting_ecg = int(input("   Enter choice (0-2): "))
            if resting_ecg in [0, 1, 2]:
                break
            else:
                print("Please enter a number between 0 and 2")
        except ValueError:
            print("Please enter a valid number")
    
    # Max Heart Rate
    while True:
        try:
            max_hr = int(input("\n8. Maximum Heart Rate achieved (bpm, e.g., 150): "))
            if 60 <= max_hr <= 220:
                break
            else:
                print("Please enter a valid heart rate between 60 and 220 bpm")
        except ValueError:
            print("Please enter a valid number")
    
    # Exercise Induced Angina
    while True:
        try:
            print("\n9. Exercise Induced Angina:")
            print("   0 = No")
            print("   1 = Yes")
            exercise_angina = int(input("   Enter choice (0 or 1): "))
            if exercise_angina in [0, 1]:
                break
            else:
                print("Please enter 0 or 1")
        except ValueError:
            print("Please enter a valid number")
    
    # Oldpeak
    while True:
        try:
            oldpeak = float(input("\n10. Oldpeak (ST depression, e.g., 1.5): "))
            if -5.0 <= oldpeak <= 10.0:
                break
            else:
                print("Please enter a valid oldpeak value between -5.0 and 10.0")
        except ValueError:
            print("Please enter a valid number")
    
    # ST Slope
    while True:
        try:
            print("\n11. ST Slope:")
            print("    1 = Upsloping")
            print("    2 = Flat") 
            print("    3 = Downsloping")
            st_slope = int(input("    Enter choice (1-3): "))
            if st_slope in [1, 2, 3]:
                break
            else:
                print("Please enter a number between 1 and 3")
        except ValueError:
            print("Please enter a valid number")
    
    # Create input array
    user_data = np.array([[age, sex, chest_pain, resting_bp, cholesterol, 
                          fasting_bs, resting_ecg, max_hr, exercise_angina, 
                          oldpeak, st_slope]])
    
    return user_data

def make_prediction(model, scaler, user_data, model_name):
    """
    Make prediction on user input data
    """
    # Scale data if needed
    if scaler is not None:
        user_data_scaled = scaler.transform(user_data)
        prediction = model.predict(user_data_scaled)[0]
        probability = model.predict_proba(user_data_scaled)[0]
    else:
        prediction = model.predict(user_data)[0]
        probability = model.predict_proba(user_data)[0]
    
    # Get probability percentages
    prob_no_disease = probability[0] * 100
    prob_disease = probability[1] * 100
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    print(f"\nModel Used: {model_name}")
    print(f"Probability of NO Heart Disease: {prob_no_disease:.2f}%")
    print(f"Probability of Heart Disease: {prob_disease:.2f}%")
    
    if prediction == 1:
        print(f"\n PREDICTION: YES - Heart Disease Detected")
        print(" RECOMMENDATION: Please consult a cardiologist immediately!")
    else:
        print(f"\n PREDICTION: NO - No Heart Disease Detected")
        print(" RECOMMENDATION: Maintain healthy lifestyle and regular check-ups!")
    
    return prediction

def main():
    """
    Main function to run the heart disease prediction system
    """
    print("="*60)
    print("HEART DISEASE PREDICTION SYSTEM")
    print("="*60)
    
    try:
        # Load and preprocess data
        df = load_and_preprocess_data()
        
        # Prepare features and target
        feature_columns = ['age', 'sex', 'chest pain type', 'resting bp s', 'cholesterol',
                          'fasting blood sugar', 'resting ecg', 'max heart rate',
                          'exercise angina', 'oldpeak', 'ST slope']
        
        X = df[feature_columns]
        y = df['target']
        
        print(f"\nFeatures used: {len(feature_columns)} features")
        print(f"Target distribution:")
        print(f"No Heart Disease (0): {(y==0).sum()} patients")
        print(f"Heart Disease (1): {(y==1).sum()} patients")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nTraining set size: {X_train.shape[0]} samples")
        print(f"Testing set size: {X_test.shape[0]} samples")
        
        # Train models
        best_model, best_scaler, best_model_name, best_accuracy = train_models(
            X_train, X_test, y_train, y_test
        )
        
        # Check if accuracy meets requirement
        if best_accuracy >= 0.80:
            print(f"\n SUCCESS: Model accuracy ({best_accuracy*100:.2f}%) meets the 80% requirement!")
        else:
            print(f"\n WARNING: Model accuracy ({best_accuracy*100:.2f}%) is below 80% requirement.")
        
        # Get detailed classification report
        if best_scaler is not None:
            X_test_processed = best_scaler.transform(X_test)
        else:
            X_test_processed = X_test
        
        y_pred = best_model.predict(X_test_processed)
        
        print(f"\nDetailed Classification Report:")
        print("-" * 40)
        print(classification_report(y_test, y_pred, 
                                  target_names=['No Heart Disease', 'Heart Disease']))
        
        # Interactive prediction loop
        while True:
            print("\n" + "="*60)
            choice = input("Do you want to make a prediction for a new patient? (y/n): ").lower()
            
            if choice == 'y' or choice == 'yes':
                user_data = get_user_input()
                prediction = make_prediction(best_model, best_scaler, user_data, best_model_name)
                
            elif choice == 'n' or choice == 'no':
                print("\nThank you for using the Heart Disease Prediction System!")
                break
            else:
                print("Please enter 'y' for yes or 'n' for no.")
    
    except FileNotFoundError:
        print("ERROR: dataset.csv file not found!")
        print("Please make sure the CSV file is in the same directory as this script.")
        print("Update the file path in the load_and_preprocess_data() function if needed.")
    
    except Exception as e:
        print(f"ERROR: {str(e)}")
        print("Please check your data and try again.")

# Run the program
if __name__ == "__main__":
    main()
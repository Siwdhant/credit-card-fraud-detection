# Credit Card Fraud Detection using Machine Learning
# Complete implementation with multiple algorithms

# Step 1: Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("CREDIT CARD FRAUD DETECTION SYSTEM")
print("=" * 60)

# Step 2: Load the dataset
print("\nStep 2: Loading the dataset...")
try:
    data = pd.read_csv('/content/cdd.csv')
    print(f"Dataset loaded successfully!")
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(f"\nClass distribution:")
    print(data['Class'].value_counts())
    print(f"Fraud percentage: {(data['Class'].sum() / len(data)) * 100:.2f}%")
except FileNotFoundError:
    print("Error: 'cdd.csv' file not found. Please ensure the dataset is in the same directory.")
    exit()

# Step 3: Data preprocessing and splitting
print("\nStep 3: Preprocessing and splitting the data...")
X = data.drop('Class', axis=1)
y = data['Class']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# Step 4: Standardize the features
print("\nStep 4: Standardizing the features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Feature standardization completed.")

# Dictionary to store model results
model_results = {}

print("\n" + "=" * 60)
print("TRAINING AND EVALUATING MODELS")
print("=" * 60)

# Step 5: Random Forest Model
print("\nStep 5: Training Random Forest Model...")
random_forest_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
random_forest_model.fit(X_train, y_train)
y_pred_rf = random_forest_model.predict(X_test)

accuracy_rf = accuracy_score(y_test, y_pred_rf)
conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)
classification_rep_rf = classification_report(y_test, y_pred_rf)

model_results['Random Forest'] = accuracy_rf

print("Random Forest Model Results:")
print(f"Accuracy: {accuracy_rf:.4f}")
print(f"Confusion Matrix:\n{conf_matrix_rf}")
print(f"Classification Report:\n{classification_rep_rf}")
print("-" * 50)

# Step 6: Logistic Regression Model
print("\nStep 6: Training Logistic Regression Model...")
logistic_regression_model = LogisticRegression(random_state=42, max_iter=1000)
logistic_regression_model.fit(X_train_scaled, y_train)
y_pred_lr = logistic_regression_model.predict(X_test_scaled)

accuracy_lr = accuracy_score(y_test, y_pred_lr)
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)
classification_rep_lr = classification_report(y_test, y_pred_lr)

model_results['Logistic Regression'] = accuracy_lr

print("Logistic Regression Model Results:")
print(f"Accuracy: {accuracy_lr:.4f}")
print(f"Confusion Matrix:\n{conf_matrix_lr}")
print(f"Classification Report:\n{classification_rep_lr}")
print("-" * 50)

# Step 7: Decision Tree Model
print("\nStep 7: Training Decision Tree Model...")
decision_tree_model = DecisionTreeClassifier(random_state=42, max_depth=10)
decision_tree_model.fit(X_train, y_train)
y_pred_dt = decision_tree_model.predict(X_test)

accuracy_dt = accuracy_score(y_test, y_pred_dt)
conf_matrix_dt = confusion_matrix(y_test, y_pred_dt)
classification_rep_dt = classification_report(y_test, y_pred_dt)

model_results['Decision Tree'] = accuracy_dt

print("Decision Tree Model Results:")
print(f"Accuracy: {accuracy_dt:.4f}")
print(f"Confusion Matrix:\n{conf_matrix_dt}")
print(f"Classification Report:\n{classification_rep_dt}")
print("-" * 50)

# Step 8: Support Vector Machine (SVM) Model
print("\nStep 8: Training SVM Model...")
svm_model = SVC(random_state=42, kernel='rbf', probability=True)
svm_model.fit(X_train_scaled, y_train)
y_pred_svm = svm_model.predict(X_test_scaled)

accuracy_svm = accuracy_score(y_test, y_pred_svm)
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)
classification_rep_svm = classification_report(y_test, y_pred_svm)

model_results['SVM'] = accuracy_svm

print("Support Vector Machine (SVM) Model Results:")
print(f"Accuracy: {accuracy_svm:.4f}")
print(f"Confusion Matrix:\n{conf_matrix_svm}")
print(f"Classification Report:\n{classification_rep_svm}")
print("-" * 50)

# Step 9: K-Nearest Neighbors (KNN) Model
print("\nStep 9: Training KNN Model...")
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)

accuracy_knn = accuracy_score(y_test, y_pred_knn)
conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)
classification_rep_knn = classification_report(y_test, y_pred_knn)

model_results['KNN'] = accuracy_knn

print("K-Nearest Neighbors (KNN) Model Results:")
print(f"Accuracy: {accuracy_knn:.4f}")
print(f"Confusion Matrix:\n{conf_matrix_knn}")
print(f"Classification Report:\n{classification_rep_knn}")
print("-" * 50)

# Model Comparison
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print("Model\t\t\tAccuracy")
print("-" * 40)
for model, accuracy in sorted(model_results.items(), key=lambda x: x[1], reverse=True):
    print(f"{model:<20}\t{accuracy:.4f}")

# Find best model
best_model_name = max(model_results, key=model_results.get)
print(f"\nBest performing model: {best_model_name} with accuracy: {model_results[best_model_name]:.4f}")

# Step 10: User Input Prediction
print("\n" + "=" * 60)
print("FRAUD PREDICTION SYSTEM")
print("=" * 60)

def predict_fraud():
    print("\nPlease enter values for the features to predict fraud:")
    feature_names = X.columns.tolist()
    user_input = []
    
    print(f"\nYou need to enter {len(feature_names)} feature values:")
    print("(You can use sample values or actual transaction data)")
    
    try:
        for i, feature in enumerate(feature_names):
            value = float(input(f"Enter value for {feature} ({i+1}/{len(feature_names)}): "))
            user_input.append(value)
        
        # Scale the input if using scaled models
        user_input_scaled = scaler.transform([user_input])
        
        # Get predictions from all models
        predictions = {}
        predictions['Random Forest'] = random_forest_model.predict([user_input])[0]
        predictions['Logistic Regression'] = logistic_regression_model.predict(user_input_scaled)[0]
        predictions['Decision Tree'] = decision_tree_model.predict([user_input])[0]
        predictions['SVM'] = svm_model.predict(user_input_scaled)[0]
        predictions['KNN'] = knn_model.predict(user_input_scaled)[0]
        
        print("\n" + "=" * 50)
        print("PREDICTION RESULTS")
        print("=" * 50)
        
        fraud_count = sum(predictions.values())
        total_models = len(predictions)
        
        for model, prediction in predictions.items():
            status = "FRAUD" if prediction == 1 else "NORMAL"
            print(f"{model:<20}: {status}")
        
        print(f"\nConsensus: {fraud_count}/{total_models} models predict FRAUD")
        
        if fraud_count >= total_models // 2 + 1:
            print("⚠️  WARNING: This transaction is likely FRAUDULENT!")
        else:
            print("✅ This transaction appears to be NORMAL.")
            
        # Get probability from Random Forest (best model typically)
        if hasattr(random_forest_model, 'predict_proba'):
            fraud_probability = random_forest_model.predict_proba([user_input])[0][1]
            print(f"\nFraud probability (Random Forest): {fraud_probability:.2%}")
        
    except ValueError:
        print("Error: Please enter valid numeric values.")
    except Exception as e:
        print(f"An error occurred: {e}")

# Sample prediction example
print("\nWould you like to:")
print("1. Make a prediction with your own data")
print("2. See a sample prediction")
print("3. Exit")

choice = input("\nEnter your choice (1/2/3): ")

if choice == '1':
    predict_fraud()
elif choice == '2':
    print("\nRunning sample prediction with synthetic data...")
    # Create sample data (you can modify these values)
    sample_data = [0.5] * len(X.columns)  # Sample values
    sample_scaled = scaler.transform([sample_data])
    
    sample_prediction = random_forest_model.predict([sample_data])[0]
    sample_probability = random_forest_model.predict_proba([sample_data])[0][1]
    
    print(f"Sample prediction: {'FRAUD' if sample_prediction == 1 else 'NORMAL'}")
    print(f"Fraud probability: {sample_probability:.2%}")
elif choice == '3':
    print("Thank you for using the Credit Card Fraud Detection System!")
else:
    print("Invalid choice. Exiting...")

print("\n" + "=" * 60)
print("PROGRAM COMPLETED")
print("=" * 60)
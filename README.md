# Loan Status Prediction

A supervised machine learning model to predict loan approval status using Support Vector Machine (SVM).

## 📊 Accuracy
- **Test Accuracy: 83.33%**
- Training Accuracy: 79.86%

## 🛠️ Technologies Used
- Python
- Scikit-learn (SVM)
- Pandas, NumPy
- Seaborn, Matplotlib

## 📁 Dataset
The dataset contains 614 loan records with features like Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, and Property_Area.

## 🔍 Project Highlights
- Preprocessed data by handling missing values and encoding categorical features
- Applied SVM classification with linear kernel
- Conducted exploratory data analysis using Seaborn and Matplotlib
- Performed feature engineering and data transformation
- Visualized trends and correlations to support data-driven insights

## 🚀 How to Run
```bash
pip install numpy pandas scikit-learn seaborn matplotlib
python loan_status_prediction.py
```

## 📈 Model Details
- Algorithm: Support Vector Machine (SVM) with linear kernel
- Train/Test Split: 90/10
- Features: 11 input features after preprocessing

# ⚽ FIFA 23 Player Overall Rating and Position Prediction Using Machine Learning

An AI-powered football player analysis application that predicts a player's **Overall Rating** and **Playing Position** using Machine Learning models, then generates a FIFA-style player card.

## 🚀 Project Overview

Football Moneyball uses FIFA player attributes to build machine learning models for three main tasks:

- **Regression:** Predicting the player's Overall Rating.
- **Classification:** Predicting the player's Playing Position.
- **Clustering:** Grouping players based on their performance attributes using K-Means.

The project also includes an interactive Streamlit application where users can enter player information and generate a personalized FIFA-style player card.

## 🎯 Main Features

- Predict player Overall Rating using an ANN Regressor.
- Predict player Position using an ANN Classifier.
- Generate an interactive FIFA-inspired player card.
- Customize player information and performance attributes.
- Apply the same preprocessing steps used during model training.
- Display player attributes in an easy-to-understand visual format.

## 🧠 Machine Learning Models

### Regression
- Linear Regression
- Decision Tree Regressor
- Artificial Neural Network (ANN) Regressor

**Best Model:** ANN Regressor  
**R² Score:** 96.51%

### Classification
- Logistic Regression
- Support Vector Machine (SVM)
- Naive Bayes
- Decision Tree Classifier
- Artificial Neural Network (ANN) Classifier

**Best Model:** ANN Classifier  
**Accuracy:** 72.93%  
**F1 Score:** 71.09%

### Clustering
- K-Means Clustering
- Elbow Method for selecting the number of clusters
- Comparison between generated clusters and original player positions

**Selected K:** 4

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Category Encoders
- Joblib
- Streamlit

## 📂 Project Structure

```text
Football-Moneyball/
│
├── app.py
├── football_moneyball.pkl
├── README.md
├── requirements.txt
└── .gitignore
```

The trained model artifact contains the prediction models and preprocessing objects required by the application.

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/eslamahned/Football-Moneyball-AI-Player-Card.git
```

### 2. Navigate to the Project Folder

```bash
cd Football-Moneyball-AI-Player-Card
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🎮 How It Works

1. Enter the player's name and club.
2. Select the player's preferred foot.
3. Enter physical and technical attributes.
4. Click **Generate Player Card**.
5. The trained ANN models predict the player's Overall Rating and Position.
6. View the generated FIFA-style player card.

## 📊 Model Performance

| Task | Best Model | Performance |
|---|---|---:|
| Regression | ANN Regressor | R² = 96.51% |
| Classification | ANN Classifier | Accuracy = 72.93% |
| Clustering | K-Means | K = 4 |

## 👨‍💻 Author

**Eslam Ahmed**

AI & Machine Learning Engineer

GitHub: [@eslamahned](https://github.com/eslamahned)

---

*Football Moneyball – Turning Football Data into Intelligent Player Insights.* ⚽


import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# 1. Load the dataset
train_data = pd.read_csv('train.csv')

# 2. Advanced Feature Engineering
# Extracting Titles from names (Mr, Mrs, Miss, etc.)
train_data['Title'] = train_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
train_data['Title'] = train_data['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
train_data['Title'] = train_data['Title'].replace('Mlle', 'Miss')
train_data['Title'] = train_data['Title'].replace('Ms', 'Miss')
train_data['Title'] = train_data['Title'].replace('Mme', 'Mrs')

# Calculate Family Size
train_data['FamilySize'] = train_data['SibSp'] + train_data['Parch'] + 1

# Handling missing values for Age
train_data['Age'] = train_data['Age'].fillna(train_data['Age'].median())

# 3. Select Features for the model
features = ["Pclass", "Sex", "Age", "FamilySize", "Title", "Fare"]
X = pd.get_dummies(train_data[features])
y = train_data["Survived"]

# 4. Random Forest Classifier Configuration
model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=1)
model.fit(X, y)

# 5. Output Final Accuracy
accuracy = round(model.score(X, y) * 100, 2)
print(f"\n🔥 Master Level AI Model!")
print(f"Final Accuracy: {accuracy}%")

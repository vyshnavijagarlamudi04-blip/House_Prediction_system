# Step 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Generate Synthetic Dataset
np.random.seed(42)
N = 500

df = pd.DataFrame({
    'area': np.random.normal(1200, 400, N).clip(300, 5000).round(0),
    'bedrooms': np.random.choice([1,2,3,4,5], N, p=[0.1,0.25,0.4,0.2,0.05]),
    'bathrooms': np.random.choice([1.0,1.5,2.0,2.5,3.0], N),
    'lot_size': np.random.normal(6000, 2000, N).clip(500,20000).round(0),
    'year_built': np.random.randint(1950, 2021, N),
    'distance_to_city': np.random.exponential(5, N).round(2),
    'neighborhood': np.random.choice(['North','South','East','West','Central'], N),
    'has_garage': np.random.choice([0,1], N, p=[0.3,0.7]),
    'condition': np.random.choice([2,3,4,5], N, p=[0.1,0.6,0.25,0.05])
})

# Step 3: Feature Engineering
df['age'] = 2025 - df['year_built']

# Step 4: Create target variable 'price'
df['price'] = (
    df['area']*70 + df['bedrooms']*5000 + df['bathrooms']*3000 +
    df['has_garage']*8000 - df['distance_to_city']*1000 +
    df['lot_size']*2 + df['condition']*1000 +
    np.random.normal(0, 15000, N)
).round(0).clip(10000)

# Step 5: One-Hot Encoding for neighborhood
df = pd.get_dummies(df, columns=['neighborhood'], drop_first=True)

# Step 6: Prepare features and target
X = df.drop(columns=['price', 'year_built'])
y = df['price']

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train RandomForest Regressor
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Step 9: Evaluate Model
y_pred = model.predict(X_test)
print("Model Evaluation:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Step 10: Take User Input
print("\nEnter details of the house to predict its price:")
area = float(input("Area (sq.ft): "))
bedrooms = int(input("Bedrooms: "))
bathrooms = float(input("Bathrooms (e.g., 1.5): "))
lot_size = float(input("Lot Size (sq.ft): "))
distance_to_city = float(input("Distance to city (km): "))
has_garage = int(input("Has garage? (0 = No, 1 = Yes): "))
condition = int(input("Condition (2-5): "))
age = int(input("Age of house (years): "))
neighborhood = input("Neighborhood (North, South, East, West, Central): ").capitalize()

# Step 11: Prepare user input as dataframe
neighborhood_cols = [col for col in X.columns if col.startswith('neighborhood_')]
user_data = {
    'area':[area],
    'bedrooms':[bedrooms],
    'bathrooms':[bathrooms],
    'lot_size':[lot_size],
    'distance_to_city':[distance_to_city],
    'has_garage':[has_garage],
    'condition':[condition],
    'age':[age]
}

# Add neighborhood one-hot encoding
for col in neighborhood_cols:
    user_data[col] = [1 if col == f'neighborhood_{neighborhood}' else 0]

# Convert to DataFrame
user_df = pd.DataFrame(user_data)

# Ensure the columns order matches the training data
user_df = user_df[X.columns]

# Step 12: Predict price for user input
predicted_price = model.predict(user_df)
print("\nPredicted Price for the House:", round(predicted_price[0], 2))

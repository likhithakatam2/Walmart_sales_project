import pandas as pd
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "walmart.csv"

df = pd.read_csv(DATA_PATH)

print(df.head())


print(df.shape)
print(df.columns)
print(df.dtypes)


# Check missing values
print(df.isnull().sum())



# Outlier analysis for Weekly Sales
Q1 = df['Weekly_Sales'].quantile(0.25)
Q3 = df['Weekly_Sales'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(df['Weekly_Sales'] < lower_bound) | (df['Weekly_Sales'] > upper_bound)]
print("Number of outliers in Weekly_Sales:", outliers.shape[0])



# Removing outliers
df = df[(df['Weekly_Sales'] >= lower_bound) & (df['Weekly_Sales'] <= upper_bound)]



# Correlation between Unemployment and Weekly Sales
correlation = df['Weekly_Sales'].corr(df['Unemployment'])
print("Correlation between Weekly Sales and Unemployment:", correlation)



# Average sales per store
store_sales = df.groupby('Store')['Weekly_Sales'].mean()

# Stores with lowest average sales
worst_stores = store_sales.sort_values().head()
print("Stores suffering the most (lowest avg sales):")
print(worst_stores)



# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Extract month and year
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

# Monthly average sales
monthly_sales = df.groupby('Month')['Weekly_Sales'].mean()
print("Average Monthly Sales:")
print(monthly_sales)




# Correlation between Temperature and Weekly Sales
temp_corr = df['Weekly_Sales'].corr(df['Temperature'])
print("Correlation between Weekly Sales and Temperature:", temp_corr)


4# Correlation between CPI and Weekly Sales
cpi_corr = df['Weekly_Sales'].corr(df['CPI'])
print("Correlation between Weekly Sales and CPI:", cpi_corr)




# Store-wise average CPI and sales
store_cpi_sales = df.groupby('Store')[['Weekly_Sales', 'CPI']].mean()
print("Store-wise average Weekly Sales and CPI:")
print(store_cpi_sales.head())



# Top performing stores based on average weekly sales
top_stores = df.groupby('Store')['Weekly_Sales'].mean().sort_values(ascending=False)

print("Top 5 Performing Stores:")
print(top_stores.head())


# Worst performing store
worst_store = df.groupby('Store')['Weekly_Sales'].mean().sort_values().head(1)
print("Worst Performing Store:")
print(worst_store)




# Difference between highest and lowest performing stores
highest_sales = top_stores.iloc[0]
lowest_sales = worst_store.iloc[0]

difference = highest_sales - lowest_sales
print("Difference between highest and lowest average weekly sales:", difference)




from sklearn.linear_model import LinearRegression
import numpy as np



# Convert Date to ordinal (numeric)
df['Date_ordinal'] = df['Date'].map(pd.Timestamp.toordinal)



# Select one store (example: Store 1)
store_id = 1
store_df = df[df['Store'] == store_id]

X = store_df[['Date_ordinal']]
y = store_df['Weekly_Sales']

model = LinearRegression()
model.fit(X, y)

# Get last date
last_date = store_df['Date'].max()

# Create future dates (next 12 weeks)
future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, 13)]
future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)

# Predict sales
forecast_sales = model.predict(future_ordinals)

# Display forecast
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Predicted_Weekly_Sales': forecast_sales
})

print("12-Week Sales Forecast for Store", store_id)
print(forecast_df)



4# Save forecast output to CSV
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

output_dir = BASE_DIR / "output"
output_dir.mkdir(exist_ok=True)

forecast_df.to_csv(output_dir / "forecast_store_1.csv", index=False)
print("Forecast saved successfully in output folder")

print("Forecast saved to output/forecast_store_1.csv")




from sklearn.linear_model import LinearRegression
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
output_dir = BASE_DIR / "output"
output_dir.mkdir(exist_ok=True)

all_store_forecasts = []

for store_id in df['Store'].unique():
    store_df = df[df['Store'] == store_id]

    X = store_df[['Date_ordinal']]
    y = store_df['Weekly_Sales']

    model = LinearRegression()
    model.fit(X, y)

    last_date = store_df['Date'].max()
    future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, 13)]
    future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)

    predictions = model.predict(future_ordinals)

    temp_df = pd.DataFrame({
        'Store': store_id,
        'Date': future_dates,
        'Predicted_Weekly_Sales': predictions
    })

    all_store_forecasts.append(temp_df)

# Combine all stores
final_forecast = pd.concat(all_store_forecasts, ignore_index=True)

# Save result
final_forecast.to_csv(output_dir / "forecast_all_stores_12_weeks.csv", index=False)
print("Forecast for all stores saved successfully")




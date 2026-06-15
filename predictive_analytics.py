import pandas as pd
from sklearn.linear_model import LinearRegression

# CSV file read pannudhu
data = pd.read_csv("sales.csv")

# Input and Output select pannudhu
X = data[['Advertising']]
y = data['Sales']

# Model create pannudhu
model = LinearRegression()
model.fit(X, y)

# Future prediction
future_sales = model.predict(pd.DataFrame([[100]], columns=['Advertising']))

# Result print pannudhu
print("Predicted Sales:", future_sales[0])
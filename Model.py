import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


def main():
    data = pd.read_csv('dataset.csv')
    print("Dataset:\n", data, "\n")

    X = data[['Hours Studied']]
    y = data['Marks Obtained']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Predicted Marks:", y_pred)
    print("Actual Marks:", list(y_test))

    plt.scatter(X, y, color='blue')
    plt.plot(X, model.predict(X), color='red')
    plt.title("Study Hours vs Marks")
    plt.xlabel("Hours Studied")
    plt.ylabel("Marks Obtained")
    plt.show()


    hours = 4
    predicted_score = model.predict([[hours]])[0]
    print(f"📈 Predicted score for {hours} hours of study: {predicted_score:.2f}")


if __name__ == "__main__":
    main()

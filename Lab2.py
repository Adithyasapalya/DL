import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)

print("Shape of X:", X.shape)  
print("Shape of y:", y.shape)   
print("First 5 samples of X:\n", X[:5])
print("First 5 labels of y:\n", y[:5])

plt.scatter(X[:,0], X[:,1], c=y, cmap=plt.cm.Set1, edgecolor="k")
plt.title("make_moons raw dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Dense(32, activation='relu', input_shape=(2,)),  
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')                   
])

model.compile(optimizer=Adam(), loss='binary_crossentropy',
              metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=50,
                    batch_size=32, verbose=0)

train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

print("Training accuracy:", round(train_acc, 3))
print("Test accuracy:", round(test_acc, 3))

xx, yy = np.meshgrid(
    np.linspace(X[:,0].min()-0.5, X[:,0].max()+0.5, 200),
    np.linspace(X[:,1].min()-0.5, X[:,1].max()+0.5, 200)
)
Z = model.predict(scaler.transform(np.c_[xx.ravel(), yy.ravel()]))
Z = (Z > 0.5).astype(int).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X[:,0], X[:,1], c=y, cmap=plt.cm.Set1, edgecolor="k")
plt.title("Decision Boundary of DNN with Dense Layers")
plt.show()
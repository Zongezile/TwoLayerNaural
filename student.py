import numpy as np
import pandas as pd
import os
import requests
from matplotlib import pyplot as plt
from  numpy import ndarray
from sklearn.metrics import accuracy_score
from tqdm import tqdm


def scale(train: ndarray, test: ndarray):
    max_x = train.max()
    x_train_scaled = train / max_x
    x_test_scaled = test / max_x
    return x_train_scaled, x_test_scaled


def one_hot(data: np.ndarray) -> np.ndarray:
    y_train = np.zeros((data.size, data.max() + 1))
    rows = np.arange(data.size)
    y_train[rows, data] = 1
    return y_train


def xavier(n_in: int, n_out: int) -> np.ndarray:
    limit = np.sqrt(6 / (n_in + n_out))
    return np.random.uniform(-limit, limit, (n_in, n_out))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def mse(y_pred, y_true): # funkcja straty / błędu / E
    return np.mean((y_pred - y_true) ** 2)


def gradient(y_pred, y_true):
    return 2 * (y_pred - y_true)


def sigmoid_derivative(s): # for gradient
    return s * (1 - s)


class OneLayerNeural:
    def __init__(self, n_features: int, n_classes: int):
        self.n_features = n_features
        self.n_classes = n_classes
        self.weights = xavier(n_features, n_classes)
        self.biases = xavier(1, n_classes)
        self.output = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.weights + self.biases # mnożenie macierzy
        self.output = sigmoid(z)
        return self.output

    def backprop(self, X: np.ndarray, y_true, alpha: float):
        n_samples = X.shape[0]
        dE_dy_pred = gradient(self.output, y_true) / n_samples
        sigmoid_grad = sigmoid_derivative(self.output)
        delta = dE_dy_pred * sigmoid_grad
        dE_dw = X.T @ delta
        dE_db = np.sum(delta, axis=0, keepdims=True)

        self.weights -= alpha * dE_dw
        self.biases -= alpha * dE_db


class TwoLayerNeural:
    def __init__(self, n_features, n_hidden, n_classes):
        self.n_features = n_features
        self.n_hidden = n_hidden
        self.n_classes = n_classes

        self.W1 = xavier(n_features, n_hidden)
        self.b1 = xavier(1, n_hidden)

        self.W2 = xavier(n_hidden, n_classes)
        self.b2 = xavier(1, n_classes)

        # Miejsca do przechowania aktywacji dla backprop
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.output = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        # warstwa ukryta
        self.z1 = X @ self.W1 + self.b1  # (n_samples, n_hidden)
        self.a1 = sigmoid(self.z1)  # (n_samples, n_hidden)

        # warstwa wyjściowa
        self.z2 = self.a1 @ self.W2 + self.b2  # (n_samples, n_classes)
        self.output = sigmoid(self.z2)  # (n_samples, n_classes)

        return self.output

    def backprop(self, X: np.ndarray, y_true: np.ndarray, alpha: float):
        n = X.shape[0]

        dL_dy = gradient(self.output, y_true) / n  # (n, n_classes)
        dsig2 = sigmoid_derivative(self.output)  # (n, n_classes) -> s*(1-s)
        dL_dz2 = dL_dy * dsig2  # (n, n_classes)

        dW2 = self.a1.T @ dL_dz2  # (n_hidden, n_classes)
        db2 = np.sum(dL_dz2, axis=0, keepdims=True)  # (1, n_classes)

        #  warstwa ukryta
        dL_da1 = dL_dz2 @ self.W2.T  # (n, n_hidden)
        dsig1 = sigmoid_derivative(self.a1)  # (n, n_hidden)
        dL_dz1 = dL_da1 * dsig1  # (n, n_hidden)

        dW1 = X.T @ dL_dz1  # (n_features, n_hidden)
        db1 = np.sum(dL_dz1, axis=0, keepdims=True)  # (1, n_hidden)

        self.W2 -= alpha * dW2
        self.b2 -= alpha * db2
        self.W1 -= alpha * dW1
        self.b1 -= alpha * db1


def epoch(model, alpha, X_train, y_train):
    model.forward(X_train)
    model.backprop(X_train, y_train, alpha)
    y_pred = model.forward(X_train)
    loss = mse(y_pred, y_train)
    return float(loss)


def accuracy(model, X_test, y_test):
    y_pred = model.forward(X_test)
    y_pred_labels = np.argmax(y_pred, axis=1)
    y_true_labels = np.argmax(y_test, axis=1)
    score = accuracy_score(y_true_labels, y_pred_labels)
    return float(score)


def plot(loss_history: list, accuracy_history: list, filename='plot'):
    n_epochs = len(loss_history)

    plt.figure(figsize=(20, 10))
    plt.subplot(1, 2, 1)
    plt.plot(loss_history)

    plt.xlabel('Epoch number')
    plt.ylabel('Loss')
    plt.xticks(np.arange(0, n_epochs, 4))
    plt.title('Loss on train dataframe from epoch')
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.plot(accuracy_history)

    plt.xlabel('Epoch number')
    plt.ylabel('Accuracy')
    plt.xticks(np.arange(0, n_epochs, 4))
    plt.title('Accuracy on test dataframe from epoch')
    plt.grid()

    plt.savefig(f'{filename}.png')
    plt.show()


if __name__ == '__main__':

    if not os.path.exists('../Data'):
        os.mkdir('../Data')

    # Download data if it is unavailable.
    if ('fashion-mnist_train.csv' not in os.listdir('../Data') and
            'fashion-mnist_test.csv' not in os.listdir('../Data')):
        print('Train dataset loading.')
        url = "https://www.dropbox.com/s/5vg67ndkth17mvc/fashion-mnist_train.csv?dl=1"
        r = requests.get(url, allow_redirects=True)
        open('../Data/fashion-mnist_train.csv', 'wb').write(r.content)
        print('Loaded.')

        print('Test dataset loading.')
        url = "https://www.dropbox.com/s/9bj5a14unl5os6a/fashion-mnist_test.csv?dl=1"
        r = requests.get(url, allow_redirects=True)
        open('../Data/fashion-mnist_test.csv', 'wb').write(r.content)
        print('Loaded.')

    raw_train = pd.read_csv('../Data/fashion-mnist_train.csv')
    raw_test = pd.read_csv('../Data/fashion-mnist_test.csv')

    X_train = raw_train[raw_train.columns[1:]].values
    X_test = raw_test[raw_test.columns[1:]].values

    y_train = one_hot(raw_train['label'].values)
    y_test = one_hot(raw_test['label'].values)

    train_normalized, test_normalized = scale(X_train, X_test)

    n_features = X_train.shape[1]
    n_classes = 10
    n_hidden = 64
    model = TwoLayerNeural(n_features, n_hidden, n_classes)

    loss_history = []
    accuracy_history = []
    n_epochs = 20
    batch_size = 100
    alpha = 0.5

    '''
    for ep in range(n_epochs):
        loss = 0
        for i in tqdm(range(0, len(train_normalized), batch_size),
                      desc=f"Epoch {ep + 1}/{n_epochs}", leave=False):
            X_batch = train_normalized[i:i + batch_size]
            y_batch = y_train[i:i + batch_size]
            batch_loss = epoch(model, alpha, X_batch, y_batch)
            loss += batch_loss

        acc = accuracy(model, test_normalized, y_test)
        loss_history.append(round(loss, 1))
        accuracy_history.append(acc)
    '''
    for ep in range(n_epochs):
        loss = 0
        for i in range(0, len(train_normalized), batch_size):
            X_batch = train_normalized[i:i + batch_size]
            y_batch = y_train[i:i + batch_size]
            loss += epoch(model, alpha, X_batch, y_batch)

        acc = accuracy(model, test_normalized, y_test)
        loss_history.append(round(loss, 4))
        accuracy_history.append(round(acc, 4))


    plot(loss_history, accuracy_history)
    print(accuracy_history)
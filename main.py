from typing import Literal

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import seaborn as sns
from numpy import dtype, float64, ndarray
from typing import Literal, Sequence


# The activation function that calculates the y_predicted
def a(z: float) -> Literal[0] | Literal[1]:
    return 0 if z < 0 else 1


# Error function
def e(y: int, y_predicted: int) -> int:
    return y - y_predicted


# Update weight function
def update_w(w: float, x: float, alpha: float, e: int) -> float:
    if e == 0:
        return w
    if e == 1 or e == -1:
        return w + alpha * e * x

    raise Exception("e must be either -1, 0, or 1")


# Update bias function
def update_b(b: float, alpha: float, e: int) -> float:
    return update_w(b, 1, alpha, e)


def calc_metrics_df(y_true, y_predicted, pos_label):
    accuracy = accuracy_score(
        y_true,
        y_predicted,
    )
    precision = precision_score(
        y_true, y_predicted, pos_label=pos_label, zero_division=0
    )
    recall = recall_score(y_true, y_predicted, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_true, y_predicted, pos_label=pos_label, zero_division=0)

    return pd.DataFrame(
        [accuracy, precision, recall, f1],
        columns=["Score (0-1)"],
        index=["Accuracy", "Precision", "Recall", "F1-Score"],
    )


def plot_conf_matrix(
    y_true,
    y_predicted,
    labels,
    display_labels,
    title="Confusion Matrix",
    ax: None | Axes = None,
):
    conf_matrix = confusion_matrix(y_true, y_predicted, labels=labels)
    xlabel = "Predicted Values"
    ylabel = "Actual Values"

    sns.heatmap(
        conf_matrix,
        cbar=False,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        ax=ax,
    ).xaxis.set_label_position("top")

    if ax is not None:
        ax.set_title(title, pad=20)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(bottom=False, labelbottom=False, top=True, labeltop=True)
    else:
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tick_params(bottom=False, labelbottom=False, top=True, labeltop=True)

    plt.tight_layout()


class Perceptron:
    learning_rate: float
    epochs: int
    initial_bias: float
    initial_weights: ndarray[tuple[int], dtype[float64]] | None = None
    random_state: int | None = None
    weights_: ndarray[tuple[int], dtype[float64]] | None = None
    bias_: float | None = None
    needed_epochs_: int | None = None

    def __init__(
        self,
        learning_rate=0.1,
        epochs=100,
        initial_bias=0,
        initial_weights: (
            ndarray[tuple[int], dtype[float64]] | Sequence[float] | None
        ) = None,
        random_state: int | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.initial_bias = initial_bias
        self.random_state = random_state
        if initial_weights is not None:
            self.initial_weights = np.array(initial_weights)

    def fit(
        self,
        X: ndarray[tuple[int, int], dtype[float64]],
        y: ndarray[tuple[int], dtype[float64]],
    ) -> None:
        if self.initial_weights is not None and X.shape[1] != self.initial_weights.size:
            raise Exception(
                "The number of weights must be equal to the number of the passed features"
            )

        if self.initial_weights is not None:
            weights = self.initial_weights

        else:
            rng = np.random.default_rng(self.random_state)
            self.initial_weights = rng.random(X.shape[1])
            weights = self.initial_weights

        bias = self.initial_bias
        self.needed_epochs_ = 0

        for _ in range(1, self.epochs + 1):
            self.needed_epochs_ += 1
            total_errors = 0

            for j, row in enumerate(X):
                y_predicted = self._a(np.dot(weights, row) + bias)
                error = self._e(y[j], y_predicted)

                if error != 0:
                    total_errors += 1
                    weights = self._update_ws(weights, row, error)
                    bias = self._update_b(bias, error)

            if total_errors == 0:
                break

        # Store the learned weights
        self.weights_ = weights
        self.bias_ = bias

    def predict(
        self, X: ndarray[tuple[int, int], dtype[float64]]
    ) -> ndarray[tuple[int], dtype[float64]]:
        if self.weights_ is None or self.bias_ is None:
            raise Exception("The Perceptron has not been fitted yet")

        # ! Did a mistake here by not calling the activation function which calculates the predicted value
        # return np.dot(X, self.weights_) + self.bias_

        a_vectorized = np.vectorize(self._a)

        return a_vectorized((np.dot(X, self.weights_) + self.bias_))

    def get_params(self):
        return {
            "weights_": self.weights_,
            "bias_": self.bias_,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "needed_epochs_": self.needed_epochs_,
        }

    # The step activation function
    def _a(self, z: float) -> Literal[0] | Literal[1]:
        return 0 if z < 0 else 1

    # Error function
    def _e(self, y: int, y_predicted: int) -> int:
        return y - y_predicted

    # Update weight function
    def _update_ws(
        self,
        W: ndarray[tuple[int], dtype[float64]],
        X_coords: ndarray[tuple[int], dtype[float64]],
        e: int,
    ) -> ndarray[tuple[int], dtype[float64]]:
        if e == 0:
            return W
        if e == 1 or e == -1:
            return W + self.learning_rate * e * X_coords

        raise Exception("e must be either -1, 0, or 1")

    # Update bias function
    def _update_b(self, b: float, e: int) -> float:
        # The returned array contains just one element which is the bias
        return self._update_ws(np.array([b]), np.array([1]), e)[0]

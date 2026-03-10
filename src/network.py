from typing import List, Tuple
import numpy as np
from numpy import ndarray


class Network:
    """
    Randomly initialize the network with Normally Distributed N(0, 1) values
    for the weights and biases. We omit the first layer in the biases as that
    contains the encoded inputs for the network.
    """

    def __init__(self, sizes: List[int]) -> None:
        self.num_layers: int = len(sizes)
        self.sizes: List[int] = sizes

        # each array represents a layer and in each layer, each array of 1 elem
        # represents a bias for the respective neuron in the layer
        self.biases: List[ndarray] = [
            np.random.randn(y, 1) for y in sizes[1:]
        ]

        # each array represents a layer and in each layer, each array has as many
        # elements as there are neurons in the prev layer to represent all the connections
        self.weights: List[ndarray] = [
            np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])
        ]

    @staticmethod
    def sigmoid(z: ndarray) -> ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_derivative(z: ndarray) -> ndarray:
        return Network.sigmoid(z) * (1 - Network.sigmoid(z))

    @staticmethod
    def relu(z: ndarray) -> ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def relu_derivative(z: ndarray) -> ndarray:
        """Derivative is 1 for z > 0, and 0 otherwise."""
        return (z > 0).astype(float)

    @staticmethod
    def cost_derivative(output_activations: ndarray, y: ndarray) -> ndarray:
        return output_activations - y

    def feedforward(self, a: ndarray) -> ndarray:
        """Return the output of the network if 'a' is input."""
        for b, w in zip(self.biases, self.weights):
            a = Network.sigmoid(np.dot(w, a) + b)
        return a

    def SGD(self,
            training_data: List[Tuple[ndarray, ndarray]],
            epochs: int,
            mini_batch_size: int,
            eta: float,
            test_data: List[Tuple[ndarray, int]] = None
            ) -> None:

        if test_data:
            n_test = len(test_data)
        n = len(training_data)

        for j in range(epochs):
            np.random.shuffle(training_data)
            mini_batches = [
                training_data[k: k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)

            if test_data:
                print(f"Epoch {j}: {self.evaluate(test_data)} / {n_test}")
            else:
                print(f"Epoch {j} complete")

    def update_mini_batch(self, mini_batch: List[Tuple[ndarray, ndarray]], eta: float) -> None:
        #nabla_b = [np.zeros(b.shape) for b in self.biases]
        #nabla_w = [np.zeros(w.shape) for w in self.weights]

        X = np.column_stack([x for x, _ in mini_batch])
        Y = np.column_stack([y for _, y in mini_batch])

        nabla_b, nabla_w = self.backprop_matrix(X, Y)

        #for x, y in mini_batch:
        #    delta_nabla_b, delta_nabla_w = self.backprop(x, y)
        #    nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
        #    nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]

        self.weights = [
            w - (eta / len(mini_batch)) * nw
            for w, nw in zip(self.weights, nabla_w)
        ]
        self.biases = [
            b - (eta / len(mini_batch)) * nb
            for b, nb in zip(self.biases, nabla_b)
        ]

    def evaluate(self, test_data: List[Tuple[ndarray, int]]) -> int:
        test_results = [
            (np.argmax(self.feedforward(x)), y)
            for (x, y) in test_data
        ]
        return sum(int(x == y) for (x, y) in test_results)

    def backprop(self, x: ndarray, y: ndarray) -> Tuple[List[ndarray], List[ndarray]]:
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        # Feedforward
        activation = x
        activations = [x]  # list to store all the activations, layer by layer
        zs = []  # list to store all the z vectors, layer by layer

        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = Network.sigmoid(z)
            activations.append(activation)

        # Backward pass
        delta = self.cost_derivative(activations[-1], y) * self.sigmoid_derivative(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = self.sigmoid_derivative(z)
            delta = np.dot(self.weights[-l + 1].transpose(), delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l - 1].transpose())

        return nabla_b, nabla_w

    def backprop_matrix(self, X: ndarray, Y: ndarray) -> Tuple[List[ndarray], List[ndarray]]:
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        
        activation = X
        activations = [X]
        zs = []

        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b # this works because on Numpy broadcasting
            zs.append(z)
            activation = Network.sigmoid(z)
            activations.append(activation)

        delta = self.cost_derivative(activations[-1], Y) * self.sigmoid_derivative(zs[-1])
        nabla_b[-1] = np.sum(delta, axis=1, keepdims=True)
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = self.sigmoid_derivative(z)
            delta = np.dot(self.weights[-l + 1].transpose(), delta) * sp

            nabla_b[-l] = np.sum(delta, axis=1, keepdims=True)
            nabla_w[-l] = np.dot(delta, activations[-l - 1].transpose())

        return nabla_b, nabla_w

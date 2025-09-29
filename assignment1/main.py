import numpy as np
import matplotlib.pyplot as plt
import csv


def read_data(uri):
    with open(uri) as f:
        reader = csv.reader(f, delimiter=",")
        data = []
        for line in reader:
            line_data = [float(point) for point in line]
            data.append(line_data)
    return np.array(data)


def normalize(data, bounds: None | list[float] = None):
    if bounds is None:
        min_vals = np.min(data, axis=0)
        max_vals = np.max(data, axis=0)
    else:
        min_vals = bounds[0]
        max_vals = bounds[1]
    
    range_vals = max_vals - min_vals
    # Handle zero range to avoid division by zero
    range_vals = np.where(range_vals == 0, 1, range_vals)
    
    return (data - min_vals) / range_vals, min_vals, max_vals


def denormalize(normalized_data, min_vals, max_vals):
    return normalized_data * (max_vals - min_vals) + min_vals


class NeuralNetwork:
    def __init__(self, layer_sizes, learning_rate=0.01, momentum=0.9):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.momentum = 0.9

        # Initialize weights with better scaling
        self.weights = []
        self.biases = []
        for i in range(1, len(layer_sizes)):
            # Xavier/Glorot initialization
            # https://en.wikipedia.org/wiki/Weight_initialization
            scale = np.sqrt(2.0 / (layer_sizes[i - 1] + layer_sizes[i]))
            self.weights.append(
                np.random.randn(layer_sizes[i - 1], layer_sizes[i]) * scale
            )
            self.biases.append(np.zeros((1, layer_sizes[i])))
        
        self.weight_velocities = [np.zeros_like(layer) for layer in self.weights]
        self.bias_velocities = [np.zeros_like(layer) for layer in self.biases]

    def activation(self, x):
        # return 1.0 / (1.0 + np.exp(-x))
        return np.tanh(x)

    def activation_derivative(self, x):
        # return x * (1.0 - x)
        tanh_x = np.tanh(x)
        return 1.0 - np.square(tanh_x)

    def forward(self, X):
        self.layer_outputs = [X]
        self.layer_inputs = []

        for i in range(len(self.weights)):
            z = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            self.layer_inputs.append(z)  # Store pre-activation
            output = self.activation(z)
            self.layer_outputs.append(output)

        return self.layer_outputs[-1]

    def backpropagate(self, X, y):
        output = self.forward(X)

        # Output layer error
        error = y - output
        delta = error * self.activation_derivative(
            self.layer_inputs[-1]
        )  # Use z, not a

        # Backpropagate through layers
        for l in range(len(self.weights) - 1, -1, -1):
            weight_grad = np.dot(self.layer_outputs[l].T, delta)
            bias_grad = np.sum(delta, axis=0, keepdims=True)

            self.weight_velocities[l] = self.momentum * self.weight_velocities[l] + self.current_lr * weight_grad
            self.bias_velocities[l] = self.momentum * self.bias_velocities[l] + self.current_lr * bias_grad

            self.weights[l] += self.weight_velocities[l]
            self.biases[l] += self.bias_velocities[l]

            if l > 0:
                delta = np.dot(delta, self.weights[l].T) * self.activation_derivative(
                    self.layer_inputs[l - 1]
                )

    def train(self, X_train, y_train, X_val, y_val, epochs, batch_size=1280):
        X_train_norm, X_min, X_max = normalize(X_train)
        y_train_norm, y_min, y_max = normalize(y_train)

        # Apply same normalization to validation
        X_val_norm, _, _ = normalize(X_val, [X_min, X_max])
        y_val_norm, _, _ = normalize(y_val, [y_min, y_max])

        n_train = X_train.shape[0]
        epochs_list = []
        train_losses = []
        val_losses = []
        train_mse_orig = []
        val_mse_orig = []

        for epoch in range(epochs):
            self.current_lr = self.learning_rate * (0.95 ** (epoch / 100))
            # Shuffle training data
            indices = np.random.permutation(n_train)
            X_shuffled = X_train_norm[indices]
            y_shuffled = y_train_norm[indices]

            for i in range(0, n_train, batch_size):
                X_batch = X_shuffled[i : min(i + batch_size, n_train)]
                y_batch = y_shuffled[i : min(i + batch_size, n_train)]
                self.backpropagate(X_batch, y_batch)

            # Compute losses every 50 epochs
            if epoch % 10 == 0:
                train_pred = self.predict(X_train_norm)
                train_loss = np.mean(np.square(train_pred - y_train_norm))

                y_train_pred_orig = denormalize(train_pred, y_min, y_max)
                train_mse = np.mean(np.square(y_train - y_train_pred_orig))

                val_pred = self.predict(X_val_norm)
                val_loss = np.mean(np.square(val_pred - y_val_norm))

                y_val_pred_orig = denormalize(val_pred, y_min, y_max)
                val_mse = np.mean(np.square(y_val - y_val_pred_orig))

                epochs_list.append(epoch)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                train_mse_orig.append(train_mse)
                val_mse_orig.append(val_mse)

                print(
                    f"Epoch {epoch:>5}, lr: {self.current_lr:.3e} Train Loss: {train_loss:.3e}, Val Loss: {val_loss:.3e}, "
                    f"Train MSE (orig): {train_mse:.3e}, Val MSE (orig): {val_mse:.3e}"
                )

        # Plot training progress with logarithmic scale
        plt.figure(figsize=(12, 8))

        # Normalized space loss
        plt.subplot(2, 1, 1)
        plt.semilogy(epochs_list, train_losses, label="Training Loss")
        plt.semilogy(epochs_list, val_losses, label="Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Mean Squared Error (Normalized)")
        plt.legend()
        plt.grid(True, which="both", ls="--")
        plt.title("Training Progress (Normalized Space)")

        # Original space MSE
        plt.subplot(2, 1, 2)
        plt.semilogy(epochs_list, train_mse_orig, label="Training MSE")
        plt.semilogy(epochs_list, val_mse_orig, label="Validation MSE")
        plt.xlabel("Epochs")
        plt.ylabel("Mean Squared Error (Original Scale)")
        plt.legend()
        plt.grid(True, which="both", ls="--")
        plt.title("Training Progress (Original Scale)")

        plt.tight_layout()
        plt.savefig("training_progress.png")
        return (X_min, X_max), (y_min, y_max)

    def predict(self, X):
        return self.forward(X)


if __name__ == "__main__":
    data = read_data("./assignment1/maintenance.txt")

    # Separate features and targets
    X = data[:, :16]
    y = data[:, 16:18]

    n_samples = data.shape[0]
    n_validation = int(n_samples * 0.25)

    indices = np.random.permutation(n_samples)
    X_train = X[indices[n_validation:]]
    y_train = y[indices[n_validation:]]
    X_val = X[indices[:n_validation]]
    y_val = y[indices[:n_validation]]

    # Create a neural network with appropriate architecture
    ann = NeuralNetwork([16, 16, 16, 16, 16, 16, 8, 4, 2], learning_rate=0.001)

    X_bounds, y_bounds = ann.train(
        X_train, y_train, X_val, y_val, epochs=10000, batch_size=64
    )

    # Final evaluation on entire dataset
    X_final, X_final_min, X_final_max = normalize(X, list(X_bounds))
    predictions_norm = ann.predict(X_final)
    predictions = denormalize(predictions_norm, y_bounds[0], y_bounds[1])

    mse = np.mean(np.square(predictions - data[:, 16:18]))
    print(f"\nFinal Mean Squared Error on original scale: {mse:.6f}")

    # Show predictions vs actual for a few samples
    print("\nSample predictions (original scale):")
    for i in range(min(10, len(X))):
        print(
            f"Predicted: {predictions[i][0]:.6f}, {predictions[i][1]:.6f} | Actual: {data[i, 16]:.6f}, {data[i, 17]:.6f}"
        )

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(data[:, 16], predictions[:, 0], alpha=0.5)
    plt.plot(
        [data[:, 16].min(), data[:, 16].max()],
        [data[:, 16].min(), data[:, 16].max()],
        "r--",
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual Compressor Decay")
    plt.ylabel("Predicted Compressor Decay")
    plt.title("Compressor Decay Coefficient (Log Scale)")
    plt.grid(True, which="both", ls="--")

    plt.subplot(1, 2, 2)
    plt.scatter(data[:, 17], predictions[:, 1], alpha=0.5)
    plt.plot(
        [data[:, 17].min(), data[:, 17].max()],
        [data[:, 17].min(), data[:, 17].max()],
        "r--",
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual Turbine Decay")
    plt.ylabel("Predicted Turbine Decay")
    plt.title("Turbine Decay Coefficient (Log Scale)")
    plt.grid(True, which="both", ls="--")

    plt.tight_layout()
    plt.savefig("prediction_results.png")


# first tried a naive, purely random initialization + basic training
# maxed out at 8e-6

# then tried with xavier/glorot, learnt faster and maxed out at roughly 5e-7

# added momentum based training, (and changed network shape), and no maxes out at ~4e-8

# adjusted network further, now maxes out at ~2.5e-8 at epoch 5k
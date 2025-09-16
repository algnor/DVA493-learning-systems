from pathlib import Path
import csv
import numpy as np
import math


class ANN():
    features = 16
    outputs = 2
    layers = [features, 16, 16, outputs]
    step_size = 0.05 
    
    class Perceptron():
        def __init__(self, inputs: int):
            self.weights = np.random.rand(inputs)
        
        # input list from layer cache
        def calculate(self, inputs: list[float]):
            return sum(self.weights * inputs)

    def __init__(self):
        self.cache = [np.zeros(layer) for layer in self.layers]
        self.perceptrons = [[self.Perceptron(layer) for i in range(layer)] for layer in self.layers]
        
    def activation_function(x: float):
        # sigmoid function
        y = 1 / (1 + math.e ** -x)
        return y
     
    def calculate(self, *features: float):
        if len(features) != self.features:
            raise "Passed features does not match the model"
        
        for i, feature in enumerate(features):
            self.cache[0][i] = feature
        
        for i, cache_layer in enumerate(self.cache[1:]):
            for j, cache_perceptron in enumerate(cache_layer):
                inputs_cached = self.cache[i]
                cache_layer[j] = self.perceptrons[i][j].calculate(self.cache[i])
    
        return self.cache[-1].copy()

def read_data(uri: Path):
    with open(uri) as f:
        reader = csv.reader(f, delimiter=",")
        data = []
        for line in reader:
            line_data = [float(point) for point in line]
            data.append(line_data)
        
    return data

def main():
    data = read_data("assignment1/maintenance.txt")
    
    network = ANN()
    
    error = 0
    for line in data:
        res = network.calculate(*line[0:16])
        target = np.array(line[16:])
        target_error = np.array(res - target)
        error += (target_error**2).mean()

    print(error)
    

if __name__ == "__main__":
    main()
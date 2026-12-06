"""Configurable feedforward Stage 2 network with linear output logits."""

from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}
INITIALIZERS = {"xavier_uniform": nn.init.xavier_uniform_, "xavier_normal": nn.init.xavier_normal_}


def build_network(architecture):
    layers = []
    inputs = architecture["input_features"]
    for layer in architecture["hidden_layers"]:
        units = layer["units"]
        layers.extend([nn.Linear(inputs, units), ACTIVATIONS[layer["activation"]]()])
        inputs = units
    layers.append(nn.Linear(inputs, architecture["output_classes"]))
    return nn.Sequential(*layers)


def initialize_network(model, config):
    initialize = INITIALIZERS[config["weights"]]
    for layer in model:
        if isinstance(layer, nn.Linear):
            gain = config["output_gain"] if layer is model[-1] else config["hidden_gain"]
            initialize(layer.weight, gain=gain)
            nn.init.constant_(layer.bias, config["bias_value"])

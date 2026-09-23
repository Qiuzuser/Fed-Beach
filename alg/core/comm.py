# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch


def shared_parameter_names(model):
    """Return trainable parameter names exchanged by standard FedAvg."""
    return tuple(
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )


def communication(args, server_model, models, client_weights):
    """Aggregate the trainable parameters used by the retained FedAvg methods."""
    with torch.no_grad():
        server_state = server_model.state_dict()
        client_states = [model.state_dict() for model in models]
        for key in shared_parameter_names(server_model):
            server_shape = server_state[key].shape
            if any(state[key].shape != server_shape
                   for state in client_states):
                continue
            temp = torch.zeros_like(server_state[key])
            for weight, state in zip(client_weights, client_states):
                temp += weight * state[key]
            server_state[key].data.copy_(temp)
            for state in client_states:
                state[key].data.copy_(server_state[key])
    return server_model, models

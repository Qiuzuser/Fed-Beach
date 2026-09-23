# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch
import copy


def shared_parameter_names(model):
    """Return trainable parameter names exchanged by standard FedAvg."""
    return tuple(
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )


def communication(args, server_model, models, client_weights):
    client_num=len(models)
    with torch.no_grad():
        if args.alg.lower() == 'fedbn':
            for key in server_model.state_dict().keys():
                if 'bn' not in key:
                    temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32)
                    for client_idx in range(client_num):
                        temp += client_weights[client_idx] * models[client_idx].state_dict()[key]
                    server_model.state_dict()[key].data.copy_(temp)
                    for client_idx in range(client_num):
                        models[client_idx].state_dict()[key].data.copy_(server_model.state_dict()[key])
        elif args.alg.lower()=='fedap':
            tmpmodels=[]
            for i in range(client_num):
                tmpmodels.append(copy.deepcopy(models[i]).to(args.device))
            with torch.no_grad():
                for cl in range(client_num):
                    for key in server_model.state_dict().keys():
                        temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32)
                        for client_idx in range(client_num):
                            temp += client_weights[cl,client_idx] * tmpmodels[client_idx].state_dict()[key]
                        server_model.state_dict()[key].data.copy_(temp)
                        if 'bn' not in key:
                            models[cl].state_dict()[key].data.copy_(server_model.state_dict()[key])
        else:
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
    
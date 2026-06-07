# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import numpy as np
import torch
import argparse
import numpy as np

from datautil.prepare_data import *
from util.config import img_param_init, set_random_seed
from util.evalandprint import evalandprint
from alg import algs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', type=str, default='fedavg',
                        help='Algorithm to choose: [base | fedavg | fedbn | fedprox | fedap | metafed | fedavglora | fedsalora | ffalora | promptfl | fedotp | fedapt | fedclip | facmic | clipadapter | lppp | bitfit | lastkblocks | zeroshot ]')
    parser.add_argument('--datapercent', type=float,
                        default=1e-1, help='data percent to use')
    parser.add_argument('--dataset', type=str, default='pacs',
                        help='[vlcs | pacs | officehome | pamap | covid | medmnist]')
    parser.add_argument('--root_dir', type=str,
                        default='./data/', help='data path')
    parser.add_argument('--save_path', type=str,
                        default='./cks/', help='path to save the checkpoint')
    parser.add_argument('--device', type=str,
                        default='cuda', help='[cuda | cpu]')
    parser.add_argument('--batch', type=int, default=32, help='batch size')
    parser.add_argument('--iters', type=int, default=300,
                        help='iterations for communication')
    parser.add_argument('--lr', type=float, default=1e-2, help='learning rate')
    parser.add_argument('--n_clients', type=int,
                        default=20, help='number of clients')
    parser.add_argument('--non_iid_alpha', type=float,
                        default=0.1, help='data split for label shift')
    parser.add_argument('--partition_data', type=str,
                        default='non_iid_dirichlet', help='partition data way')
    parser.add_argument('--plan', type=int,
                        default=1, help='choose the feature type')
    parser.add_argument('--pretrained_iters', type=int,
                        default=150, help='iterations for pretrained models')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--wk_iters', type=int, default=1,
                        help='optimization iters in local worker between communication')
    parser.add_argument('--nosharebn', action='store_true',
                        help='not share bn')

    # algorithm-specific parameters
    parser.add_argument('--mu', type=float, default=1e-3,
                        help='The hyper parameter for fedprox')
    parser.add_argument('--threshold', type=float, default=0.6,
                        help='threshold to use copy or distillation, hyperparmeter for metafed')
    parser.add_argument('--lam', type=float, default=1.0,
                        help='init lam, hyperparmeter for metafed')
    parser.add_argument('--model_momentum', type=float,
                        default=0.5, help='hyperparameter for fedap')
    parser.add_argument('--model', type=str, default='resnet50',
                        help='backbone model: [resnet50 | biomedclip | biomedclip_lora | biomedclip_ffalora | biomedclip_prompt | biomedclip_otp | biomedclip_apt | biomedclip_fedclip | biomedclip_facmic | biomedclip_adapter | biomedclip_lppp | biomedclip_bitfit | biomedclip_lastkblocks | biomedclip_zeroshot]')
    parser.add_argument('--last_k', type=int, default=4,
                        help='number of last transformer blocks to fine-tune for Last-K Block FT')
    parser.add_argument('--lora_r', type=int, default=8,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', type=float, default=8.0,
                        help='LoRA scaling alpha')
    parser.add_argument('--n_ctx', type=int, default=16,
                        help='number of prompt context tokens for PromptFL / global prompts for FedOTP')
    parser.add_argument('--n_ctx_local', type=int, default=8,
                        help='number of local prompt context tokens for FedOTP')
    parser.add_argument('--lam_ot', type=float, default=0.1,
                        help='OT regularisation weight for FedOTP')
    parser.add_argument('--ot_eps', type=float, default=0.1,
                        help='Sinkhorn entropy regularisation for FedOTP')
    parser.add_argument('--ot_iters', type=int, default=50,
                        help='Sinkhorn iterations for FedOTP')
    parser.add_argument('--apt_heads', type=int, default=4,
                        help='number of attention heads in the prompt adapter for FedAPT')
    parser.add_argument('--unseen_client', type=int, default=-1,
                        help='client index to hold out for A_U (leave-one-out); -1 means no hold-out')
    args = parser.parse_args()

    args.random_state = np.random.RandomState(1)
    set_random_seed(args.seed)

    if args.dataset in ['vlcs', 'pacs', 'off_home']:
        args = img_param_init(args)
        args.n_clients = 4
    elif args.dataset == 'fed_isic2019':
        args.n_clients = 6
        args.num_classes = 8
        args.label_names = ISIC_LABEL_NAMES
    elif args.dataset == 'fed_gdr':
        args.n_clients = 6
        args.num_classes = 5
        args.label_names = GDR_LABEL_NAMES

    exp_folder = f'fed_{args.dataset}_{args.alg}_{args.datapercent}_{args.non_iid_alpha}_{args.mu}_{args.model_momentum}_{args.plan}_{args.lam}_{args.threshold}_{args.iters}_{args.wk_iters}'
    if args.nosharebn:
        exp_folder += '_nosharebn'
    args.save_path = os.path.join(args.save_path, exp_folder)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    SAVE_PATH = os.path.join(args.save_path, args.alg)

    train_loaders, val_loaders, test_loaders = get_data(args.dataset)(args)

    algclass = algs.get_algorithm_class(args.alg)(args)

    if args.unseen_client >= 0:
        for i in range(args.n_clients):
            algclass.client_weight[i] = 0.0 if i == args.unseen_client else 1.0 / (args.n_clients - 1)

    if args.alg == 'fedap':
        algclass.set_client_weight(train_loaders)
    elif args.alg == 'metafed':
        algclass.init_model_flag(train_loaders, val_loaders)
        args.iters = args.iters-1
        print('Common knowledge accumulation stage')

    best_changed = False

    best_acc = [0] * args.n_clients
    best_tacc = [0] * args.n_clients
    start_iter = 0

    trained_clients = [i for i in range(args.n_clients) if i != args.unseen_client]

    for a_iter in range(start_iter, args.iters):
        print(f"============ Train round {a_iter} ============")

        if args.alg == 'metafed':
            for c_idx in trained_clients:
                algclass.client_train(
                    c_idx, train_loaders[algclass.csort[c_idx]], a_iter)
            algclass.update_flag(val_loaders)
        else:
            # local client training
            for wi in range(args.wk_iters):
                for client_idx in trained_clients:
                    algclass.client_train(
                        client_idx, train_loaders[client_idx], a_iter)

            # server aggregation
            algclass.server_aggre()

        best_acc, best_tacc, best_changed, *_ = evalandprint(
            args, algclass, train_loaders, val_loaders, test_loaders, SAVE_PATH, best_acc, best_tacc, a_iter, best_changed)

    if args.alg == 'metafed':
        print('Personalization stage')
        for c_idx in trained_clients:
            algclass.personalization(
                c_idx, train_loaders[algclass.csort[c_idx]], val_loaders[algclass.csort[c_idx]])
        best_acc, best_tacc, best_changed, *_ = evalandprint(
            args, algclass, train_loaders, val_loaders, test_loaders, SAVE_PATH, best_acc, best_tacc, a_iter, best_changed)

    s = 'Personalized test acc for each client: '
    for item in best_tacc:
        s += f'{item:.4f},'
    mean_acc_test = np.mean(np.array([best_tacc[i] for i in trained_clients]))
    s += f'\nAverage accuracy (trained clients): {mean_acc_test:.4f}'
    print(s)

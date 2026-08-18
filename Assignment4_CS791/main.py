from acquisition_functions import expected_improvement, probability_of_improvement
from kernels import rbf_kernel, matern_kernel, rational_quadratic_kernel
from train_test import train_and_test_NN, train_and_test_CNN
from utils import gaussian_process_predict, optimize_hyperparameters, seed_everything
import argparse
from torchvision import datasets, transforms
import torch

import numpy as np
import itertools
import random
import csv
import os
import ast
import time

def parse_args():
    parser = argparse.ArgumentParser(description='Train and Test Models with Hyperparameters')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--model_type', type=str, choices=['nn', 'cnn'], default='nn', help='Type of model to use')
    parser.add_argument('--acquisition_function', type=str, choices=['ei', 'pi'], default='ei', help='Acquisition function to use')
    parser.add_argument('--kernel', type=str, choices=['rbf', 'matern', 'rational_quadratic'], default='rbf', help='Kernel function to use')
    parser.add_argument('--max_budget', type=int, default=25, help='Maximum budget for hyperparameter optimization')
    parser.add_argument('--init_points', type=int, default=10, help='Number of initial random points for hyperparameter optimization')
    parser.add_argument('--csv_path', type=str, default='bo_results.csv', help='CSV path to log BO results')
    return parser.parse_args()

def build_hyperparameter_space(model_type='nn'):
    """
    Build discrete hyperparameter space following the problem statement.
    Continuous ranges are discretized as per the hint in section 1.3.
    """
    space = {
        'learning_rate': [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'batch_size': [16, 32, 64, 128, 256],
        'epochs': [1, 3, 5, 7, 10],
        'weight_decay': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        'dropout_rate': [0.0, 0.125, 0.25, 0.375, 0.5]
    }
    if model_type == 'nn':
        space['hidden_size'] = [100, 200, 300, 400, 500]
    return space


def candidate_list_from_space(space):
    keys = list(space.keys())
    values_product = list(itertools.product(*(space[k] for k in keys)))
    candidates = []
    for tup in values_product:
        cfg = dict(zip(keys, tup))
        candidates.append(cfg)
    return candidates

def config_to_vector(cfg):
    """
    Convert hyperparam dict to numeric vector for GP.
    Encode log10 of learning_rate and weight_decay (if >0); use raw numeric for others.
    Order must be consistent across all calls.
    """
    vec = []
    lr = float(cfg.get('learning_rate', 1e-3))
    vec.append(np.log10(lr))
    wd = float(cfg.get('weight_decay', 0.0))
    vec.append(np.log10(wd) if wd > 0 else -12.0)
    vec.append(float(cfg.get('batch_size', 64)))
    vec.append(float(cfg.get('epochs', 5)))
    vec.append(float(cfg.get('dropout_rate', 0.5)))
    vec.append(float(cfg.get('hidden_size', 0)))
    return np.array(vec, dtype=float)

def vector_list_from_configs(configs):
    return np.vstack([config_to_vector(c) for c in configs])

def save_csv_header_if_needed(csv_path):
    header = ['step', 'kernel', 'acquisition', 'model_type', 'hyperparams', 'val_accuracy', 'timestamp']
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)

def append_csv_row(csv_path, row):
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)

if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    if args.kernel == 'rbf':
        kernel_func = rbf_kernel
    elif args.kernel == 'matern':
        kernel_func = matern_kernel
    elif args.kernel == 'rational_quadratic':
        kernel_func = rational_quadratic_kernel

    if args.acquisition_function == 'ei':
        acquisition_func = expected_improvement
    elif args.acquisition_function == 'pi':
        acquisition_func = probability_of_improvement

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_validation_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_size = int(0.8 * len(train_validation_dataset))
    validation_size = len(train_validation_dataset) - train_size
    train_dataset, validation_dataset = torch.utils.data.random_split(
        train_validation_dataset, 
        [train_size, validation_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    train_val_datasets = (train_dataset, validation_dataset)

    space = build_hyperparameter_space(args.model_type)
    candidates = candidate_list_from_space(space)
    print(f"Total candidate configurations: {len(candidates)}")

    csv_path = args.csv_path
    save_csv_header_if_needed(csv_path)

    evaluated_configs = []
    X_train = []
    y_train = []

    init_points = min(args.init_points, len(candidates))
    remaining_candidates = candidates.copy()
    random.shuffle(remaining_candidates)
    initial_choices = remaining_candidates[:init_points]
    remaining_candidates = remaining_candidates[init_points:]

    print(f"Evaluating {init_points} initial random points...")
    step = 0
    for cfg in initial_choices:
        print(f"[INIT {step}] Evaluating config: {cfg}")
        start = time.time()
        if args.model_type == 'nn':
            val_acc = train_and_test_NN(train_val_datasets, cfg, seed=args.seed)
        else:
            val_acc = train_and_test_CNN(train_val_datasets, cfg, seed=args.seed)
        elapsed = time.time() - start
        print(f"[INIT {step}] val_acc={val_acc:.4f}  (took {elapsed:.1f}s)")
        evaluated_configs.append(cfg)
        X_train.append(config_to_vector(cfg))
        y_train.append(float(val_acc))
        append_csv_row(csv_path, [step, args.kernel, args.acquisition_function, args.model_type, repr(cfg), val_acc, time.time()])
        step += 1

    max_budget = args.max_budget
    print(f"Starting BO loop: budget={max_budget}, already evaluated={len(X_train)}")
    while step < max_budget:
        X_arr = np.vstack(X_train)
        y_arr = np.array(y_train).reshape(-1, 1)

        try:
            best_ls, best_sf = optimize_hyperparameters(X_arr, y_arr, kernel_func)
            print(f"[BO {step}] Optimized kernel params: length_scale={best_ls:.4f}, sigma_f={best_sf:.4f}")
        except Exception as e:
            print("Warning: optimize_hyperparameters failed, using defaults. Error:", e)
            best_ls, best_sf = 1.0, 1.0

        cand_unseen = [c for c in remaining_candidates if c not in evaluated_configs]
        if len(cand_unseen) == 0:
            print("No more unseen candidates to evaluate.")
            break

        print(f"[BO {step}] Evaluating {len(cand_unseen)} unseen candidates with GP...")
        X_cand = vector_list_from_configs(cand_unseen)

        try:
            mu_s, sigma_s = gaussian_process_predict(X_arr, y_arr, X_cand, kernel_func,
                                                     length_scale=best_ls, sigma_f=best_sf, noise=1e-4)
        except Exception as e:
            print("GP prediction failed:", e)
            mu_s = np.full((X_cand.shape[0], 1), np.mean(y_arr))
            sigma_s = np.full((X_cand.shape[0], 1), 1e-6)

        f_best = float(np.max(y_arr))
        acq_vals = acquisition_func(mu_s, sigma_s, f_best, xi=0.01).reshape(-1)

        idx = int(np.argmax(acq_vals))
        next_cfg = cand_unseen[idx]

        print(f"[BO {step}] Next config chosen (acq={acq_vals[idx]:.6f}, mu={mu_s[idx,0]:.4f}, sigma={sigma_s[idx,0]:.4f})")
        print(f"[BO {step}] Config: {next_cfg}")
        start = time.time()
        if args.model_type == 'nn':
            val_acc = train_and_test_NN(train_val_datasets, next_cfg, seed=args.seed)
        else:
            val_acc = train_and_test_CNN(train_val_datasets, next_cfg, seed=args.seed)
        elapsed = time.time() - start
        print(f"[BO {step}] val_acc={val_acc:.4f}  (took {elapsed:.1f}s)")

        evaluated_configs.append(next_cfg)
        remaining_candidates.remove(next_cfg)
        X_train.append(config_to_vector(next_cfg))
        y_train.append(float(val_acc))
        append_csv_row(csv_path, [step, args.kernel, args.acquisition_function, args.model_type, repr(next_cfg), val_acc, time.time()])

        step += 1

    best_idx = int(np.argmax(y_train))
    best_cfg = evaluated_configs[best_idx]
    best_val = y_train[best_idx]
    print("\n" + "="*80)
    print("BO FINISHED")
    print("="*80)
    print("Best config found (on validation):")
    print(best_cfg)
    print(f"Best validation accuracy: {best_val:.4f}")
    print("="*80)

    print("\nEvaluating best config on test set...")
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=best_cfg.get('batch_size', 64), shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model_type == 'nn':
        from models import SimpleNN
        model = SimpleNN(
            input_size=784, 
            hidden_size=best_cfg.get('hidden_size', 500),
            num_classes=10,
            dropout_rate=best_cfg.get('dropout_rate', 0.5)
        ).to(device)
    else:
        from models import CNN
        model = CNN(num_classes=10).to(device)
    
    train_full = torch.utils.data.ConcatDataset([train_dataset, validation_dataset])
    train_full_loader = torch.utils.data.DataLoader(train_full, batch_size=best_cfg.get('batch_size', 64), shuffle=True)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=best_cfg.get('learning_rate', 1e-3),
        weight_decay=best_cfg.get('weight_decay', 0.0)
    )
    criterion = torch.nn.CrossEntropyLoss()
    
    for epoch in range(best_cfg.get('epochs', 5)):
        model.train()
        for data, target in train_full_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    test_accuracy = 100.0 * correct / total
    print(f"Test accuracy with best config: {test_accuracy:.4f}")
    print(f"\nAll runs logged to: {csv_path}")

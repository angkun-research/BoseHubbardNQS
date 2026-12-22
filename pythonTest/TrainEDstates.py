"""Train a 1D NQS against dense ED on small lattices and save a Julia-ready checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from BoseHubbardED import exact_ground_state, basis_to_one_hot
from NeuralNetworkClass import ARCH_BUILDERS, save_model
from training_cli import parse_training_args
from utils import pick_best_device

def make_ed_dataset(L, Ntot, Nmax, t, U, mu=0.0, pbc=True, target="amplitude", eps=1e-12):
    energy, psi0, basis, H = exact_ground_state(
        L=L, Ntot=Ntot, Nmax=Nmax, t=t, U=U, mu=mu, pbc=pbc
    )
    print(f"ED ground state energy: {energy:.6e}")
    x = basis_to_one_hot(basis, n_sites=L, nmax=Nmax)

    if target == "amplitude":
        y = np.asarray(psi0, dtype=np.float32)
    elif target == "logabs":
        y = np.log(np.abs(psi0) + eps).astype(np.float32)
    else:
        raise ValueError(f"unknown target mode: {target}")

    return x, y, energy, basis, psi0


def train_model_on_ed(
    model,
    x,
    y,
    target="amplitude",
    lr=1e-3,
    epochs=2000,
    # batch_size=128,
    device="cpu",
):
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device)

    # dataset = TensorDataset(x_tensor, y_tensor)
    # loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()

        if target == "logabs":
            logpsi = model(x_tensor)
            pred = logpsi - 0.5 * torch.logsumexp(2.0 * logpsi, dim=0)

            y_norm = y_tensor - 0.5 * torch.logsumexp(2.0 * y_tensor, dim=0)
            loss = loss_fn(pred, y_norm)
        else:
            pred = model(x_tensor)
            loss = loss_fn(pred, y_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            print(f"epoch={epoch:4d}  loss={loss.item():.6e}")

    return model

@torch.no_grad()
def compare_predictions(model, x, y, target="amplitude", device="cpu"):
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    y_tensor= torch.tensor(y, dtype=torch.float32, device=device).reshape(-1)
    pred_raw = model(x_tensor).reshape(-1) #.cpu().numpy()

    if target == "logabs":
        # logpred = pred_raw
        # pred_shift = logpred - np.max(logpred)
        # pred = np.exp(pred_shift)
        # pred /= np.linalg.norm(pred)

        # y_shift = y - np.max(y)
        # y_cmp = np.exp(y_shift)
        # y_cmp /= np.linalg.norm(y_cmp)
        
        logZ = torch.logsumexp(2.0 * pred_raw, dim=0)
        pred_cmp = pred_raw - 0.5 * torch.logsumexp(2.0 * pred_raw, dim=0)
        y_cmp = y_tensor - 0.5 * torch.logsumexp(2.0 * y_tensor, dim=0)
        psi_pred = torch.exp(pred_cmp)
        psi_true = torch.exp(y_cmp)
        pred_norm = torch.exp(0.5 * torch.logsumexp(2.0 * pred_raw, dim=0))
    else:
        pred_cmp = pred_raw
        y_cmp = y_tensor
        psi_pred = pred_cmp
        psi_true = y_cmp
        pred_norm = torch.linalg.vector_norm(pred_raw)
        logZ = torch.zeros(1, device=device)  # not used in this case

    mse = torch.mean((pred_cmp - y_cmp) ** 2)
    # norm_pred = np.linalg.norm(pred)
    # overlap = np.dot(pred, y_cmp) / (norm_pred * np.linalg.norm(y_cmp))
    overlap = torch.dot(psi_pred, psi_true)

    print(f"full-basis MSE: {mse.item():.6e}")
    print(f"normalized overlap: {overlap.item():.6e}")
    return mse.item(), overlap.item(), logZ.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("data/bose_hubbard_nqs.pt"))
    args = parse_training_args(parser, hidden_dim=128, nmax=3)
    if (min(args.L, args.hidden_dim, args.epochs) <= 0 or args.lr <= 0
            or not 0 < args.Ntot < args.L * args.Nmax or args.L < 2):
        parser.error("dense ED needs at least two basis states and positive training parameters")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_best_device() if args.device == "auto" else torch.device(args.device)
    model = ARCH_BUILDERS[args.arch](args.L, args.Nmax + 1, args.hidden_dim)
    x, y, energy, _, _ = make_ed_dataset(
        args.L, args.Ntot, args.Nmax, args.t, args.U, args.mu, args.pbc, target="logabs"
    )
    train_model_on_ed(model, x, y, target="logabs", lr=args.lr, epochs=args.epochs, device=device)
    mse, overlap, _ = compare_predictions(model, x, y, target="logabs", device=device)
    if not np.isfinite([mse, overlap]).all():
        raise RuntimeError("Non-finite ED fit; checkpoint not saved")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = {**vars(args), "output": str(args.output), "device": str(device)}
    save_model(args.output, model.cpu().eval(), args.arch, args.L, args.Nmax, args.hidden_dim,
               extra={"training_method": "ed", "target": "logabs", "settings": settings,
                      "ed_energy": float(energy), "mse": mse, "overlap": overlap})


if __name__ == "__main__":
    main()

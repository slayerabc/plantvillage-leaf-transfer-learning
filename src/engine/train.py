from pathlib import Path
import torch


class TrainEngine:
    def __init__(self, model, train_loader, val_loader, optimizer, loss_fn, device,
                 ckpt_dir="models", scheduler=None, patience = 7):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.scheduler = scheduler
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        self.best_val_acc = 0.0
        self.patience = patience
        self.bad_epochs = 0

    def _run_epoch(self, loader, train: bool):
        self.model.train(train)
        total_loss, correct, n = 0.0, 0, 0

        with torch.set_grad_enabled(train):
            for batch, (X, y) in enumerate(loader):
                X, y = X.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

                logits = self.model(X)
                loss = self.loss_fn(logits, y)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    if batch % 100 == 0:
                        print(f"  batch {batch:>4d}/{len(loader)}  loss: {loss.item():.4f}")

                total_loss += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                n += len(y)

        return total_loss / n, correct / n

    def train(self, epochs):
        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}/{epochs} " + "-" * 30)
            tr_loss, tr_acc = self._run_epoch(self.train_loader, train=True)
            va_loss, va_acc = self._run_epoch(self.val_loader, train=False)

            if self.scheduler is not None:
                self.scheduler.step()

            for k, v in zip(self.history, (tr_loss, tr_acc, va_loss, va_acc)):
                self.history[k].append(v)

            print(f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | val loss {va_loss:.4f} acc {va_acc:.4f}")

            self._save(epoch, "last.pth")

            if va_acc > self.best_val_acc:
                self.best_val_acc = va_acc
                self.bad_epochs = 0
                self._save(epoch, "best.pth")
                print("  New best model saved!")
            else:
                self.bad_epochs += 1
                if self.bad_epochs >= self.patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        print("Done!")
        return self.history

    def _save(self, epoch, name):
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": self.best_val_acc,
        }, self.ckpt_dir / name)
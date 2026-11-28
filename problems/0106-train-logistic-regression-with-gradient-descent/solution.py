import torch
import torch.nn.functional as F

def train_logreg(X: torch.Tensor, y: torch.Tensor, learning_rate: float, iterations: int) -> tuple[list[float], list[float]]:
    """
    Train logistic regression using gradient descent with BCE loss.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features) as Tensor
        y: Binary labels of shape (n_samples,) as Tensor
        learning_rate: Step size for gradient descent
        iterations: Number of training iterations
    
    Returns:
        Tuple of (coefficients, losses) where:
        - coefficients: List of learned weights (bias first, then feature weights), rounded to 4 decimals
        - losses: List of BCE loss values at each iteration, rounded to 4 decimals
    
    Notes:
        - Initialize all coefficients to zero
        - Add bias column as FIRST column of X
        - Use sum-based BCE loss: -sum(y*log(p) + (1-y)*log(1-p))
    """
    X = X.float()
    y = y.float().view(-1)

    n_samples = X.shape[0]
    ones = torch.ones((n_samples, 1), dtype=X.dtype, device=X.device)
    X_aug = torch.cat([ones, X], dim=1)  # (n_samples, n_features + 1)

    w = torch.zeros(X_aug.shape[1], dtype=X.dtype, device=X.device)
    losses: list[float] = []

    for _ in range(iterations):
        logits = X_aug @ w
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
        losses.append(round(loss.item(), 4))

        probs = torch.sigmoid(logits)
        grad = X_aug.T @ (probs - y)  # Sum-based BCE gradient (no / n_samples)
        w = w - learning_rate * grad

    coefficients = [round(c, 4) for c in w.tolist()]
    return coefficients, losses
    
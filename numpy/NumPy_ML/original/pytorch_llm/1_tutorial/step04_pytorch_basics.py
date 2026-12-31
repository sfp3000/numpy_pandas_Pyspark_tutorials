"""
===============================================================================
 STEP 4 of 8:  PYTORCH IN 10 MINUTES  (tensors, autograd, modules, the GPU)
===============================================================================

If you have read the NumPy version, PyTorch will feel familiar. It changes
four things, and this lesson shows each one with a tiny example.

1. TENSORS = NUMPY ARRAYS THAT CAN LIVE ON THE GRAPHICS CARD
    torch.tensor([[1., 2.], [3., 4.]]) works like np.array. Almost every NumPy
    operation has the same name: @, .sum(), .mean(), .reshape() (also
    called .view()), .transpose(), exp, softmax ...
    The difference: a tensor has a "device". On "cpu" it is like NumPy; on
    "cuda" (an NVIDIA graphics card, also called a GPU) the same code runs
    many times faster, because a GPU does thousands of multiplications at once.
    Rule: every tensor taking part in one calculation must be on the same device.

2. AUTOGRAD = THE BACKWARD PASS IS WRITTEN FOR YOU
    In the NumPy version every layer had a hand-written backward(). In
    PyTorch you only write the forward pass. Every operation on a tensor with
    requires_grad=True is recorded, and loss.backward() runs the chain rule
    through the recording and fills in .grad for every such tensor. Same
    math as before, just automatic. The demo below checks that it gives the
    same numbers as the hand-written LayerNorm formula from the NumPy course.

3. nn.Module = A LAYER THAT KNOWS ITS OWN PARAMETERS
    A class that inherits from nn.Module and stores nn.Parameter tensors (or
    other modules) as attributes. model.parameters() then finds every weight
    anywhere inside, which is what our NumPy Layer base class did by hand.
    You call a module like a function, model(x), which runs its forward().

    Ready-made modules we will use, and what they are:
      nn.Linear(n_in, n_out)   y = x @ W.T + b   (PyTorch stores W as (out, in))
      nn.Embedding(n, d)       a lookup table, row i for item i
      nn.LayerNorm(d)          normalize each vector, then scale and shift
      nn.Dropout(p)            randomly zero a fraction p of the numbers while
                               training (explained below)
      F.gelu, F.softmax, F.cross_entropy   the same functions as before

4. THE OPTIMIZER IS BUILT IN
    torch.optim.AdamW is exactly the AdamW we wrote in NumPy. Each step:
        opt.zero_grad()      forget the old gradients
        loss.backward()      compute new ones
        opt.step()           update every weight

NEW IN THIS VERSION: DROPOUT, AND TRAIN/EVAL MODE
    Dropout randomly zeroes, say, 10% of the numbers during training (and
    scales the rest up to compensate). The model cannot rely on any single
    number, which reduces memorizing ("overfitting"). When we evaluate or
    generate we want the full, deterministic model, so we switch modes:
        model.train()   dropout on
        model.eval()    dropout off
    Forgetting model.eval() before generating is a classic bug.

HOW TO RUN THE DEMO
    python step04_pytorch_basics.py
    Next: step05_attention.py
===============================================================================
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- 1. tensors and devices
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn(2, 3, device=device)                  # like np.random.randn(2, 3)
    print(f"1. tensor of shape {tuple(a.shape)} on {device}; a.sum() = {a.sum().item():.3f}")
    print(f"   back to NumPy: {type(a.cpu().numpy()).__name__}   (.cpu() first if it is on the GPU)")

    # ---- 2. autograd versus the hand-written LayerNorm backward
    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    g = torch.randn(8, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(4, 8, dtype=torch.float64)            # pretend this came from the next layer

    xhat = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5)
    y = xhat * g
    (y * dy).sum().backward()                               # PyTorch does the chain rule

    # The formula we derived by hand in the NumPy course:
    X, G, DY = x.detach().numpy(), g.detach().numpy(), dy.numpy()
    rstd = 1 / np.sqrt(X.var(-1, keepdims=True) + 1e-5)
    XH = (X - X.mean(-1, keepdims=True)) * rstd
    dxhat = DY * G
    dx_by_hand = rstd * (dxhat - dxhat.mean(-1, keepdims=True) - XH * (dxhat * XH).mean(-1, keepdims=True))
    print(f"2. autograd dx vs hand-written dx, biggest difference: {np.abs(x.grad.numpy() - dx_by_hand).max():.1e}")

    # ---- 3. an nn.Module
    class TwoLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 32)
            self.fc2 = nn.Linear(32, 4)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    net = TwoLayer().to(device)
    print(f"3. TwoLayer has {sum(p.numel() for p in net.parameters())} parameters:")
    for name, p in net.named_parameters():
        print(f"     {name:<10} {tuple(p.shape)}")

    # ---- 4. a training loop in five lines: learn to output the sign of the inputs' sum
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    inputs = torch.randn(256, 8, device=device)
    labels = (inputs.sum(-1) > 0).long()                    # class 0 or 1
    for step in range(201):
        loss = F.cross_entropy(net(inputs), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"4. step {step:3d}  loss {loss.item():.3f}")

    # ---- dropout: train mode versus eval mode
    drop = nn.Dropout(0.5)
    ones = torch.ones(8)
    drop.train()
    print(f"   dropout in train mode: {drop(ones).tolist()}")
    drop.eval()
    print(f"   dropout in eval mode:  {drop(ones).tolist()}")

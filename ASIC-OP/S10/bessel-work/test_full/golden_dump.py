import torch

xin = [0.0, -0.0, 1e-40, -1e-40,
       0.1, -0.1, 0.5, -0.5,
       1.0, -1.0, 1.5, -1.5,
       2.0, -2.0, 3.0, -3.0,
       3.74, -3.74, 3.75, -3.75,
       3.76, -3.76, 5.0, -5.0,
       10.0, -10.0, 20.0, -20.0,
       50.0, -50.0, 88.0, -88.0,
       89.0, float('inf'), float('-inf'), float('nan')]

t = torch.tensor(xin, dtype=torch.float64)
y = torch.special.i0e(t)
print("GOLDEN_START")
for x, v in zip(xin, y.tolist()):
    print(f"x={x:13.6e}  ref={v:.6e}")
print("GOLDEN_END")

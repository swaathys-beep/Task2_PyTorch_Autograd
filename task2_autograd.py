
import torch

# ==========================================
# 1. BASIC AUTOGRAD
# ==========================================

print("===== BASIC AUTOGRAD =====")

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

loss = (w * 2 + b - 10) ** 2

loss.backward()

print("Loss:", loss.item())
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())


# ==========================================
# 2. MANUAL GRADIENT DESCENT USING AUTOGRAD
# ==========================================

print("\n===== MANUAL GRADIENT DESCENT =====")

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.01
steps = 30

for step in range(steps):

    # Calculate loss
    loss = (w * 2 + b - 10) ** 2

    # Calculate gradients
    loss.backward()

    # Update weights without tracking gradients
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    # Clear gradients for the next iteration
    w.grad.zero_()
    b.grad.zero_()

    if (step + 1) % 5 == 0:
        print(
            f"Step {step + 1}: "
            f"Loss = {loss.item():.4f}, "
            f"w = {w.item():.4f}, "
            f"b = {b.item():.4f}"
        )

print("\nFinal weight:", w.item())
print("Final bias:", b.item())


# ==========================================
# 3. WHAT HAPPENS IF WE FORGET ZERO_GRAD?
# ==========================================

print("\n===== GRADIENT ACCUMULATION =====")

p = torch.tensor(1.0, requires_grad=True)

for step in range(3):

    loss = p * 2

    loss.backward()

    print(
        f"Step {step + 1}: "
        f"Gradient = {p.grad.item()}"
    )

print("\nNotice: Gradients keep accumulating!")
print("We did not use p.grad.zero_().")


# ==========================================
# 4. REQUIRES_GRAD AND DETACH
# ==========================================

print("\n===== REQUIRES_GRAD AND DETACH =====")

x = torch.tensor(5.0, requires_grad=True)

y = x * 3

detached_y = y.detach()

print("Original tensor:", x)
print("Original requires_grad:", x.requires_grad)

print("Calculated tensor:", y)
print("Detached tensor:", detached_y)
print("Detached requires_grad:", detached_y.requires_grad)


# ==========================================
# 5. THREE-LINE EXPLANATION
# ==========================================

print("\n===== CONCEPT EXPLANATION =====")

print("1. requires_grad=True tells PyTorch to track operations for gradients.")
print("2. backward() calculates gradients automatically.")
print("3. detach() separates a tensor from the computation graph.")


print("\n===== TASK 2 COMPLETED SUCCESSFULLY =====")

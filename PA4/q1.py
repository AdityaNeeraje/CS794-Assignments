import torch
import math
import time
torch.manual_seed(0)

def standard_softmax(q, k, v):
    return torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1) @ v

def inbuilt_softmax(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)

def flashattention(q, k, v):
    N = q.shape[2]
    M = 32*1024
    Bc = M//(4*d)
    Br = min(Bc, d)
    Tc = (N + Bc - 1) // Bc
    Tr = (N + Br - 1) // Br
    scale = 1 / math.sqrt(q.shape[-1])
    M = torch.zeros((q.shape[0], q.shape[1], N), device=q.device, dtype=torch.float32)
    L = torch.zeros_like(M)
    O = torch.zeros_like(q)
    for j in range(Tc):
        for i in range(Tr):
            S = q[:, :, i*Br:(i+1)*Br, :] @ (k[:, :, j*Bc:(j+1)*Bc, :].transpose(-2, -1)) * scale
            m = S.max(dim=-1).values
            S = torch.exp(S - m[:, :, :, None])
            l = S.sum(dim=-1)
            m_new = torch.max(M[:, :, i*Br:(i+1)*Br], m)
            L[:, :, i*Br:(i+1)*Br] = L[:, :, i*Br:(i+1)*Br] * torch.exp(M[:, :, i*Br:(i+1)*Br] - m_new) + l * torch.exp(m - m_new)
            O[:, :, i*Br:(i+1)*Br, :] = O[:, :, i*Br:(i+1)*Br, :] * torch.exp(M[:, :, i*Br:(i+1)*Br] - m_new)[:, :, :, None] + (S @ v[:, :, j*Bc:(j+1)*Bc, :]) * torch.exp(m - m_new)[:,:,:,None]
            M[:, :, i*Br:(i+1)*Br] = m_new
    return O / L[:,:,:,None]

b, nh, d = (8, 16, 64)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.cuda.set_device(3)
print(device)
for N in [32, 64, 128, 256, 512, 1024, 2048, 4096]:
    if N == 32 or N == 64:
        continue
    q = torch.randn(b, nh, N, d, device=device, dtype=torch.float32)
    k = torch.randn(b, nh, N, d, device=device, dtype=torch.float32)
    v = torch.randn(b, nh, N, d, device=device, dtype=torch.float32)
    out = standard_softmax(q, k, v)
    torch.cuda.synchronize()
    num_iters = 1
    for _ in range(num_iters):
        out = standard_softmax(q, k, v)
    torch.cuda.synchronize()
    target_out = inbuilt_softmax(q, k, v)
    start = time.time()
    myout = flashattention(q, k, v)
    # with open(f"q1_N_{N}.txt", "w") as f:
    #     f.write(f"Output for N={N}:\n")
    #     f.write(str(out[0, 0].cpu().numpy()))
    #     f.write(f"\nTarget Output for N={N}:\n")
    #     f.write(str(target_out[0, 0].cpu().numpy()))
    # assert torch.allclose(out, target_out, atol=1e-3), f"Outputs do not match for N={N}"
    # assert torch.allclose(myout, target_out, atol=1e-3), f"FlashAttention outputs do not match for N={N}"
    print(f"N={N}, time={((time.time() - start)/num_iters):.6f} seconds")

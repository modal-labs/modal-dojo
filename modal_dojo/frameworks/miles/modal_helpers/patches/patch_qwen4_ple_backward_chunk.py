"""
image: radixark/miles:dev-202612040052
commit: https://github.com/radixark/miles/pull/5246/commits/849f27ca0b3114626cc68a4cecd118e9b6ae0ac9
file: miles/kernels/embedding/ple_gate_conv.py

The PLE gate-conv backward allocates about ten fp32 [T, 4 * hidden] tensors at once.
At a 262k window that is the largest allocation of the whole step. Run the norm and
gate backward kernels 8,192 rows at a time and free each intermediate after its last
use, so at most four are alive. Per-token gradients are unchanged; the weight
gradients are the same sums taken chunk by chunk.
"""

from pathlib import Path

TARGET = Path("/root/miles/miles/kernels/embedding/ple_gate_conv.py")
MARKER = "PATCHED_MODAL_DOJO_QWEN4_PLE_BACKWARD_CHUNK"
OLD = """        x_hat = (gated.view(T, n, C) * rstdc.unsqueeze(-1)).view(T, W)
        dwc = (dnormed * x_hat).sum(dim=0).to(wc.dtype)
        dgated_norm = torch.empty(T, W, dtype=torch.float32, device=dev)
        if T > 0:
            grouped_rmsnorm_bwd_kernel[(T * n,)](
                gated, wc, rstdc, dnormed, dgated_norm, T, N=n, C=C, BLOCK_C=block_c(C)
            )
        dgated += dgated_norm

        dkey = torch.empty_like(key)
        dquery = torch.empty_like(hc_state)
        dvalue_pern = torch.empty(T, n, C, dtype=torch.float32, device=dev)
        dwk_part = torch.empty(T, W, dtype=torch.float32, device=dev)
        dwq_part = torch.empty(T, W, dtype=torch.float32, device=dev)
        if T > 0:
            _ple_gate_bwd_kernel[(T * n,)](
                dgated,
                key,
                hc_state,
                value,
                wk,
                wq,
                gate,
                rstdk,
                rstdq,
                dkey,
                dquery,
                dvalue_pern,
                dwk_part,
                dwq_part,
                T,
                N=n,
                C=C,
                SQRTC=math.sqrt(C),
                BLOCK_C=block_c(C),
            )
        dvalue = dvalue_pern.sum(dim=1).to(value.dtype)
        dwk = dwk_part.sum(dim=0).to(wk.dtype)
        dwq = dwq_part.sum(dim=0).to(wq.dtype)
"""
NEW = """        del normed, _g, _rk, _rq
        rows = 8192
        dwc_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        for s in range(0, T, rows):
            e = min(s + rows, T)
            m = e - s
            x_hat = (gated[s:e].view(m, n, C) * rstdc[s:e].unsqueeze(-1)).view(m, W)
            dwc_sum += (dnormed[s:e] * x_hat).sum(dim=0)
            del x_hat
            dgated_norm = torch.empty(m, W, dtype=torch.float32, device=dev)
            grouped_rmsnorm_bwd_kernel[(m * n,)](
                gated[s:e], wc, rstdc[s:e], dnormed[s:e], dgated_norm, m, N=n, C=C, BLOCK_C=block_c(C)
            )
            dgated[s:e] += dgated_norm
            del dgated_norm
        dwc = dwc_sum.to(wc.dtype)
        del gated, dnormed

        dkey = torch.empty_like(key)
        dquery = torch.empty_like(hc_state)
        dvalue = torch.empty_like(value)
        dwk_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        dwq_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        for s in range(0, T, rows):
            e = min(s + rows, T)
            m = e - s
            dvalue_pern = torch.empty(m, n, C, dtype=torch.float32, device=dev)
            dwk_part = torch.empty(m, W, dtype=torch.float32, device=dev)
            dwq_part = torch.empty(m, W, dtype=torch.float32, device=dev)
            _ple_gate_bwd_kernel[(m * n,)](
                dgated[s:e],
                key[s:e],
                hc_state[s:e],
                value[s:e],
                wk,
                wq,
                gate[s:e],
                rstdk[s:e],
                rstdq[s:e],
                dkey[s:e],
                dquery[s:e],
                dvalue_pern,
                dwk_part,
                dwq_part,
                m,
                N=n,
                C=C,
                SQRTC=math.sqrt(C),
                BLOCK_C=block_c(C),
            )
            dvalue[s:e] = dvalue_pern.sum(dim=1).to(value.dtype)
            dwk_sum += dwk_part.sum(dim=0)
            dwq_sum += dwq_part.sum(dim=0)
            del dvalue_pern, dwk_part, dwq_part
        del dgated
        dwk = dwk_sum.to(wk.dtype)
        dwq = dwq_sum.to(wq.dtype)
"""


def patch_source(source: str) -> str:
    if MARKER in source:
        return source
    if source.count(OLD) != 1:
        raise ValueError("Miles PLE gate-conv backward changed")
    return f"# {MARKER}\n" + source.replace(OLD, NEW, 1)


def apply(target: Path = TARGET) -> None:
    target.write_text(patch_source(target.read_text()))
    print(f"Patched {target}: run the PLE backward in row chunks")


if __name__ == "__main__":
    apply()

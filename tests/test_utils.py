import pytest
import torch

from elpycode.utils import symmetric_tridiagonal_matvec, tridiagonal_solve


@pytest.mark.parametrize("n", [1, 2, 3, 5, 64, 127, 580])
def test_tridiagonal_solve_matches_dense(n):
    g = torch.Generator().manual_seed(n)
    d = torch.rand(n, generator=g) + 3.0
    s = torch.rand(n, generator=g)
    b = torch.rand(n, generator=g)
    A = torch.diag(d) + torch.diag(s[:-1], 1) + torch.diag(s[:-1], -1)
    lower = torch.cat([torch.zeros(1), s[:-1]])
    x = tridiagonal_solve(lower, d, s, b)
    assert torch.allclose(A @ x, b, rtol=1e-12, atol=1e-12)
    assert torch.allclose(symmetric_tridiagonal_matvec(d, s, x), A @ x, rtol=1e-13)


def test_tridiagonal_solve_batched():
    g = torch.Generator().manual_seed(0)
    d = torch.rand(4, 33, generator=g) + 3.0
    lo = torch.rand(4, 33, generator=g)
    up = torch.rand(4, 33, generator=g)
    b = torch.rand(4, 33, generator=g)
    x = tridiagonal_solve(lo, d, up, b)
    for k in range(4):
        A = torch.diag(d[k]) + torch.diag(up[k, :-1], 1) + torch.diag(lo[k, 1:], -1)
        assert torch.allclose(A @ x[k], b[k], rtol=1e-12, atol=1e-12)

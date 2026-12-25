"""Checks that would invalidate the study if they failed. Run: python test_sublim.py"""

import torch

import sublim
from sublim import Mnist, Optimizer, Probe, Run, initial_params, train_student

torch.manual_seed(0)
FAKE = Mnist(torch.rand(512, 784) * 2 - 1, torch.randint(10, (512,)), torch.rand(256, 784) * 2 - 1, torch.randint(10, (256,)))


def fake_teacher(run: Run) -> dict:
    start = initial_params(run)
    return {k: v + (0.02 * torch.randn_like(v) if k in sublim.BODY else 0) for k, v in start.items()}


def quadratic_path(make_opt) -> list:
    """Two tensors with very different gradient scales, so pooling mistakes would show."""
    gen = torch.Generator().manual_seed(1)
    ps = [torch.randn(6, 5, generator=gen), torch.randn(7, generator=gen)]
    step = make_opt(ps)
    for _ in range(50):
        step([p * 3.0 + 0.1 for p in ps[:1]] + [p * 1e-3 for p in ps[1:]])
    return ps


def test_adam_matches_torch():
    def ours(ps):
        return Optimizer(ps, "adam", 1e-2).step

    def reference(ps):
        params = [torch.nn.Parameter(p) for p in ps]
        opt = torch.optim.Adam(params, lr=1e-2)

        def step(grads):
            for q, g in zip(params, grads):
                q.grad = g.clone()
            opt.step()
            for p, q in zip(ps, params):
                p.copy_(q.detach())

        return step

    for a, b in zip(quadratic_path(ours), quadratic_path(reference)):
        assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


def test_sgd_matches_torch():
    ps = [torch.randn(4, 3)]
    qs = [torch.nn.Parameter(ps[0].clone())]
    ours, ref = Optimizer(ps, "sgd", 0.1), torch.optim.SGD(qs, lr=0.1)
    for _ in range(10):
        g = torch.randn(4, 3)
        ours.step([g])
        qs[0].grad = g.clone()
        ref.step()
    assert torch.allclose(ps[0], qs[0].detach(), atol=1e-6)


def test_heavyball_matches_torch_momentum():
    ps = [torch.randn(4, 3)]
    qs = [torch.nn.Parameter(ps[0].clone())]
    ours, ref = Optimizer(ps, "heavyball", 0.1), torch.optim.SGD(qs, lr=0.01, momentum=0.9)
    for _ in range(10):
        g = torch.randn(4, 3)
        ours.step([g])
        qs[0].grad = g.clone()
        ref.step()
    assert torch.allclose(ps[0], qs[0].detach(), atol=1e-6)


def test_replayed_noise():
    """With `unique` images, a batch of 64 replays exactly the images that batches of 16 would have seen once."""
    seen = []
    real, sublim.noise = sublim.noise, lambda n, gen: seen.append(real(n, gen)) or seen[-1]
    try:
        for batch, unique in ((16, 0), (64, 128)):
            run = Run("test", width=16, steps=8, batch=batch, unique=unique)
            seen.append(None)
            train_student(run, FAKE, fake_teacher(run))
    finally:
        sublim.noise = real
    cut = [i for i, s in enumerate(seen) if s is None]
    fresh, replay = (torch.cat([s for s in part if s is not None and len(s) == n]) for part, n in ((seen[: cut[1]], 16), (seen[cut[1]:], 64)))
    assert torch.equal(replay, fresh.repeat(4, 1)) and len(fresh) == 128


def test_pooling_scopes():
    """On the first step every normalized rule moves its pooling scope by RMS lr."""
    grads = [torch.randn(50, 40) * 5.0, torch.randn(30) * 1e-3]
    for kind in ("global", "tensor", "adam"):
        ps = [torch.zeros(50, 40), torch.zeros(30)]
        Optimizer(ps, kind, 0.01).step(grads)
        rms = [p.square().mean().sqrt().item() for p in ps]
        if kind == "global":
            total = (sum(p.square().sum() for p in ps) / 2030).sqrt().item()
            assert abs(total - 0.01) < 1e-5 and rms[1] < 1e-5, rms
        else:
            assert all(abs(r - 0.01) < 1e-4 for r in rms), (kind, rms)


def test_probe_endpoints():
    run = Run("test", width=32)
    teacher, start = fake_teacher(run), initial_params(run)
    probe = Probe(run, FAKE, start, teacher)
    assert abs(probe.fvu(start) - 1) < 1e-6 and probe.fvu(teacher) < 1e-10
    assert probe.progress(start, "W1") == (0.0, 0.0)
    assert all(abs(v - 1) < 1e-5 for v in probe.progress(teacher, "W1"))


def test_student_touches_only_what_it_may():
    """Spy on the optimizer: the class head is never handed over, and frozen tensors are left out."""
    seen = {}
    original = Optimizer.__init__

    def spy(self, params, kind, lr, mult=None):
        original(self, params, kind, lr, mult)
        seen["shapes"], seen["mult"] = [tuple(p.shape) for p in params], self.mult

    Optimizer.__init__ = spy
    try:
        run = Run("test", width=32, steps=20, lr=0.1, freeze="W1,b1", mult="W2=7")
        out = train_student(run, FAKE, fake_teacher(run))
    finally:
        Optimizer.__init__ = original
    assert seen["shapes"] == [(32, 32), (32,), (3, 32), (3,)], seen
    assert seen["mult"] == [7.0, 1.0, 1.0, 1.0], seen
    assert out["traj"]["move1"][-1] == 0 and out["traj"]["move2"][-1] > 0
    assert out["traj"]["fvu"][-1] < out["traj"]["fvu"][0]


def test_runs_are_reproducible():
    run = Run("test", width=32, steps=30, opt="adam", lr=1e-3)
    a, b = (train_student(run, FAKE, fake_teacher_fixed) for fake_teacher_fixed in [fake_teacher(run)] * 2)
    assert a["traj"] == b["traj"]


if __name__ == "__main__":
    torch.set_num_threads(2)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

"""Проверки графовой сети на небольших синтетических примерах."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from hackathon_ml.gnn import GraphClassifier, fit_graph_model


def shape_graph(n, winner):
    pairs = [(0 if winner else i - 1, i) for i in range(1, n)]
    edges = torch.tensor([*pairs, *((b, a) for a, b in pairs)], dtype=torch.long).T.contiguous()
    return Data(x=torch.ones((n, 1)), edge_index=edges, y=torch.tensor([float(winner)]))


def permuted(graph, perm):
    return Data(x=graph.x[perm], edge_index=perm.argsort()[graph.edge_index], y=graph.y)


@pytest.mark.parametrize("message_passing", [True, False])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA недоступна"),
            ],
        ),
    ],
)
def test_variable_batch_permutation_and_gradients(message_passing, device):
    torch.manual_seed(7)
    star = shape_graph(6, True)
    star.x = torch.arange(6, dtype=torch.float32).reshape(-1, 1) / 5
    singleton = Data(
        x=torch.ones((1, 1)), edge_index=torch.empty((2, 0), dtype=torch.long), y=torch.tensor([0.0])
    )
    star.tabular, singleton.tabular = torch.tensor([[2.0, 1.0]]), torch.tensor([[0.0, 4.0]])
    changed = permuted(star, torch.tensor([4, 0, 5, 1, 3, 2]))
    changed.tabular = star.tabular
    model = GraphClassifier(1, message_passing=message_passing, tabular_dim=2).to(device)
    batch = Batch.from_data_list([star, singleton]).to(device)
    permuted_batch = Batch.from_data_list([changed, singleton]).to(device)
    logits = model(batch)
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    torch.testing.assert_close(logits, model(permuted_batch))
    torch.testing.assert_close(logits[1:], model(singleton.to(device)))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch.y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.output.weight.grad.abs().sum() > 0


def test_pooling_control_ignores_edges_and_gin_learns_topology_reproducibly():
    test = Batch.from_data_list(
        [
            permuted(shape_graph(6, False), torch.tensor([3, 2, 5, 0, 1, 4])),
            permuted(shape_graph(6, True), torch.tensor([4, 3, 5, 2, 1, 0])),
        ]
    )
    torch.manual_seed(17)
    control = GraphClassifier(1, message_passing=False)
    torch.testing.assert_close(control(test)[0], control(test)[1], rtol=0, atol=0)

    def train():
        torch.manual_seed(17)
        batches = DataLoader(
            [shape_graph(n, label) for n in (5, 6, 7) for label in (False, True)],
            batch_size=6,
            shuffle=True,
            generator=torch.Generator().manual_seed(17),
        )
        model = GraphClassifier(1)
        curve = fit_graph_model(model, batches, epochs=60, lr=0.01, device="cpu")
        model.eval()
        with torch.no_grad():
            scores = model(test)
        return curve, scores

    curve, scores = train()
    again, repeated_scores = train()
    assert curve == again and curve[-1] < 0.25 and curve[-1] < curve[0]
    torch.testing.assert_close(scores, repeated_scores, rtol=0, atol=0)
    assert scores[0] < -1 and scores[1] > 1


def test_fit_rejects_a_one_shot_iterator_before_updating_weights():
    model = GraphClassifier(1)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    batches = iter([Batch.from_data_list([shape_graph(6, True)])])
    with pytest.raises(TypeError, match="re-iterable"):
        fit_graph_model(model, batches, epochs=2, lr=0.01, device="cpu")
    assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA недоступна")
def test_cuda_fit_runs_adam_on_a_cpu_dataloader():
    torch.manual_seed(7)
    model = GraphClassifier(1)
    before = model.output.weight.detach().clone()
    batches = DataLoader([shape_graph(5, False), shape_graph(6, True)], batch_size=2)
    losses = fit_graph_model(model, batches, epochs=1, lr=0.01, device="cuda")
    assert model.output.weight.is_cuda and torch.isfinite(torch.tensor(losses)).all()
    assert not torch.equal(before, model.output.weight.detach().cpu())

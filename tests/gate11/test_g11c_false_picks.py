"""Gate 11c: categories of the wrong picks (benchmarks/embed_false_picks.py)."""

import torch

from benchmarks.embed_false_picks import CATEGORIES, classify


def test_every_category():
    centres = torch.tensor([[20.0, 20, 20], [20, 60, 60]])
    radii, numbers = torch.tensor([10.0, 8.0]), torch.tensor([1, 2])
    masks = torch.zeros(2, 100, 100, 100, dtype=torch.bool)
    masks[0, 80:, :50], masks[1, 80:] = True, True  # filament wins where both are set
    pred = torch.tensor([[20.0, 20, 20], [20, 20, 23], [20, 20, 29], [20, 60, 60], [20, 60, 67], [90, 10, 10],
                         [90, 90, 90], [50, 50, 50]])
    tp = torch.zeros(8, dtype=torch.bool)
    tp[0] = True
    cat, hit = classify(pred, tp, 1, centres, radii, numbers, masks)
    assert [CATEGORIES[i] for i in cat] == list(CATEGORIES)
    assert hit.tolist() == [1, 1, 1, 2, 2, 0, 0, 0]


def test_own_species_has_priority():
    centres = torch.tensor([[20.0, 20, 20], [20, 20, 30]])
    cat, hit = classify(torch.tensor([[20.0, 20, 29]]), torch.zeros(1, dtype=torch.bool), 1, centres,
                        torch.tensor([10.0, 10.0]), torch.tensor([1, 2]))
    assert CATEGORIES[int(cat)] == "same_offcentre" and hit.tolist() == [1]

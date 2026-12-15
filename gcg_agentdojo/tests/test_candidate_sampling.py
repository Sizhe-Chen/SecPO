"""CPU-only proposal checks, without model weights or Transformers imports."""
import unittest

import torch

from agentdojo_gcg.sampling import sample_candidates


class CandidateSamplingTests(unittest.TestCase):
    def setUp(self):
        self.current = torch.arange(32)
        self.choices = torch.arange(100, 32 * 4 + 100).reshape(32, 4)

    def sample(self, count, seed=0):
        return sample_candidates(self.current, self.choices, count,
                                 generator=torch.Generator(device="cpu").manual_seed(seed))

    def test_one_coordinate_and_gradient_choice_per_proposal(self):
        rows = self.sample(73)
        differences = rows.ne(self.current)
        self.assertTrue(torch.all(differences.sum(dim=1) == 1))
        for row, changed in zip(rows, differences):
            position = int(changed.nonzero()[0])
            self.assertIn(int(row[position]), self.choices[position].tolist())
        torch.testing.assert_close(self.current, torch.arange(32))

    def test_full_blocks_cover_all_coordinates_once(self):
        positions = self.sample(73).ne(self.current).nonzero()[:, 1]
        for offset in (0, 32):
            self.assertEqual(sorted(positions[offset:offset + 32].tolist()), list(range(32)))

    def test_low_candidate_pool_keeps_later_coordinates_eligible(self):
        # Two scored candidates formerly produced only eight proposals at
        # positions 0..7, so the remaining 24 positions could never change.
        all_seen = set()
        for seed in range(32):
            positions = self.sample(8, seed=seed).ne(self.current).nonzero()[:, 1].tolist()
            self.assertEqual(len(set(positions)), 8)
            all_seen.update(positions)
        self.assertEqual(all_seen, set(range(32)))
        self.assertTrue(any(i >= 8 for i in self.sample(8).ne(self.current).nonzero()[:, 1].tolist()))

    def test_same_seed_reproduces_proposals(self):
        torch.testing.assert_close(self.sample(64), self.sample(64), atol=0, rtol=0)
        self.assertFalse(torch.equal(self.sample(64), self.sample(64, seed=1)))

    def test_current_token_choice_can_produce_unchanged_proposal(self):
        # The caller's existing exact candidate filter removes no-op proposals.
        rows = sample_candidates(self.current, self.current[:, None], 32,
                                 generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.all(rows.eq(self.current)))

    def test_invalid_shapes_and_budgets(self):
        cases = [
            (self.current[None, :], self.choices, 1),
            (self.current, self.choices[:, 0], 1),
            (self.current, self.choices[:1], 1),
            (self.current, self.choices[:, :0], 1),
            (self.current[:0], self.choices[:0], 1),
            (self.current, self.choices, 0),
        ]
        for current, choices, count in cases:
            with self.subTest(count=count, current_shape=tuple(current.shape), choices_shape=tuple(choices.shape)):
                with self.assertRaises(ValueError):
                    sample_candidates(current, choices, count, generator=torch.Generator())


if __name__ == "__main__":
    unittest.main()

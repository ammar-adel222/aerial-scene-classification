import unittest
import numpy as np

from reproduce import vote


class RetrievalTests(unittest.TestCase):
    def test_closest_neighbor_can_outvote_four(self):
        gallery = np.array([[1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [-1, 0]])
        result = vote(
            gallery,
            np.array([[2, 0]]),
            np.array([0, 1, 1, 1, 1, 2]),
            3,
            np.zeros(2),
            np.ones(2),
            np.eye(2),
            2,
        )
        self.assertGreater(result[0, 0], 0.99)
        self.assertEqual(result[0, 2], 0)
        np.testing.assert_allclose(result.sum(axis=1), 1)

    def test_whitening_changes_the_nearest_direction(self):
        gallery = np.repeat(np.eye(2), 5, axis=0)
        labels = np.repeat([0, 1], 5)
        for variance, expected in [(1, 1), (100, 0)]:
            result = vote(
                gallery,
                np.array([[1, 2]]),
                labels,
                2,
                np.zeros(2),
                np.array([1, variance]),
                np.eye(2),
                2,
            )
            self.assertEqual(result.argmax(), expected)


if __name__ == "__main__":
    unittest.main()

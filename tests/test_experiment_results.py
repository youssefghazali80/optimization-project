import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiment_results import best_result, load_results, record_run


class ResultChecks(unittest.TestCase):
    def test_selects_each_algorithms_own_fitness(self):
        designs = [[1, 250, 260], [2, 240, 260]]
        self.assertEqual(best_result(designs, [0.2, 0.1])[0].tolist(), designs[1])
        self.assertEqual(best_result(designs, [0.1, 0.2])[0].tolist(), designs[0])

    def test_records_and_appends_without_precreated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            record_run("TLBO", [1, 250, 260], 0.2, [0.4, 0.2], directory)
            record_run("TLBO", [2, 240, 260], 0.1, [0.2, 0.1], directory)
            designs, fitness, track = load_results("TLBO", directory)
            np.testing.assert_array_equal(designs, [[1, 250, 260], [2, 240, 260]])
            np.testing.assert_allclose(fitness, [0.2, 0.1])
            np.testing.assert_allclose(track, [0.4, 0.2, 0.2, 0.1])

    def test_rejects_mismatched_legacy_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            np.savetxt(Path(directory) / "Ga_best_fitness", [0.2])
            with self.assertRaises(ValueError):
                record_run("Ga", [1, 250, 260], 0.1, [0.1], directory)


if __name__ == "__main__":
    unittest.main()

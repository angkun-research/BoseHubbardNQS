"""Run with python pythonTest/test_gj_cnn.py on CPU."""
import unittest

import torch

from NeuralNetworkClass import GJDihedralConv1D
from TrainEDstates import make_ed_dataset, train_model_on_ed
from vmc_utils_gpu import Obtain_Sampling_batch_gpu, occupancy_tensor_to_onehot, sr_update


class TestGJCNN(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model = GJDihedralConv1D(8, 5, width=6)

    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, _, _, ground = make_ed_dataset(8, 8, 4, t=1, U=1.6375, target="logabs")
        cls.target = torch.as_tensor(abs(ground), dtype=torch.float32)

    @torch.no_grad()
    def overlap(self):
        logs = self.model(torch.as_tensor(self.x))
        return torch.dot(torch.softmax(2 * logs, 0).sqrt(), self.target).item()

    def test_ed_fit(self):
        before = self.overlap()
        train_model_on_ed(self.model, self.x, self.y, target="logabs", lr=0.02, epochs=40)
        self.assertGreater(self.overlap(), before)

    def test_vmc_sr(self):
        walkers = torch.ones(32, 8, dtype=torch.long)
        for _ in range(40):
            _, energies, walkers, samples = Obtain_Sampling_batch_gpu(
                self.model, 8, 4, walkers, n_steps=8, U=1.6375
            )
            self.assertTrue((samples.sum(1) == 8).all())
            self.assertTrue(torch.isfinite(energies).all())
            sr_update(self.model, samples, energies, 8, 4, lr=0.025, tau=0.1)
        self.assertGreater(self.overlap(), 0.95)
        self.assertGreater(self.model.readout.weight.norm().item(), 0)
        x = occupancy_tensor_to_onehot(samples, 4)
        values = self.model(x)
        self.assertTrue(torch.isfinite(values).all())
        torch.testing.assert_close(values, self.model(x.flip(1)))
        torch.testing.assert_close(values, self.model(x.roll(1, 1)))


if __name__ == "__main__":
    unittest.main()

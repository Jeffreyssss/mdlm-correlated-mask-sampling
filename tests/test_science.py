import unittest
import numpy as np
import torch

from src.privacy import RDPAccountant, account, calibrated_noise, poisson_indices, private_update
from src.science import clip, clipping_metrics, masks, variance_terms, record_loss
from src.lora import LoRALinear


class ScienceTests(unittest.TestCase):
    def test_masks(self):
        rng = torch.Generator().manual_seed(2)
        uniform = torch.rand((4,100_000),generator=rng)
        for p in (.24975,.4995,.74925):
            c = masks(uniform,p,True)
            i = masks(uniform,p)
            torch.testing.assert_close(c[1],uniform[0]>1-p)
            torch.testing.assert_close(c[2],i[2])
            torch.testing.assert_close(c.float().mean(1),torch.full((4,),p),atol=.01,rtol=0)
            self.assertAlmostEqual(float((c[0]&c[1]).float().mean()),max(0,2*p-1),places=2)
            self.assertAlmostEqual(float((i[0]&i[1]).float().mean()),p*p,places=2)

    def test_average_before_global_clip(self):
        grad = torch.tensor([[10.,0.],[-8.,2.]]).mean(0)
        result, count = private_update([grad,torch.tensor([0.,0.])],torch.zeros(2),1.,0.,2.,
                                       torch.Generator().manual_seed(0))
        torch.testing.assert_close(result,torch.ones(2)/(2*2**.5))
        self.assertEqual(count,1)
        self.assertAlmostEqual(clip(grad,1).norm().item(),1,places=6)

    def test_empty_noise_scaling_and_sampling(self):
        a,b=(torch.Generator().manual_seed(7) for _ in range(2))
        result,_=private_update([],torch.zeros(5),3,2,4,a)
        torch.testing.assert_close(result,torch.randn(5,generator=b)*1.5)
        self.assertEqual(poisson_indices(3,0,a),[])
        self.assertEqual(poisson_indices(3,1,a),[0,1,2])

    def test_covariance_and_clipping(self):
        v = np.random.default_rng(9).normal(size=(10,4,5))
        self.assertAlmostEqual(variance_terms(v)["mean_variance"],v.mean(1).var(0,ddof=1).sum())
        m=clipping_metrics(np.array([[3.,0.],[0.,2.]]),np.array([2.,0.]),1.)
        self.assertAlmostEqual(m["mse"],1)
        self.assertAlmostEqual(m["total_bias"]**2,m["estimator_bias"]**2+m["shared_bias"]**2+m["cross_term"])

    def test_accountant_restore_and_recalibration(self):
        for q in (.125,.5):
            sigma=calibrated_noise(6.,1e-5,q,3)
            original=RDPAccountant()
            for _ in range(3):
                account(original,sigma,q)
            restored=RDPAccountant()
            restored.load_state_dict(original.state_dict())
            self.assertAlmostEqual(restored.get_epsilon(1e-5),original.get_epsilon(1e-5))
            self.assertLessEqual(restored.get_epsilon(1e-5),6.001)
            self.assertGreater(restored.get_epsilon(1e-5),5.99)

    def test_lora_initialization_and_update(self):
        module=torch.nn.Linear(3,2).requires_grad_(False)
        lora=LoRALinear(module,2,2)
        tokens=torch.ones((1,3))
        torch.testing.assert_close(module(tokens),lora(tokens))
        optimizer=torch.optim.SGD(lora.parameters(),lr=.1)
        lora(tokens).square().sum().backward()
        self.assertTrue(torch.all(lora.a.grad==0))
        self.assertIsNone(module.weight.grad)
        self.assertGreater(lora.b.grad.norm().item(),0)
        optimizer.step()
        self.assertGreater(lora.b.norm().item(),0)


if __name__=="__main__":
    unittest.main()

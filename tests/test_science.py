import unittest
import numpy as np
import torch

from src.privacy import RDPAccountant, account, calibrated_noise, poisson_indices, private_update
from src.science import (clip, clipped_difference_squared, clipping_metrics, masks, variance_terms,
                         record_loss)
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
        reference=np.array([2.,0.])
        m=clipping_metrics(np.array([[3.,0.],[0.,2.]]),(reference,reference),1.)
        self.assertAlmostEqual(m["mse"],1)
        self.assertAlmostEqual(m["shared_bias_squared"],1)

    def test_squared_bias_matches_pairwise_definition(self):
        rng=np.random.default_rng(4)
        estimates=rng.normal(size=(6,5))*3
        first,second=rng.normal(size=(2,5))*3
        def clipped(x,c):
            return x*min(1,c/np.linalg.norm(x))
        for c in (.5,2.,6.,float("inf")):
            v=[clipped(x,c) for x in estimates]
            a,b=clipped(first,c),clipped(second,c)
            pairs=[(r,s) for r in range(6) for s in range(6) if r!=s]
            m=clipping_metrics(estimates,(first,second),c)
            self.assertAlmostEqual(m["estimator_bias_squared"],np.mean([(v[r]-a)@(v[s]-b) for r,s in pairs]))
            self.assertAlmostEqual(m["total_bias_squared"],np.mean([(v[r]-first)@(v[s]-second) for r,s in pairs]))
            self.assertAlmostEqual(m["mse"],np.mean([(x-a)@(x-b) for x in v]))
            self.assertAlmostEqual(m["total_bias_squared"],
                                   m["estimator_bias_squared"]+m["shared_bias_squared"]+m["cross_term"])
            self.assertAlmostEqual(m["rate"],np.mean([np.linalg.norm(x)>c for x in estimates]))
            self.assertAlmostEqual(m["signal_squared"],np.mean([v[r]@v[s] for r,s in pairs]))
            self.assertAlmostEqual(m["variance"],np.var(v,axis=0,ddof=1).sum())

    def test_expected_difference_uses_distinct_repeats(self):
        rng=np.random.default_rng(5)
        shared=rng.normal(size=(7,4))
        a,b=shared+rng.normal(size=(7,4)),2*shared+rng.normal(size=(7,4))
        def clipped(x,c):
            return x*min(1,c/np.linalg.norm(x))
        pairs=[(r,s) for r in range(7) for s in range(7) if r!=s]
        for c in (.5,2.,float("inf")):
            u,v=[clipped(x,c) for x in a],[clipped(x,c) for x in b]
            self.assertAlmostEqual(clipped_difference_squared(a@a.T,b@b.T,a@b.T,c),
                                   np.mean([(u[r]-v[r])@(u[s]-v[s]) for r,s in pairs]))
        # Estimators with one expectation differ by zero on average despite sharing draws per repeat.
        values=[]
        for _ in range(2000):
            shared=rng.normal(size=(8,3))
            a,b=1+shared+rng.normal(size=(8,3)),1+shared+rng.normal(size=(8,3))*2
            values.append(clipped_difference_squared(a@a.T,b@b.T,a@b.T,float("inf")))
        self.assertLess(abs(np.mean(values)),4*np.std(values)/np.sqrt(len(values)))

    def test_squared_bias_has_no_monte_carlo_floor(self):
        # Unbiased estimators and noisy references: the true bias is exactly zero without clipping.
        rng=np.random.default_rng(5)
        truth=rng.normal(size=50)
        for spread in (1.,3.):
            trials=[clipping_metrics(truth+rng.normal(size=(8,50))*spread,
                                     truth+rng.normal(size=(2,50))*.5,float("inf")) for _ in range(2000)]
            floor=np.mean([m["noise_floor"] for m in trials])
            self.assertAlmostEqual(floor/(50*spread**2/8),1,delta=.05)
            for key in ("estimator_bias_squared","total_bias_squared"):
                self.assertLess(abs(np.mean([m[key] for m in trials])),.05*floor)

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

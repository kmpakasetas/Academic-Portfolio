import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from synthetic_data import GroundTruthField, sample_scenes
from social_model_v03 import rk4_fixed
from complex_synthetic_data import generate_dataset, ALL_MOTIONS
from controlled_models import make_model,parameter_count,VARIANTS

class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.times=torch.linspace(0,4,11)
        self.dev=torch.device('cpu')

    def test_baseline_exact_previous_generator(self):
        x0=sample_scenes(3,3,111)
        old=rk4_fixed(GroundTruthField(),x0,self.times,.2)
        new=generate_dataset('baseline',3,3,111,self.times,.2,self.dev)
        self.assertTrue(torch.equal(old,new))

    def test_profiles_shapes_determinism(self):
        for motion in ALL_MOTIONS:
            with self.subTest(motion=motion):
                x=generate_dataset(motion,3,8,432,self.times,.2,self.dev)
                y=generate_dataset(motion,3,8,432,self.times,.2,self.dev)
                self.assertEqual(x.shape,(11,3,8,2))
                self.assertTrue(torch.equal(x,y))
                self.assertTrue(torch.isfinite(x).all())

    def test_more_agents_without_model_scaling(self):
        for name in VARIANTS:
            with self.subTest(name=name):
                torch.manual_seed(42)
                m=make_model(name)
                k=parameter_count(m)
                with torch.no_grad():
                    for n in (3,5,8,12):
                        h=torch.randn(6,2,n,2)
                        p,_,_=m(h,self.times[5:],sample=False)
                        self.assertEqual(p.shape,(6,2,n,2))
                        self.assertTrue(torch.allclose(p[0],h[-1],atol=1e-5))
                        self.assertEqual(k,parameter_count(m))

    def test_fixed_density_mode(self):
        x=generate_dataset('mixed',2,12,901,self.times,.2,self.dev,'fixed-density')
        self.assertTrue(torch.isfinite(x).all())

if __name__=='__main__':unittest.main()

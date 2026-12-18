import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from social_model import MultiAgentField,integrate
from synthetic_data import GroundTruthField,make_dataset
from experiment import metrics_for,run


class SocialODETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_shapes_finite_and_no_self_term(self):
        x=torch.tensor([[[.1,.4],[.6,-.2],[-.4,.2]]],dtype=torch.float32)
        social=MultiAgentField(width=8,interaction=True)
        social.set_initial_positions(x)
        y=social(torch.tensor(.0),x)
        self.assertEqual(tuple(y.shape),(1,3,2))
        self.assertTrue(torch.isfinite(y).all())
        # N=1: social term should be exactly absent.
        single=x[:,:1,:]
        social.set_initial_positions(single)
        self.assertTrue(torch.allclose(social(torch.tensor(.0),single),social.personal(single)))

    def test_social_dependence_on_neighbors(self):
        torch.manual_seed(12)
        model=MultiAgentField(width=12,interaction=True)
        x=torch.tensor([[[.3,.1],[.6,.4],[-.5,-.6]]])
        y=x.clone(); y[:,1,:]+=1.5
        model.set_initial_positions(x)
        a=model(torch.tensor(0.),x)[:,0]
        model.set_initial_positions(y)
        b=model(torch.tensor(0.),y)[:,0]
        self.assertGreater(float(torch.linalg.vector_norm(a-b).detach()),1e-6)
        baseline=MultiAgentField(width=12,interaction=False)
        self.assertTrue(torch.allclose(baseline(torch.tensor(0.),x)[:,0],
                                        baseline(torch.tensor(0.),y)[:,0]))

    def test_ground_truth_changes_with_neighbor(self):
        truth=GroundTruthField()
        a=torch.tensor([[[0.,0.],[.5,0.],[0.,.7]]])
        b=a.clone(); b[:,1,0]+=2.
        out_a=truth(torch.tensor(0.),a)[:,0]
        out_b=truth(torch.tensor(0.),b)[:,0]
        self.assertGreater(float(torch.linalg.vector_norm(out_a-out_b)),.01)

    def test_integrator_backprop_direct(self):
        field=MultiAgentField(width=10,interaction=True)
        x0=torch.tensor([[[0.,0.],[.8,0.],[0.,.8]]])
        times=torch.linspace(0,.4,3)
        preds=integrate(field,x0,times,'direct',.2)
        self.assertEqual(tuple(preds.shape),(3,1,3,2))
        loss=preds[-1].square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in field.parameters()))

    def test_metrics_and_split(self):
        t=torch.linspace(0,1,6)
        (x_train,tr),(x_test,ts)=make_dataset(4,2,3,t,.2,42,torch.device('cpu'))
        self.assertEqual(tuple(tr.shape),(6,4,3,2))
        self.assertFalse(torch.allclose(x_train[:2],x_test[:2]))
        m=metrics_for(ts,ts,t,.6)
        self.assertEqual(m['future_ade'],0.)
        self.assertEqual(m['future_fde'],0.)

    def test_small_training_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=argparse.Namespace(interaction='social',gradient='direct',epochs=3,
                 train_scenes=4,test_scenes=2,agents=3,hidden=10,lr=.003,
                 step=.2,train_until=.6,eval_until=1.0,seed=4,device='cpu',
                 output=Path(tmp))
            summary=run(cfg)
            self.assertTrue(torch.isfinite(torch.tensor(summary['future_ade'])))
            for name in ('metrics.json','model_weights.pt','training_loss.png',
                         'trajectories.png','heldout_scene0.csv'):
                self.assertTrue((Path(tmp)/name).exists())
            self.assertEqual(json.loads((Path(tmp)/'metrics.json').read_text())['agents'],3)

    def test_adjoint_when_torchdiffeq_available(self):
        try:
            import torchdiffeq  # noqa: F401
        except ImportError:
            self.skipTest('torchdiffeq unavailable here; adjoint needs installed package')
        field=MultiAgentField(width=8,interaction=True)
        x0=torch.tensor([[[0.,0.],[.8,0.],[0.,.8]]])
        output=integrate(field,x0,torch.linspace(0,.4,3),'adjoint',.2)
        output[-1].square().mean().backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in field.parameters()))


if __name__=='__main__':
    unittest.main()

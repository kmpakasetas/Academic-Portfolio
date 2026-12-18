import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from controlled_models import make_model,parameter_count,VARIANTS,V04Forecast
from benchmark import get_data,parse_args,evaluate,validate,DEFAULT_MODELS,BASELINE_MODELS,load_existing_baselines


def test_variant_set_exact():
    assert set(VARIANTS)==set(DEFAULT_MODELS.split(','))|set(BASELINE_MODELS)
    assert len(VARIANTS)==7
    assert len(DEFAULT_MODELS.split(','))==5
    assert not any('vae' in name for name in VARIANTS)
    with pytest.raises(ValueError):make_model('v04-no-vae')


def test_v03_original_parameter_counts():
    assert parameter_count(make_model('v03-social'))==5406
    assert abs(parameter_count(make_model('v03-none-matched'))-5406)<100


def test_dataset_common_split():
    a=parse_args(['--epochs','1','--seeds','42'])
    train,test,t,_=get_data(a,42,torch.device('cpu'))
    assert train.shape==(11,48,3,2)
    assert test.shape==(11,12,3,2)
    assert torch.allclose(t,torch.tensor([2.,2.4,2.8,3.2,3.6,4.]))
    assert not torch.allclose(train[0,:12],test[0])


@pytest.mark.parametrize('name',list(VARIANTS))
def test_forward_backward_architecture(name):
    torch.manual_seed(123)
    x=torch.randn(6,2,3,2)
    t=torch.tensor([2.,2.4,2.8])
    m=make_model(name)
    pred,kl,_=m(x,t,step=.2,gradient='direct',sample=True)
    assert pred.shape==(3,2,3,2)
    assert torch.allclose(pred[0],x[-1],atol=1e-6)
    if name.startswith('v04'):
        assert isinstance(m,V04Forecast)
        assert hasattr(m.encoder,'logvar')
        assert torch.isfinite(kl) and kl>=0
    else:
        assert kl==0
    loss=pred[1:].square().mean()+.001*kl
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_v04_ablation_switches_only_expected_elements():
    f=make_model('v04-full')
    assert f.encoder.spatial and f.encoder.temporal and f.field.social
    assert not make_model('v04-no-spatial').encoder.spatial
    assert not make_model('v04-no-temporal').encoder.temporal
    assert not make_model('v04-no-ode-social').field.social
    a=make_model('v04-no-social')
    assert not a.encoder.spatial and a.encoder.temporal and not a.field.social
    for name in VARIANTS:
        if name.startswith('v04'):
            v=make_model(name)
            assert hasattr(v.encoder,'mu') and hasattr(v.encoder,'logvar')


def test_decoder_no_future_leakage():
    model=make_model('v04-full');model.eval()
    hist=torch.randn(6,2,3,2)
    future_a=torch.randn(5,2,3,2)
    future_b=torch.randn(5,2,3,2)*100
    times=torch.tensor([2.,2.4,2.8,3.2,3.6,4.])
    with torch.no_grad():
        p1,_,_=model(torch.cat([hist,future_a])[:6],times,sample=False)
        p2,_,_=model(torch.cat([hist,future_b])[:6],times,sample=False)
    assert torch.allclose(p1,p2)


def test_heldout_ade_excludes_anchor():
    p=torch.zeros(3,1,2,2);y=p.clone()
    p[0,...,0]=20;p[1,...,0]=1;p[2,...,0]=2
    ade,fde=evaluate(p,y)
    assert ade==1.5 and fde==2.


def test_load_existing_baseline_rows(tmp_path):
    import json, csv
    a=parse_args(['--epochs','2','--seeds','42'])
    cfg={'epochs':2,'gradient':'direct','train_scenes':48,'test_scenes':12,'agents':3,
        'lr':0.003,'step':0.2,'width':48,'history_times_s':[0,.4,.8,1.2,1.6,2.0],
        'future_times_s':[2.4,2.8,3.2,3.6,4.0],'forecast_anchor_s':2.,
        'data_generator':'unmodified v0.3 generator','seeds':'42'}
    (tmp_path/'study_config.json').write_text(json.dumps(cfg))
    fields=['model','seed','epochs','parameters','future_ade','future_fde','train_seconds','last_train_future_mse','last_vae_kl']
    with (tmp_path/'raw_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for model in BASELINE_MODELS:
            w.writerow(dict(model=model,seed=42,epochs=2,parameters=parameter_count(make_model(model)),
                            future_ade=.1,future_fde=.2,train_seconds=1,last_train_future_mse=.01,last_vae_kl=0))
    a.baseline_results=tmp_path
    rows=load_existing_baselines(a,[42])
    assert len(rows)==2 and {r['model'] for r in rows}==set(BASELINE_MODELS)
    cfg['epochs']=180
    (tmp_path/'study_config.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='Incompatible'):
        load_existing_baselines(a,[42])

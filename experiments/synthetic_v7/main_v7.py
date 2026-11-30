from pathlib import Path
BUNDLE=Path(__file__).resolve().parent
from adequacy import checked_fit, gram as efficient_gram
import os, json, time, hashlib, gzip, base64
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel, polynomial_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import ks_2samp
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit import QuantumCircuit
from scipy import special as sc_special
from scipy.spatial.distance import cdist

MODE=os.environ.get('QK_STUDY_MODE','validation')
assert MODE in ['smoke','validation']
CFG=dict(version='7.0.0',mode=MODE,master_seed=20261125111 if MODE=='smoke' else 20261125110,
         repeats=2 if MODE=='smoke' else 60,meta_train_blocks=1 if MODE=='smoke' else 30,
         alphas=[0.,.25,.5,.75,1.],train_sizes=[20,50,100] if MODE=='smoke' else [250,500,800],arms=['matched'],
         qubits=4,reps=2,anchors=24,calibration_size=4096,probe_size=200,
         test_size=100 if MODE=='smoke' else 600,pool_initial=32768,pool_max=524288,
         margin_quantiles=[.15,.30,.45,.60,.75],caliper_gap_fraction=.20,
         C_grid=[.001,.01,.1,1.,10.,100.,1000.],q_scales=[.001953125,.00390625,.0078125,.015625,.03125,.0625,.125,.25,.5,1.,2.,4.],
         rbf_gammas=[.00390625,.015625,.0625,.25,1.,4.,16.,64.,256.],cv_folds=3,
         bootstrap=1000 if MODE=='smoke' else 10000,n_jobs=min(6,max(1,int(os.environ.get('QK_N_JOBS','6')))),
         primary='matched/full_controls/selected_KTA',meta_ridge_alpha=1.,noise=0.)
CFG['scenarios']=['reference','teacher_shift','input_shift','both_shift']
CFG['primary']='refit_fixed_method/full_controls/selected_KTA; three shift scenarios'
CFG['solver_tol']=1e-3
CFG['solver_shrinking']=False
PARAMETERS={'q':[dict(scale=x) for x in CFG['q_scales']],
            'rbf':[dict(gamma=x) for x in CFG['rbf_gammas']], 'linear':[{}],
            'poly':[dict(degree=d,gamma=g,coef0=c) for d in [2,3] for g in [.0625,.25,1.] for c in [0.,1.]]}
HISTORY=json.loads((BUNDLE/'historical_metadata.json').read_text(encoding='utf-8'))
PREVIOUS_HASHES=np.load(BUNDLE/'prior_input_sha256.npy',mmap_mode='r')
V5_MODELS=HISTORY['frozen_v5_models']
assert CFG['master_seed'] not in HISTORY['master_seeds']+HISTORY['scalar_seeds']
STREAM=dict(anchors=101,weights=102,calibration=103,train=104,probe=105,test=106,cv=107,checks=108,bootstrap=109)

def rng_for(block,part,extra=0):
    return np.random.default_rng(np.random.SeedSequence([CFG['master_seed'],int(block),STREAM[part],int(extra)]))

def row_hash(row):
    return hashlib.sha256(np.asarray(row,dtype='<f8').tobytes()).hexdigest()

fingerprint=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()[:10]
RUN_DIR=Path(os.environ.get('QK_OUTPUT_ROOT',str(BUNDLE/'main_runs')))/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+MODE+'_'+fingerprint)
RUN_DIR.mkdir(parents=True,exist_ok=False)
(RUN_DIR/'blocks').mkdir()
MANIFEST=dict(status='running',config=CFG,parameters=PARAMETERS,streams=STREAM,
    software={n:version(n) for n in ['numpy','pandas','scipy','scikit-learn','qiskit','joblib']},
    excluded_runs=HISTORY['excluded_runs'],excluded_master_seeds=HISTORY['master_seeds'],
    prior_source_hashes=HISTORY['source_hashes'],protocol_locked_before_sampling=True,
    inference='Independent holdout blocks conditional on a fixed trained meta-model; no causal or real-data claim.',
    margin='Absolute teacher score divided by coefficient RKHS norm in common Q+RBF direct-sum feature space.',
    primary=CFG['primary'],primary_success_rule='lower percentile bootstrap bound of base MSE minus selected-KTA MSE > 0')
MANIFEST.update(v5_model_sha256=HISTORY['v5_model_sha256'],primary_success_rule='All three changed scenarios have a positive Bonferroni 98.333% block interval lower bound',scenario_definitions=dict(reference='Original ZZ/RBF teachers and independent uniform input',teacher_shift='RY-RZ-CZ ring teacher and Matern 3/2 teacher',input_shift='Original teachers with Gaussian-copula uniform marginals, latent rho .6',both_shift='Both changes'),inference='Fixed-method refit primary; frozen v5 coefficients secondary; independent base blocks')
MANIFEST.update(stage='smoke' if MODE=='smoke' else 'main', solver_tol=CFG['solver_tol'], solver_shrinking=CFG['solver_shrinking'], sufficiency_scope='Main 4-qubit/2-layer result; architecture preflight is development only', source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), secondary_transfer_limit='v5 frozen coefficients are extrapolated to larger n and expanded tuning ranges; not the primary result')
for name in ['protocol_before_sampling.json','manifest.json']:
    (RUN_DIR/name).write_text(json.dumps(MANIFEST,indent=2),encoding='utf-8')
print('Output:',RUN_DIR.resolve(),'seed:',CFG['master_seed'],'blocks:',CFG['repeats'])

def rng_for(block,part,extra=0):
    return np.random.default_rng(np.random.SeedSequence([CFG['master_seed'],int(block),STREAM[part],int(extra)]))

def row_hash(row):
    return hashlib.sha256(np.asarray(row,dtype='<f8').tobytes()).hexdigest()

def zz_constants(d):
    basis = np.arange(2**d)
    bits = ((basis[:, None] >> np.arange(d)) & 1).astype(float)
    parity = np.stack([bits[:, j] != bits[:, j + 1] for j in range(d - 1)], axis=1).astype(float)
    walsh = (-1.) ** ((bits @ bits.T).astype(int) % 2) / np.sqrt(2**d)
    return bits, parity, walsh

def zz_states(X, scale=.5):
    """Qiskit zz_feature_map(pi * scale * X), linear edges, exact statevectors."""
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    bits, parity, walsh = zz_constants(d)
    angles = np.pi * scale * X
    pairs = (np.pi - angles[:, :-1]) * (np.pi - angles[:, 1:])
    phase = np.exp(2j * (angles @ bits.T + pairs @ parity.T))
    states = np.zeros((len(X), 2**d), dtype=complex)
    states[:, 0] = 1.
    for _ in range(CFG['reps']):
        states = (states @ walsh) * phase
    return states

def fidelity_gram(A, B=None):
    return np.clip(np.abs(A.conj() @ (A if B is None else B).T)**2, 0., 1.)

def center_kernel(K):
    K = np.asarray(K, dtype=float)
    return K - K.mean(axis=0)[None, :] - K.mean(axis=1)[:, None] + K.mean()

def centered_kta(K, y):
    yc = 2 * np.asarray(y, dtype=float) - 1
    yc -= yc.mean()
    Kc = center_kernel(K)
    denominator = np.linalg.norm(Kc, 'fro') * (yc @ yc)
    return float(yc @ Kc @ yc / denominator) if denominator > 1e-14 else np.nan

def binary_ba(y,prediction):
    return .5*(np.mean(prediction[y==0]==0)+np.mean(prediction[y==1]==1))

def gram(X,Z,model,param):
    return efficient_gram(X,Z,model,param,qubits=4,depth=2)

def kta_stats(K,y):
    kc=center_kernel(K)
    norm=np.linalg.norm(kc,'fro')
    raw=centered_kta(K,y)
    null=float(np.trace(kc)/((len(y)-1)*norm))
    return dict(raw=raw,null_mean=null,adjusted=raw-null)

def tune_model(Ks,y,folds):
    candidates=[];best=None
    for C in CFG['C_grid']:
        for pid,K in enumerate(Ks):
            values=[];iterations=[]
            try:
                for tr,va in folds:
                    svc=checked_fit(K[np.ix_(tr,tr)],y[tr],C,CFG['solver_tol'],CFG['solver_shrinking'])
                    values.append(binary_ba(y[va],svc.predict(K[np.ix_(va,tr)])))
                    iterations.append(int(np.max(svc.n_iter_)))
            except RuntimeError as exc:
                candidates.append(dict(C=C,parameter_id=pid,cv_ba=float('nan'),
                    max_iterations=CFG.get('solver_iteration_guard',1000000),all_converged=False,
                    unavailable=str(exc).split('.')[0][:160],
                    solver_tol=CFG['solver_tol'],solver_shrinking=CFG['solver_shrinking']))
                continue
            record=dict(C=C,parameter_id=pid,cv_ba=float(np.mean(values)),
                        max_iterations=max(iterations),all_converged=True,solver_tol=CFG['solver_tol'],solver_shrinking=CFG['solver_shrinking'])
            candidates.append(record)
            if best is None or record['cv_ba']>best['cv_ba']+1e-12:best=record.copy()
    if best is None:
        raise RuntimeError(f'No converged candidate at n={len(y)}; every fit hit the solver guard. Recorded in candidates, not hidden.')
    return best,candidates

def margin_summary(m,prefix):
    return {prefix+'_margin_'+name:float(value) for name,value in
            [('mean',np.mean(m)),('sd',np.std(m)),('q10',np.quantile(m,.1)),('q90',np.quantile(m,.9))]}

def paired_frame(results):
    keys=['block_id','scenario','meta_role','alpha','arm','train_size']
    q=results[results.model.eq('q')].drop(columns='model')
    r=results[results.model.eq('rbf')][keys+['ba','C','gamma','cv_ba','selected_probe_kta']]
    p=q.merge(r,on=keys,suffixes=('_q','_rbf'),validate='one_to_one')
    p['gap_ba']=p.ba_q-p.ba_rbf
    p['selected_delta_kta']=p.selected_probe_kta_q-p.selected_probe_kta_rbf
    return p

def design_matrices(frame):
    logn=np.log2(frame.train_size.to_numpy()/20)
    family=np.column_stack([(frame.alpha.to_numpy()==a).astype(float) for a in CFG['alphas'][1:]])
    margins=frame[['target_mean','target_sd','train_margin_mean','train_margin_sd','train_margin_q10',
                   'probe_margin_mean','probe_margin_sd','probe_margin_q10']].to_numpy()
    base=np.column_stack([logn,family,family*logn[:,None],margins])
    selection=np.column_stack([np.log10(frame.C_q),np.log10(frame.C_rbf),np.log2(frame.scale),
                               np.log2(frame.gamma_rbf),frame.cv_ba_q,frame.cv_ba_rbf])
    # q rows contain an empty gamma column; explicit rbf suffix is required.
    full=np.column_stack([base,selection])
    designs={}
    for control,X in [('nuisance',base),('full_controls',full)]:
        designs[(control,'base')]=X
        for label,col in [('fixed_KTA','reference_delta_kta'),('selected_KTA','selected_delta_kta')]:
            delta=frame[col].to_numpy()
            designs[(control,label)]=np.column_stack([X,delta,delta*logn])
    return designs

SCENARIOS={
 'reference':dict(teacher='original',input='independent_uniform'),
 'teacher_shift':dict(teacher='ryrz_cz_matern32',input='independent_uniform'),
 'input_shift':dict(teacher='original',input='gaussian_copula'),
 'both_shift':dict(teacher='ryrz_cz_matern32',input='gaussian_copula')}

def has_prior_overlap(hashes):
    q=np.array([bytes.fromhex(h) for h in hashes],dtype='S32')
    idx=np.searchsorted(PREVIOUS_HASHES,q)
    valid=idx<len(PREVIOUS_HASHES)
    return bool(np.any(PREVIOUS_HASHES[idx[valid]]==q[valid]))

def draw_inputs(generator,count,scenario):
    X=generator.uniform(-1.,1.,(count,4))
    if SCENARIOS[scenario]['input']=='gaussian_copula':
        covariance=.6**np.abs(np.arange(4)[:,None]-np.arange(4)[None,:])
        Z=sc_special.ndtri(np.clip((X+1)/2,np.finfo(float).eps,1-np.finfo(float).eps))
        X=2*sc_special.ndtr(Z@np.linalg.cholesky(covariance).T)-1
    return X

def alternate_states(X):
    X=np.asarray(X,float);basis=np.arange(16);psi=np.zeros((len(X),16),complex);psi[:,0]=1
    for layer in range(3):
        for j in range(4):
            zero=basis[(basis&(1<<j))==0];one=zero+(1<<j)
            theta=(layer+1)*np.pi*.5*X[:,j]
            c=np.cos(theta/2)[:,None];s=np.sin(theta/2)[:,None]
            a=psi[:,zero].copy();b=psi[:,one].copy()
            psi[:,zero]=c*a-s*b;psi[:,one]=s*a+c*b
            phi=np.pi*.25*X[:,j]
            psi[:,zero]*=np.exp(-.5j*phi)[:,None];psi[:,one]*=np.exp(.5j*phi)[:,None]
        for j,k in [(0,1),(1,2),(2,3),(3,0)]:
            psi[:,((basis&(1<<j))!=0)&((basis&(1<<k))!=0)]*=-1
    return psi

def alternate_circuit(x):
    circuit=QuantumCircuit(4)
    for layer in range(3):
        for j in range(4):
            circuit.ry((layer+1)*np.pi*.5*x[j],j)
            circuit.rz(np.pi*.25*x[j],j)
        for j,k in [(0,1),(1,2),(2,3),(3,0)]:circuit.cz(j,k)
    return circuit

def teacher_states(X,scenario):
    return zz_states(X,.5) if SCENARIOS[scenario]['teacher']=='original' else alternate_states(X)

def teacher_classical(X,Z,scenario):
    if SCENARIOS[scenario]['teacher']=='original':return rbf_kernel(X,Z,gamma=1.)
    r=np.sqrt(3.)*cdist(X,Z,metric='euclidean')
    return (1+r)*np.exp(-r)

def teacher_setup(block,scenario):
    anchors=draw_inputs(rng_for(block,'anchors'),CFG['anchors'],scenario)
    cal=draw_inputs(rng_for(block,'calibration'),CFG['calibration_size'],scenario)
    wr=rng_for(block,'weights');wq=wr.normal(size=CFG['anchors'])/np.sqrt(CFG['anchors'])
    wrbf=wr.normal(size=CFG['anchors'])/np.sqrt(CFG['anchors'])
    aq=teacher_states(anchors,scenario)
    q0=fidelity_gram(teacher_states(cal,scenario),aq)@wq
    r0=teacher_classical(cal,anchors,scenario)@wrbf
    means=np.array([q0.mean(),r0.mean()]);sds=np.array([q0.std(),r0.std()]);assert sds.min()>1e-12
    q=(q0-means[0])/sds[0];r=(r0-means[1])/sds[1]
    norms0=np.array([wq@fidelity_gram(aq)@wq,wrbf@teacher_classical(anchors,anchors,scenario)@wrbf])/sds**2
    norms=np.sqrt([a*a*norms0[0]+(1-a)**2*norms0[1] for a in CFG['alphas']])
    scores=np.column_stack([a*q+(1-a)*r for a in CFG['alphas']]);thresholds=np.median(scores,axis=0);scores-=thresholds
    margins=np.abs(scores)/norms
    quantiles=np.stack([np.quantile(margins[scores[:,ai]>=0 if c else scores[:,ai]<0,ai],CFG['margin_quantiles'])
                        for ai in range(len(CFG['alphas'])) for c in [0,1]])
    targets=quantiles.min(axis=0);caliper=float(np.diff(np.r_[0.,targets]).min()*CFG['caliper_gap_fraction'])
    assert caliper>1e-7
    return dict(anchors=anchors,calibration=cal,wq=wq,wrbf=wrbf,aq=aq,means=means,sds=sds,
                norms=norms,thresholds=thresholds,targets=targets,caliper=caliper,scenario=scenario)

def teacher_values(X,t):
    scenario=t['scenario']
    q=(fidelity_gram(teacher_states(X,scenario),t['aq'])@t['wq']-t['means'][0])/t['sds'][0]
    r=(teacher_classical(X,t['anchors'],scenario)@t['wrbf']-t['means'][1])/t['sds'][1]
    scores=np.column_stack([a*q+(1-a)*r for a in CFG['alphas']])-t['thresholds']
    return scores,np.abs(scores)/t['norms']

def select_pool(block,part,count,t):
    size=CFG['pool_initial']; samples=[]; scores=[]; margins=[]; total=0
    generator=rng_for(block,part)
    while True:
        extra=size-total
        X=draw_inputs(generator,extra,t['scenario']); S,M=teacher_values(X,t)
        samples.append(X); scores.append(S); margins.append(M); total=size
        all_X=np.concatenate(samples); all_S=np.concatenate(scores); all_M=np.concatenate(margins)
        chosen={}; feasible=True
        for ai in range(len(CFG['alphas'])):
            y=(all_S[:,ai]>=0).astype(int)
            ids=[np.flatnonzero(y==c) for c in [0,1]]
            if min(map(len,ids))<count//2: feasible=False;break
            # Input pool order is random and independent of learner performance.
            balanced=np.column_stack([ids[0][:count//2],ids[1][:count//2]]).ravel()
            groups=[]
            for j,target in enumerate(t['targets']):
                for c in [0,1]:
                    eligible=ids[c][np.abs(all_M[ids[c],ai]-target)<=t['caliper']]
                    if len(eligible)<count//10: feasible=False;break
                    nearest=eligible[np.argsort(np.abs(all_M[eligible,ai]-target),kind='stable')[:count//10]]
                    groups.append(nearest)
                if not feasible: break
            if not feasible: break
            matched=np.stack(groups,axis=1).ravel()
            assert len(np.unique(matched))==count
            chosen[ai]={'balanced':balanced,'matched':matched}
        if feasible:
            return dict(X=all_X,scores=all_S,margins=all_M,selected=chosen,pool_count=size)
        if size==CFG['pool_max']:
            raise RuntimeError(f'Insufficient common margin support: block={block} part={part}. No reseeding allowed.')
        size=min(size*2,CFG['pool_max'])

def implementation_checks():
    X=rng_for(0,'checks').uniform(-1,1,(12,4))
    reference=np.array([Statevector.from_instruction(alternate_circuit(x)).data for x in X])
    error=float(np.max(abs(fidelity_gram(alternate_states(X))-fidelity_gram(reference))))
    assert error<1e-10
    circuit=zz_feature_map(4,reps=2,entanglement='linear');learner_errors=[]
    for s in CFG['q_scales']:
        ref=np.array([Statevector.from_instruction(circuit.assign_parameters(np.pi*s*x)).data for x in X])
        learner_errors.append(float(np.max(abs(fidelity_gram(zz_states(X,s))-fidelity_gram(ref)))))
    assert max(learner_errors)<1e-10
    from sklearn.gaussian_process.kernels import Matern
    assert np.allclose(teacher_classical(X,X,'teacher_shift'),Matern(length_scale=1.,nu=1.5)(X),atol=1e-12)
    # Check exact marginals in expectation and the intended latent covariance on development-only samples.
    sample=draw_inputs(rng_for(0,'checks',1),20000,'input_shift');z=sc_special.ndtri((sample+1)/2)
    target=.6**np.abs(np.arange(4)[:,None]-np.arange(4)[None,:])
    assert np.max(abs(np.corrcoef(z,rowvar=False)-target))<.04
    assert np.max(abs(sample.mean(axis=0)))<.03
    assert np.max(abs(sample.var(axis=0)-1/3))<.03
    # Exact-null check retained from v5, independent of the teacher architecture.
    import itertools
    K=fidelity_gram(zz_states(X[:6],.5));null=[]
    for ones in itertools.combinations(range(6),3):
        y=np.zeros(6);y[list(ones)]=1;null.append(centered_kta(K,y))
    assert np.isclose(np.mean(null),kta_stats(K,np.array([0,0,0,1,1,1]))['null_mean'],atol=1e-12)
    for scenario in CFG['scenarios']:
        t=teacher_setup(0,scenario);Kq=fidelity_gram(t['aq']);Kr=teacher_classical(t['anchors'],t['anchors'],scenario)
        for ai,a in enumerate(CFG['alphas']):
            q=a*t['wq']/t['sds'][0];r=(1-a)*t['wrbf']/t['sds'][1]
            assert np.isclose(np.sqrt(q@Kq@q+r@Kr@r),t['norms'][ai])
    out=dict(alternate_qiskit_max_error=error,learner_qiskit_max_error=max(learner_errors),
             matern_sklearn_equivalence='passed',copula_distribution='passed',margin_and_kta='passed')
    (RUN_DIR/'implementation_checks.json').write_text(json.dumps(out,indent=2));print(out)
    return out
CHECKS=implementation_checks()

def process_scenario(block,scenario):
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        t=teacher_setup(block,scenario)
        pools={part:select_pool(block,part,count,t) for part,count in
               [('train',max(CFG['train_sizes'])),('probe',CFG['probe_size']),('test',CFG['test_size'])]}
        archive={k:t[k] for k in ['anchors','calibration','wq','wrbf','means','sds','norms','thresholds','targets']}
        archive['caliper']=np.array(t['caliper'])
        archive['pool_counts']=np.array([pools[p]['pool_count'] for p in ['train','probe','test']])
        rows=[]; candidates=[]; skipped=[]; diagnostics=[]; unique_input_hashes=set()
        for value in [t['anchors'],t['calibration']]: unique_input_hashes.update(row_hash(x) for x in value)
        part_hashes={part:set() for part in pools}
        for ai,a in enumerate(CFG['alphas']):
            for arm in CFG['arms']:
                key=f'a{ai}_{arm}'
                data={}
                for part,pool in pools.items():
                    ids=pool['selected'][ai][arm]
                    X=pool['X'][ids]; y=(pool['scores'][ids,ai]>=0).astype(int); m=pool['margins'][ids,ai]
                    data[part]=(X,y,m)
                    archive[f'{key}_{part}_X']=X;archive[f'{key}_{part}_y']=y
                    archive[f'{key}_{part}_margin']=m;archive[f'{key}_{part}_pool_ids']=ids
                    hashes={row_hash(x) for x in X}; assert len(hashes)==len(X)
                    part_hashes[part].update(hashes);unique_input_hashes.update(hashes)
                    assert y.mean()==.5
                    for n in (CFG['train_sizes'] if part=='train' else [len(y)]):
                        assert y[:n].mean()==.5
                        target=np.tile(np.repeat(t['targets'],2),n//10)
                        max_error=float(np.max(np.abs(m[:n]-target)))
                        if arm=='matched': assert max_error<=t['caliper']+1e-12
                        diagnostics.append(dict(block_id=block,scenario=scenario,alpha=a,arm=arm,part=part,count=n,
                            positive_rate=float(y[:n].mean()),target_mean=float(t['targets'].mean()),
                            target_sd=float(t['targets'].std()),caliper=t['caliper'],max_target_error=max_error,
                            normalized_max_error=max_error/t['caliper'],**margin_summary(m[:n],'actual')))
                X,y,_=data['train']; Xt,yt,_=data['test']; Xp,yp,_=data['probe']
                refq=kta_stats(gram(Xp,Xp,'q',dict(scale=.5)),yp)
                refr=kta_stats(gram(Xp,Xp,'rbf',dict(gamma=1.)),yp)
                banks={model:[gram(X,X,model,param) for param in params] for model,params in PARAMETERS.items()}
                probe_cache={}; test_cache={}
                for n in CFG['train_sizes']:
                    case=f'{key}_n{n}'; yy=y[:n]
                    cv_seed=int(rng_for(block,'cv',ai*100+10+n).integers(0,2**31-1))
                    assert cv_seed not in HISTORY['scalar_seeds']
                    folds=list(StratifiedKFold(3,shuffle=True,random_state=cv_seed).split(np.zeros(n),yy))
                    for fi,(tr,va) in enumerate(folds):
                        archive[f'{case}_fold{fi}_train']=tr;archive[f'{case}_fold{fi}_valid']=va
                    for model,bank in banks.items():
                        selected,scores=tune_model([K[:n,:n] for K in bank],yy,folds)
                        chosen=None
                        for alt in sorted([s for s in scores if s['all_converged']],key=lambda s:s['cv_ba'],reverse=True):
                            for shrinking in (CFG['solver_shrinking'],not CFG['solver_shrinking']):
                                try:
                                    fit=checked_fit(bank[alt['parameter_id']][:n,:n],yy,alt['C'],CFG['solver_tol'],shrinking)
                                except RuntimeError:
                                    continue
                                chosen=(alt,shrinking);break
                            if chosen is not None:break
                        if chosen is None:
                            skipped.append(dict(block_id=block,scenario=scenario,alpha=a,arm=arm,train_size=n,model=model,
                                reason='final refit failed for every converged candidate'))
                            continue
                        alt,refit_shrinking=chosen
                        refit_fallback=bool(alt['C']!=selected['C'] or alt['parameter_id']!=selected['parameter_id'])
                        selected=dict(alt,solver_shrinking=refit_shrinking,refit_shrinking=refit_shrinking,refit_fallback=refit_fallback)
                        pid=selected['parameter_id'];param=PARAMETERS[model][pid]
                        cache=(model,pid)
                        if cache not in probe_cache:
                            probe_cache[cache]=kta_stats(gram(Xp,Xp,model,param),yp)
                            test_cache[cache]=gram(Xt,X,model,param)
                        pred=fit.predict(test_cache[cache][:,:n])
                        archive[f'{case}_{model}_prediction']=pred
                        row=dict(block_id=block,scenario=scenario,meta_role='train' if block<CFG['meta_train_blocks'] else 'test',
                                 alpha=a,arm=arm,train_size=n,model=model,cv_seed=cv_seed,ba=binary_ba(yt,pred),
                                 positive_rate=float(yy.mean()),probe_positive_rate=float(yp.mean()),test_positive_rate=float(yt.mean()),
                                 target_mean=float(t['targets'].mean()),target_sd=float(t['targets'].std()),
                                 reference_delta_kta=refq['adjusted']-refr['adjusted'],
                                 selected_probe_kta=probe_cache[cache]['adjusted'],
                                 selected_probe_kta_raw=probe_cache[cache]['raw'],selected_probe_kta_null=probe_cache[cache]['null_mean'],
                                 selected_train_kta=centered_kta(bank[pid][:n,:n],yy),
                                 **margin_summary(data['train'][2][:n],'train'),**margin_summary(data['probe'][2],'probe'),
                                 final_iterations=int(np.max(fit.n_iter_)),**selected,**param)
                        rows.append(row)
                        candidates.extend(dict(block_id=block,scenario=scenario,alpha=a,arm=arm,train_size=n,model=model,**s) for s in scores)
        assert not (part_hashes['train']&part_hashes['probe'] or part_hashes['train']&part_hashes['test'] or part_hashes['probe']&part_hashes['test'])
        assert not has_prior_overlap(unique_input_hashes)
        prefix=RUN_DIR/'blocks'/f'block_{block:03d}_{scenario}'
        np.savez_compressed(str(prefix)+'.npz',**archive)
        pd.DataFrame(rows).to_csv(str(prefix)+'_results.csv',index=False)
        pd.DataFrame(candidates).to_csv(str(prefix)+'_candidates.csv',index=False)
        pd.DataFrame(skipped,columns=['block_id','scenario','alpha','arm','train_size','model','reason']).to_csv(str(prefix)+'_skipped.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(str(prefix)+'_matching.csv',index=False)
        (Path(str(prefix)+'_input_hashes.txt')).write_text('\n'.join(sorted(unique_input_hashes)),encoding='utf-8')
        summary=dict(block_id=block,scenario=scenario,seconds=time.perf_counter()-started,rows=len(rows),unique_inputs=len(unique_input_hashes),
                     rows_skipped=len(skipped),pool_counts={p:v['pool_count'] for p,v in pools.items()})
        (Path(str(prefix)+'_summary.json')).write_text(json.dumps(summary,indent=2))
        return summary

import tempfile
with threadpool_limits(limits=1):
    completed=Parallel(n_jobs=CFG['n_jobs'],backend='loky',verbose=5,
                       temp_folder=str(Path(tempfile.gettempdir())/'qk6'),max_nbytes='1M')(
        delayed(process_scenario)(b,s) for b in range(CFG['repeats']) for s in CFG['scenarios'])
RESULTS=pd.concat([pd.read_csv(RUN_DIR/'blocks'/f'block_{b:03d}_{s}_results.csv')
                  for b in range(CFG['repeats']) for s in CFG['scenarios']],ignore_index=True)
MATCHING=pd.concat([pd.read_csv(RUN_DIR/'blocks'/f'block_{b:03d}_{s}_matching.csv')
                   for b in range(CFG['repeats']) for s in CFG['scenarios']],ignore_index=True)
RESULTS.to_csv(RUN_DIR/'synthetic_results.csv',index=False);MATCHING.to_csv(RUN_DIR/'matching_diagnostics.csv',index=False)
CANDIDATES=pd.concat([pd.read_csv(RUN_DIR/'blocks'/f'block_{b:03d}_{s}_candidates.csv')
                      for b in range(CFG['repeats']) for s in CFG['scenarios']],ignore_index=True)
CANDIDATES.to_csv(RUN_DIR/'candidate_diagnostics.csv',index=False)
unavailable=CANDIDATES[~CANDIDATES.all_converged.astype(bool)]
MANIFEST.update(solver_candidates_total=int(len(CANDIDATES)),solver_unavailable_candidates=int(len(unavailable)),
    solver_unavailable_by_C={str(k):int(v) for k,v in unavailable.C.value_counts().sort_index().items()},
    solver_unavailable_policy='Unavailable candidates are recorded with all_converged=False and excluded from selection; the selected C is always a converged candidate.')
SKIPPED=pd.concat([pd.read_csv(RUN_DIR/'blocks'/f'block_{b:03d}_{s}_skipped.csv')
                   for b in range(CFG['repeats']) for s in CFG['scenarios']],ignore_index=True)
if len(SKIPPED):SKIPPED.to_csv(RUN_DIR/'skipped_conditions.csv',index=False)
MANIFEST.update(rows_skipped_total=int(len(SKIPPED)),
    refit_fallback_rows=int(RESULTS.refit_fallback.astype(bool).sum()),
    refit_policy='The final refit retries the same C with the opposite shrinking setting (same objective). If that fails, the next-best converged CV candidate is used and the row is flagged refit_fallback=True. If every converged candidate fails to refit, the condition is written to skipped_conditions.csv instead of aborting the run.')
seen=set()
for b in range(CFG['repeats']):
    hashes=set().union(*[set((RUN_DIR/'blocks'/f'block_{b:03d}_{s}_input_hashes.txt').read_text().splitlines()) for s in CFG['scenarios']])
    assert not has_prior_overlap(hashes) and not hashes&seen;seen.update(hashes)
novelty=dict(new_unique_inputs=len(seen),prior_overlap=0,between_base_block_overlap=0,
             note='Within-base-block reuse across scenarios/families/nested training sizes is intentional.')
(RUN_DIR/'input_novelty.json').write_text(json.dumps(novelty,indent=2));print(novelty)

def block_interval(values,extra=0):
    x=np.asarray(values,float);rng=rng_for(0,'bootstrap',extra)
    means=x[rng.integers(0,len(x),(CFG['bootstrap'],len(x)))].mean(axis=1)
    tail=.05/(2*3)
    return dict(estimate=float(x.mean()),ci95_low=float(np.quantile(means,.025)),ci95_high=float(np.quantile(means,.975)),
                simultaneous_low=float(np.quantile(means,tail)),simultaneous_high=float(np.quantile(means,1-tail)),blocks=len(x))

PAIRED=paired_frame(RESULTS);PAIRED.to_csv(RUN_DIR/'paired_results.csv',index=False)
meta_rows=[];prediction_rows=[];fitted_models={};shift_rows=[]
for si,scenario in enumerate(CFG['scenarios']):
    f=PAIRED[PAIRED.scenario.eq(scenario)].reset_index(drop=True);train=f.meta_role.eq('train').to_numpy();test=~train
    designs=design_matrices(f);errors={}
    for (control,label),X in designs.items():
        # Diagnostic feature shift uses old training scaler without modifying any predictions.
        old=V5_MODELS[f'matched/{control}/{label}']
        standardized=(X[test]-np.asarray(old['mean']))/np.asarray(old['scale'])
        shift_rows.append(dict(scenario=scenario,control=control,predictor=label,
                               fraction_abs_z_over_3=float((abs(standardized)>3).mean()),max_abs_z=float(abs(standardized).max())))
        learner=make_pipeline(StandardScaler(),Ridge(alpha=CFG['meta_ridge_alpha']))
        learner.fit(X[train],f.gap_ba.to_numpy()[train])
        model_key=f'{scenario}/{control}/{label}'
        fitted_models[model_key]=dict(mean=learner[0].mean_.tolist(),scale=learner[0].scale_.tolist(),
            coef=learner[1].coef_.tolist(),intercept=float(learner[1].intercept_),
            train_blocks=sorted(f.loc[train,'block_id'].unique().tolist()))
        predictions={'refit_fixed_method':learner.predict(X[test]),
                     'frozen_v5':standardized@np.asarray(old['coef'])+old['intercept']}
        for evaluation,prediction in predictions.items():
            out=f.loc[test,['block_id','scenario','alpha','train_size','gap_ba']].copy()
            out['evaluation']=evaluation;out['control']=control;out['predictor']=label
            out['prediction']=prediction;out['squared_error']=(prediction-out.gap_ba)**2
            prediction_rows.extend(out.to_dict('records'))
            errors[(evaluation,control,label)]=out.groupby('block_id').squared_error.mean()
    for ei,evaluation in enumerate(['refit_fixed_method','frozen_v5']):
      for ci,control in enumerate(['nuisance','full_controls']):
        for li,label in enumerate(['fixed_KTA','selected_KTA','selected_vs_fixed']):
            base=errors[(evaluation,control,'fixed_KTA' if label=='selected_vs_fixed' else 'base')]
            alt=errors[(evaluation,control,'selected_KTA' if label=='selected_vs_fixed' else label)]
            diff=base-alt
            meta_rows.append(dict(scenario=scenario,evaluation=evaluation,control=control,predictor=label,
                base_mse=float(base.mean()),augmented_mse=float(alt.mean()),relative_mse_reduction=float(diff.mean()/base.mean()),
                improved_blocks=int((diff>0).sum()),
                primary=(scenario!='reference' and evaluation=='refit_fixed_method' and control=='full_controls' and label=='selected_KTA'),
                **block_interval(diff,100*ei+10*ci+li)))
META=pd.DataFrame(meta_rows);META.to_csv(RUN_DIR/'meta_evaluation.csv',index=False)
pd.DataFrame(prediction_rows).to_csv(RUN_DIR/'meta_test_predictions.csv',index=False)
pd.DataFrame(shift_rows).to_csv(RUN_DIR/'v5_covariate_shift_diagnostics.csv',index=False)
(RUN_DIR/'fitted_meta_models.json').write_text(json.dumps(fitted_models,indent=2))
display(META[(META.control=='full_controls')&(META.predictor=='selected_KTA')].round(7))

primary=META[META.primary].copy();primary['supported']=primary.simultaneous_low>0
primary.to_csv(RUN_DIR/'primary_replication_results.csv',index=False)
performance=RESULTS[RESULTS.meta_role.eq('test')].groupby(['scenario','alpha','train_size','model']).ba.agg(['mean','std','count']).reset_index()
performance.to_csv(RUN_DIR/'holdout_performance.csv',index=False)
gaps=[]
for i,((s,a,n),g) in enumerate(PAIRED[PAIRED.meta_role.eq('test')].groupby(['scenario','alpha','train_size'])):
    gaps.append(dict(scenario=s,alpha=a,train_size=n,**block_interval(g.gap_ba,2000+i)))
pd.DataFrame(gaps).to_csv(RUN_DIR/'holdout_gap_intervals.csv',index=False)
summary=dict(status='complete',config=CFG,rows=len(RESULTS),conditions=len(PAIRED),independent_base_blocks=CFG['repeats'],
             independent_test_base_blocks=CFG['repeats']-CFG['meta_train_blocks'],primary=primary.to_dict('records'),
             all_three_shifts_supported=bool(primary.supported.all()),supported_scenarios=primary[primary.supported].scenario.tolist(),
             max_class_deviation=float(abs(RESULTS.positive_rate-.5).max()),max_matching_caliper_ratio=float(MATCHING.normalized_max_error.max()),
             input_novelty=novelty,implementation_checks=CHECKS,
             inference='Additional predictive value conditional on fixed method; not causal, not public-dataset H3.',
             multiple_comparisons='Three planned shift comparisons; each 98.333% percentile block interval, approximate familywise 95%.')
(RUN_DIR/'run_summary.json').write_text(json.dumps(summary,indent=2))
MANIFEST.update(status='complete',summary=summary)
(RUN_DIR/'manifest.json').write_text(json.dumps(MANIFEST,indent=2))
print(primary[['scenario','relative_mse_reduction','simultaneous_low','simultaneous_high','supported']].to_string(index=False))
print('All three shifts supported:',summary['all_three_shifts_supported'])
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,evaluation in zip(axes,['refit_fixed_method','frozen_v5']):
    g=META[(META.evaluation==evaluation)&META.control.eq('full_controls')&META.predictor.eq('selected_KTA')]
    mean=g.estimate.to_numpy();lo=g.simultaneous_low.to_numpy();hi=g.simultaneous_high.to_numpy()
    ax.errorbar(mean,np.arange(4),xerr=np.array([mean-lo,hi-mean]),fmt='o',capsize=3)
    ax.set_yticks(np.arange(4),g.scenario);ax.axvline(0,color='gray',lw=1);ax.set_title(evaluation)
    ax.set_xlabel('Held-out MSE reduction; 98.333% block interval')
fig.tight_layout();fig.savefig(RUN_DIR/'replication_effects.png',dpi=180);plt.show()
print('Completed:',RUN_DIR.resolve())
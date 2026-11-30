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

def kta_stats(K,y):
    kc=center_kernel(K)
    norm=np.linalg.norm(kc,'fro')
    raw=centered_kta(K,y)
    null=float(np.trace(kc)/((len(y)-1)*norm))
    return dict(raw=raw,null_mean=null,adjusted=raw-null)

def margin_summary(m,prefix):
    return {prefix+'_margin_'+name:float(value) for name,value in
            [('mean',np.mean(m)),('sd',np.std(m)),('q10',np.quantile(m,.1)),('q90',np.quantile(m,.9))]}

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
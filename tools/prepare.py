"""Rebuild the pinned input subset from local source files. No network, no pickle."""
from pathlib import Path
import hashlib, json, sys, shutil
import numpy as np

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
hashes = {
    'meta-test-dataset.json':'92f88c12a779c6a86a22040d511dce68f0a164d572acb42141ebae1e8958eea6',
    'bo-initializations.json':'71c5878ec1fcd66fbf375407a66281a370287d3d1eeb2e1e1fe07a8ec54c29db',
    'desc':'089307280bbd4ed1249932e841338216dfdd91c1bef28ddb53ccbee6c61c0726',
    'hplc.csv':'a342ec6fa88ae36d10430f9f761f8cfc26d59e1d646b6e17583556711681a35f',
    'suzuki.csv':'261c18daefd71736da8cd14d55dd79dada72fcc9c4a644afbc988b5b71182861'}
for file, digest in hashes.items():
    if hashlib.sha256((src/file).read_bytes()).hexdigest() != digest:
        raise ValueError('unexpected source '+file)
    if file.endswith('.csv'):
        shutil.copyfile(src/file,dst/file)
db, starts, desc = [json.loads((src/f).read_bytes()) for f in list(hashes)[:3]]
for task,s,d in [('svm','5891','9889'), ('xgboost','6767','31')]:
    data=db[s][d]
    X,y=np.asarray(data['X'],float),np.asarray(data['y'],float).reshape(-1)
    init=np.asarray([starts[s][d]['test'+str(j)] for j in range(5)],int)
    fields=np.asarray(desc[s]['variables_order'])
    print(task, X.shape, len(np.unique(X,axis=0)), y.min(), y.max(), init, y[init].max(axis=1))
    assert X.shape==(len(y),len(fields)) and np.isfinite(X).all() and np.isfinite(y).all()
    assert init.shape==(5,5) and init.min()>=0 and init.max()<len(X)
    np.savez_compressed(dst/(task+'.npz'),X=X,y=y,fields=fields,init=init,space=s,dataset=d)
manifest={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dst.iterdir()) if p.suffix in ('.npz','.csv')}
(dst/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

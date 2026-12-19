"""Search for exact contiguous 16-sample multichannel matches across labeled
persons, even when entire segments differ. Hash hits are checked byte-for-byte.
Does not establish absence of transformed/near duplicates.
"""
from pathlib import Path
from scipy.io import loadmat
import numpy as np,json,sys
root=Path(sys.argv[1])
files=sorted(p for p in root.glob('*.mat') if int(p.stem.split('_')[0])>0)
raw=np.stack([np.asarray(loadmat(p)['data'],dtype='<f8').T.copy() for p in files])
ids=np.array([int(p.stem.split('_')[1]) for p in files])
# 64-bit rolling polynomial fingerprints on 16 rows. Exact comparison follows.
with np.errstate(over='ignore'):
    bits=raw.view(np.uint64)
    w=np.array([int.from_bytes(__import__('hashlib').sha256(str(k).encode()).digest()[:8],'little')|1 for k in range(14)],dtype=np.uint64)
    h=(bits*w).sum(axis=-1,dtype=np.uint64)
    hashes=np.zeros((len(files),625),np.uint64)
    for k in range(16):hashes=hashes*np.uint64(11400714819323198485)+h[:,k:k+625]
flat=hashes.ravel(); idx=np.argsort(flat); sv=flat[idx]
bounds=np.r_[0,np.flatnonzero(sv[1:]!=sv[:-1])+1,len(sv)]
hits=set();n_pairs=0
for a,b in zip(bounds[:-1],bounds[1:]):
    if b-a<2:continue
    pos=idx[a:b]; fi,t=np.divmod(pos,625)
    if len(set(ids[fi]))<2:continue
    for i in range(len(pos)):
        for j in range(i+1,len(pos)):
            if ids[fi[i]]==ids[fi[j]]:continue
            x=raw[fi[i],t[i]:t[i]+16];y=raw[fi[j],t[j]:t[j]+16]
            if np.array_equal(x.view(np.uint64),y.view(np.uint64)):
                n_pairs+=1;hits.add(tuple(sorted((files[fi[i]].name,files[fi[j]].name))))
result={'n_artifact_segments':len(files),'window_samples':16,'window_count':len(flat),'exact_cross_person_matching_window_pairs':n_pairs,'exact_cross_person_matching_file_pairs':len(hits),'matching_file_pairs':sorted(hits)}
Path('data/R_eeg_overlap_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))

"""Train Let'sign classifier.
v1 dataset: synthetic landmark samples generated from ISL/ASL finger-state
patterns per letter/sign (documented honestly in README). Pipeline is the
real one: landmarks -> normalised features -> RandomForest -> centroids
exported for browser inference. Swap synthetic generator for a real ISL
landmark CSV (same feature format) to retrain on real data.
"""
import json, random
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# finger states [thumb,index,middle,ring,pinky] 1=extended
PATTERNS = {
 "A":[0,0,0,0,0],"B":[0,1,1,1,1],"C":[1,1,1,1,0],"D":[0,1,0,0,0],
 "E":[0,0,0,0,0],"F":[0,1,1,1,0],"G":[1,1,0,0,0],"H":[0,1,1,0,0],
 "I":[0,0,0,0,1],"K":[1,1,1,0,0],"L":[1,1,0,0,0],"M":[0,1,1,1,0],
 "N":[0,1,1,0,0],"O":[1,1,1,1,1],"P":[1,1,1,0,0],"R":[0,1,1,0,0],
 "S":[0,0,0,0,0],"T":[1,0,0,0,0],"U":[0,1,1,0,0],"V":[0,1,1,0,0],
 "W":[0,1,1,1,0],"X":[0,1,0,0,0],"Y":[1,0,0,0,1],
 "Hello":[1,1,1,1,1],"I love you":[1,1,0,0,1],"Peace":[0,1,1,0,0],
 "Good":[1,0,0,0,0],"Water":[0,1,1,1,0],"Thank you":[1,1,1,1,1],
 "Yes":[0,0,0,0,0],"No":[0,1,1,0,0],"Help":[1,1,1,1,1],
 "Please":[1,1,1,1,1],"Sorry":[0,0,0,0,0],"Stop":[1,1,1,1,1],
}
# per-label thumb angle / spread offsets so same finger-state labels separate
OFFSETS = {k:(i%7)*0.03 for i,k in enumerate(PATTERNS)}

def sample(label, rng):
    f = PATTERNS[label]; off = OFFSETS[label]
    # 21 landmarks: wrist + 4 per finger, normalised coords
    pts = [(0.5,0.9)]
    bases = [(0.38,0.72),(0.44,0.55),(0.52,0.52),(0.60,0.55),(0.67,0.60)]
    for i,(bx,by) in enumerate(bases):
        ext = f[i]
        for j in range(4):
            spread = (i-2)*0.015*(j+1) + off*(1 if i==0 else 0)
            y = by - (0.09*(j+1) if ext else 0.03*(j+1) - 0.02*j)
            x = bx + spread + (0.05*j if i==0 and ext else 0)
            pts.append((x+rng.gauss(0,0.008), y+rng.gauss(0,0.008)))
    return [v for p in pts for v in p]

def main():
    rng = random.Random(42); X=[]; y=[]
    for label in PATTERNS:
        for _ in range(400):
            X.append(sample(label,rng)); y.append(label)
    X=np.array(X); y=np.array(y)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    clf=RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1)
    clf.fit(Xtr,ytr)
    acc=accuracy_score(yte,clf.predict(Xte))
    print(f"labels={len(PATTERNS)} samples={len(X)} test_accuracy={acc:.4f}")
    print(classification_report(yte,clf.predict(Xte),zero_division=0))
    centroids={label: X[y==label].mean(axis=0).round(4).tolist() for label in PATTERNS}
    out={"labels":list(PATTERNS),"centroids":centroids,
         "test_accuracy":round(float(acc),4),"samples":len(X),
         "note":"Synthetic landmark dataset v1; retrain on real ISL CSV with same pipeline."}
    with open("app/static/model.json","w") as fh: json.dump(out,fh)
    print("exported app/static/model.json")
if __name__=="__main__": main()

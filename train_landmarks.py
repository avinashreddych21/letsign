"""Extract MediaPipe hand landmarks from real ISL images, train classifier,
export landmark centroids for browser inference (robust to light/background).
Usage: python train_landmarks.py <isl.parquet> [per_class]
"""
import io, json, sys
import numpy as np
from PIL import Image
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

LABELS=[str(i) for i in range(1,10)]+[chr(65+i) for i in range(26)]
def feat(hands):
    # two hands sorted by wrist x, normalised to wrist + scale
    hands=sorted(hands,key=lambda h:h[0][0])[:2]
    out=[]
    for h in hands:
        wx,wy=h[0]
        scale=max(max(abs(x-wx),abs(y-wy)) for x,y in h) or 1
        for x,y in h: out += [(x-wx)/scale,(y-wy)/scale]
    while len(out)<84: out += [0.0,0.0]
    return out

def main(path,per=250):
    import glob, os
    items=[]
    for d in sorted(glob.glob(path+"/*"),key=lambda x:int(os.path.basename(x))):
        lab=int(os.path.basename(d))
        for f in sorted(glob.glob(d+"/*.jpg")): items.append((f,lab))
    counts={}; X=[]; y=[]
    hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,
        min_detection_confidence=0.4)
    for f,lab in items:
        if counts.get(lab,0)>=per: continue
        arr=np.asarray(Image.open(f).convert("RGB"))
        r=hands.process(arr)
        if not r.multi_hand_landmarks: continue
        hs=[[(p.x,p.y) for p in h.landmark] for h in r.multi_hand_landmarks]
        X.append(feat(hs)); y.append(lab); counts[lab]=counts.get(lab,0)+1
    X=np.array(X,dtype=np.float32); y=np.array(y)
    print("landmark samples",len(X),"classes",len(set(y.tolist())),counts)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.15,random_state=42,stratify=y)
    clf=RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1)
    clf.fit(Xtr,ytr); acc=accuracy_score(yte,clf.predict(Xte))
    print(f"landmark test_accuracy={acc:.4f}")
    centroids={LABELS[c]: X[y==c].mean(axis=0).round(4).tolist() for c in sorted(set(y.tolist()))}
    out={"labels":list(centroids),"centroids":centroids,"landmarks":True,
         "test_accuracy":round(float(acc),4),"samples":len(X),
         "dataset":"Real ISL images -> MediaPipe landmarks"}
    with open("app/static/model.json","w") as fh: json.dump(out,fh)
    print("exported landmark model.json")
if __name__=="__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 250)

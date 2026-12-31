"""Train Let'sign on real ISL images (Hemg/Indian_sign_language_dataset,
42,745 images, 35 classes: A-Z + 1-9). Features: 32x32 grayscale.
Model: RandomForest for measured accuracy; class centroids exported for
browser inference. Usage: python train_real.py <isl.parquet>
"""
import io, json, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

LABELS=[str(i) for i in range(1,10)]+[chr(65+i) for i in range(26)]
def main(path):
    t=pq.read_table(path); imgs=t["image"].to_pylist(); y=np.array(t["label"].to_pylist())
    X=np.zeros((len(imgs),1024),dtype=np.float32)
    for i,im in enumerate(imgs):
        b=im["bytes"] if isinstance(im,dict) else im
        pic=Image.open(io.BytesIO(b)).convert("L").resize((32,32))
        X[i]=np.asarray(pic,dtype=np.float32).ravel()/255.0
        if i%10000==0: print(i)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.15,random_state=42,stratify=y)
    clf=RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=-1)
    clf.fit(Xtr,ytr); acc=accuracy_score(yte,clf.predict(Xte))
    print(f"samples={len(X)} classes={len(set(y.tolist()))} test_accuracy={acc:.4f}")
    centroids={LABELS[c]: X[y==c].mean(axis=0).round(3).tolist() for c in sorted(set(y.tolist()))}
    out={"labels":list(centroids),"centroids":centroids,"size":32,
         "test_accuracy":round(float(acc),4),"samples":len(X),
         "dataset":"Hemg/Indian_sign_language_dataset (real ISL images)"}
    with open("app/static/model.json","w") as fh: json.dump(out,fh)
    print("exported app/static/model.json")
if __name__=="__main__": main(sys.argv[1])

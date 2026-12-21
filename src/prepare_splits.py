from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from config import RAW_DATA_DIR, PROCESSED_DIR, SEED, CLASS_NAMES

def prepare():
    csv=RAW_DATA_DIR/"train.csv"
    df=pd.read_csv(csv)
    required={"Id","Label"}
    if not required.issubset(df.columns): raise ValueError(f"Expected columns {required}; found {df.columns.tolist()}")
    if df[["Id","Label"]].isna().any().any(): raise ValueError("Missing IDs or labels")
    known=set(CLASS_NAMES)
    unknown=set(df.Label)-known
    if unknown: raise ValueError(f"Unknown labels: {unknown}")
    df["label_id"]=df["Label"].map({c:i for i,c in enumerate(CLASS_NAMES)})
    df["relative_path"]="train/train/"+df["Id"].astype(str)
    missing=[p for p in df.relative_path if not (RAW_DATA_DIR/p).is_file()]
    if missing: raise FileNotFoundError(f"{len(missing)} images missing; first: {missing[:3]}")
    train,tmp=train_test_split(df,test_size=.30,random_state=SEED,stratify=df.Label)
    val,test=train_test_split(tmp,test_size=.50,random_state=SEED,stratify=tmp.Label)
    PROCESSED_DIR.mkdir(parents=True,exist_ok=True)
    for name,part in [("train_split.csv",train),("validation_split.csv",val),("heldout_test_split.csv",test)]:
        part[["Id","Label","label_id","relative_path"]].to_csv(PROCESSED_DIR/name,index=False)
    external=sorted((RAW_DATA_DIR/"test"/"test").glob("*"))
    pd.DataFrame({"Id":[p.name for p in external],"relative_path":["test/test/"+p.name for p in external],
                  "label_status":"unlabeled_external_prediction_only"}).to_csv(PROCESSED_DIR/"external_unlabeled_test_manifest.csv",index=False)
    print("Saved stratified splits:",len(train),len(val),len(test))
    print("Unlabeled external images:",len(external))
if __name__=="__main__": prepare()

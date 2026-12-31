import glob,hashlib,pandas as pd,numpy as np
def days(root):
    seen=set()
    for f in sorted(glob.glob(root+"/C*/*/Process Data/*.csv")):
        h=hashlib.md5(open(f,"rb").read()).hexdigest()
        if h in seen: continue
        seen.add(h)
        L=open(f,errors="replace").read().splitlines()
        top=next(k for k,l in enumerate(L[:10]) if "FT305/OUT.CV" in l)
        d=pd.read_csv(f,skiprows=top,low_memory=False,encoding_errors="replace").iloc[1:]
        yield f.split("/")[-1][:-4], d, L

import pandas as pd
FEATURES=['pclass','sex','age','fare']
def predict(model,pclass,sex,age,fare):
    if pclass not in (1,2,3) or sex not in ('female','male') or not 0<=age<=80 or not 0<=fare<=513:
        raise ValueError('Choose valid passenger inputs.')
    row=pd.DataFrame([[pclass,int(sex=='female'),age,fare]],columns=FEATURES)
    return float(model.predict_proba(row)[0,list(model.classes_).index(1)])

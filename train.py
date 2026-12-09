from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
ROOT=Path(__file__).resolve().parent
FEATURES=['pclass','sex','age','fare']
def train():
    source=ROOT/'titanic.csv'
    df=pd.read_csv(source if source.exists() else 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv')[['survived',*FEATURES]].dropna().copy()
    df['sex']=df.sex.map({'male':0,'female':1})
    X_train,X_test,y_train,y_test=train_test_split(df[FEATURES],df.survived,test_size=.2,random_state=42,stratify=df.survived)
    model=DecisionTreeClassifier(max_depth=4,random_state=42).fit(X_train,y_train)
    joblib.dump(model,ROOT/'model.joblib')
    print(f'Test accuracy: {model.score(X_test,y_test):.2%}')
if __name__=='__main__': train()

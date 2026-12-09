from pathlib import Path
import joblib
import streamlit as st
from predictor import predict
from train import train
st.set_page_config(page_title='Titanic Survival Lab',page_icon='🚢')
@st.cache_resource
def load_model():
    path=Path(__file__).resolve().parent/'model.joblib'
    if not path.exists():
        train()
    return joblib.load(path)
st.title('Titanic Survival Lab')
st.write('Explore a historical passenger survival model.')
st.caption('InternCircle · Data Science & AI · Project 05')
with st.form('passenger'):
    pclass=st.selectbox('Ticket class',[1,2,3])
    sex=st.radio('Sex',['female','male'],horizontal=True)
    age=st.slider('Age (years)',0.0,80.0,30.0,0.5)
    fare=st.slider('Fare paid (historical pounds)',0.0,513.0,30.0,0.5)
    submitted=st.form_submit_button('Predict survival',type='primary')
if submitted:
    try:
        chance=predict(load_model(),pclass,sex,age,fare)
        st.metric('Estimated survival probability',f'{chance:.1%}')
        st.progress(chance)
        st.caption('Decision tree estimate from historical records; not a calibrated guarantee.')
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        st.error('Unable to load or train the model. Check the dataset connection and package versions.')
st.info('Educational example only. Historical patterns are not advice. No personal information is requested or stored.')

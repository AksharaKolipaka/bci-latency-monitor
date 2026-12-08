"""NeuroLab: data first, four controlled systems investigations."""
from pathlib import Path
import sys,uuid
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import streamlit as st
from src.education.theme import CSS
from src.education.homepage import home
from src.education.study_page import experiment,progress
from src.education.study_service import get_study_service
from src.education.site_content import EXPERIMENTS

st.set_page_config(page_title='NeuroLab · Computer systems and neural data',page_icon=None,layout='centered',initial_sidebar_state='collapsed')
st.markdown(CSS,unsafe_allow_html=True)
st.session_state.setdefault('page','home')
st.session_state.setdefault('study_owner',uuid.uuid4().hex)
service=get_study_service()
service.heartbeat(st.session_state['study_owner'])
page=st.session_state['page']
if page in EXPERIMENTS:
    experiment(page,service,st.session_state['study_owner'])
else:
    progress(service,st.session_state['study_owner'],'home')
    home()

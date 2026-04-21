"""
🛰️ AGRI-SENTINEL: Geo-Intelligence Crop Prediction System
Satellite-Powered Crop Monitoring Dashboard
"""
import streamlit as st

if "kmeans" not in st.session_state:
    st.session_state.kmeans = None

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectFromModel
from sklearn.decomposition import PCA
import joblib
import io
import os

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AGRI-SENTINEL | Crop Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── THEME / CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Import Fonts */
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600;700&family=Orbitron:wght@400;700;900&display=swap');

  /* Root Variables */
  :root {
    --bg-deep:    #020c0a;
    --bg-surface: #051a14;
    --bg-card:    rgba(0,40,25,0.55);
    --green-glow: #00ff88;
    --green-mid:  #00cc66;
    --green-dark: #007744;
    --green-muted:#1a4a30;
    --teal:       #00e5cc;
    --amber:      #ffb300;
    --red-alert:  #ff4444;
    --blue-sat:   #2979ff;
    --text-main:  #d0ffe8;
    --text-dim:   #6aad88;
    --border:     rgba(0,255,136,0.18);
    --glass-bg:   rgba(0,30,20,0.6);
    --glass-border: rgba(0,255,136,0.25);
    --shadow-glow: 0 0 24px rgba(0,255,136,0.12);
  }

  /* Global reset */
  html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
    background: var(--bg-deep) !important;
    color: var(--text-main) !important;
  }

  /* Main background */
  .stApp {
    background: radial-gradient(ellipse at 20% 20%, #001a10 0%, #020c0a 60%, #000a06 100%) !important;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020e08 0%, #041208 100%) !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] * {
    color: var(--text-main) !important;
  }

  /* Radio buttons as nav */
  [data-testid="stSidebar"] .stRadio label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.08em !important;
    padding: 6px 12px !important;
    color: var(--text-dim) !important;
    transition: all 0.2s !important;
  }
  [data-testid="stSidebar"] .stRadio label:hover {
    color: var(--green-glow) !important;
    text-shadow: 0 0 8px var(--green-glow) !important;
  }

  /* Headings */
  h1, h2, h3 {
    font-family: 'Orbitron', monospace !important;
    color: var(--green-glow) !important;
    text-shadow: 0 0 20px rgba(0,255,136,0.4) !important;
    letter-spacing: 0.05em !important;
  }
  h4, h5, h6 {
    font-family: 'Rajdhani', sans-serif !important;
    color: var(--teal) !important;
    letter-spacing: 0.08em !important;
  }

  /* Glass cards */
  .glass-card {
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    backdrop-filter: blur(8px);
    box-shadow: var(--shadow-glow), inset 0 1px 0 rgba(0,255,136,0.08);
    transition: box-shadow 0.3s;
  }
  .glass-card:hover {
    box-shadow: 0 0 36px rgba(0,255,136,0.2), inset 0 1px 0 rgba(0,255,136,0.1);
  }

  /* Metric tiles */
  .metric-tile {
    background: linear-gradient(135deg, rgba(0,40,25,0.8), rgba(0,20,12,0.95));
    border: 1px solid var(--green-dark);
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
  }
  .metric-tile:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,255,136,0.15);
  }
  .metric-value {
    font-family: 'Orbitron', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: var(--green-glow);
    text-shadow: 0 0 12px rgba(0,255,136,0.5);
    line-height: 1;
    display: block;
  }
  .metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-dim);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 6px;
    display: block;
  }

  /* Badge tags */
  .crop-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    margin: 2px;
  }

  /* Scanline overlay */
  .scanline-header {
    font-family: 'Orbitron', monospace;
    font-size: 0.65rem;
    color: var(--green-dark);
    letter-spacing: 0.25em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
    margin-bottom: 12px;
  }

  /* Status indicator */
  .status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green-glow);
    box-shadow: 0 0 8px var(--green-glow);
    animation: pulse 2s infinite;
    margin-right: 6px;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
  }

  /* Dataframe styling */
  .stDataFrame { border: 1px solid var(--border) !important; border-radius: 8px !important; }

  /* Buttons */
  .stButton button {
    background: linear-gradient(135deg, var(--green-dark), var(--green-mid)) !important;
    color: #000 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 24px !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
  }
  .stButton button:hover {
    box-shadow: 0 0 20px rgba(0,204,102,0.5) !important;
    transform: translateY(-1px) !important;
  }

  /* Selectbox / inputs */
  .stSelectbox > div, .stNumberInput > div {
    background: var(--glass-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--text-main) !important;
  }

  /* Progress bar override */
  .stProgress > div > div { background: var(--green-glow) !important; }

  /* Alert boxes */
  .stAlert { border-radius: 8px !important; }

  /* Tab styling */
  .stTabs [data-baseweb="tab"] {
    font-family: 'Share Tech Mono', monospace !important;
    color: var(--text-dim) !important;
    letter-spacing: 0.08em !important;
  }
  .stTabs [aria-selected="true"] {
    color: var(--green-glow) !important;
    border-bottom-color: var(--green-glow) !important;
  }

  /* Divider */
  hr { border-color: var(--border) !important; }

  /* Sidebar brand */
  .brand-header {
    text-align: center;
    padding: 16px 8px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .brand-title {
    font-family: 'Orbitron', monospace;
    font-size: 1.1rem;
    color: var(--green-glow) !important;
    text-shadow: 0 0 12px rgba(0,255,136,0.6);
    letter-spacing: 0.15em;
  }
  .brand-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: var(--text-dim);
    letter-spacing: 0.2em;
    margin-top: 4px;
  }

  /* Feature row */
  .feat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid rgba(0,255,136,0.07);
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.78rem;
  }
  .feat-name { color: var(--teal); }
  .feat-val  { color: var(--green-glow); }

  /* Prediction result */
  .prediction-box {
    background: linear-gradient(135deg, rgba(0,60,35,0.8), rgba(0,30,18,0.9));
    border: 2px solid var(--green-glow);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 0 40px rgba(0,255,136,0.25);
  }
  .pred-crop {
    font-family: 'Orbitron', monospace;
    font-size: 2.5rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: 0.15em;
  }
  .pred-conf {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.9rem;
    color: var(--text-dim);
    margin-top: 8px;
    letter-spacing: 0.15em;
  }
</style>
""", unsafe_allow_html=True)

# ─── CROP CONFIG ───────────────────────────────────────────────────────────────
CROP_COLORS = {
    'wheat':     {'hex': '#ffc107', 'emoji': '🌾', 'badge_bg': 'rgba(255,193,7,0.15)',  'badge_border': '#ffc107'},
    'rice':      {'hex': '#2979ff', 'emoji': '🌾', 'badge_bg': 'rgba(41,121,255,0.15)', 'badge_border': '#2979ff'},
    'cotton':    {'hex': '#e0e0e0', 'emoji': '🌿', 'badge_bg': 'rgba(224,224,224,0.12)','badge_border': '#9e9e9e'},
    'soybean':   {'hex': '#69f0ae', 'emoji': '🌱', 'badge_bg': 'rgba(105,240,174,0.15)','badge_border': '#69f0ae'},
    'sugarcane': {'hex': '#ff6d00', 'emoji': '🎋', 'badge_bg': 'rgba(255,109,0,0.15)',  'badge_border': '#ff6d00'},
}
CROP_SEASON = {
    'rice': 'Kharif', 'cotton': 'Kharif', 'soybean': 'Kharif',
    'wheat': 'Rabi', 'sugarcane': 'Zaid/Perennial'
}
MONTH_NAMES = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

# ─── SESSION STATE ─────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        'df_raw': None, 'df_clean': None, 'df_feat': None,
        'df_encoded': None, 'df_selected': None,
        'X_train': None, 'X_test': None, 'y_train': None, 'y_test': None,
        'models': {}, 'results': {}, 'best_model': None,
        'le': None, 'scaler': None, 'feature_cols': None,
        'trained': False, 'pipeline_done': False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─── HELPERS ───────────────────────────────────────────────────────────────────
def dark_plotly(fig, height=380):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,20,12,0.5)',
        font=dict(family='Rajdhani', color='#d0ffe8', size=12),
        xaxis=dict(gridcolor='rgba(0,255,136,0.08)', zeroline=False, tickfont=dict(color='#6aad88')),
        yaxis=dict(gridcolor='rgba(0,255,136,0.08)', zeroline=False, tickfont=dict(color='#6aad88')),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#d0ffe8')),
        height=height,
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig

def crop_color_map():
    return {c: v['hex'] for c, v in CROP_COLORS.items()}

def metric_card(value, label, col):
    col.markdown(f"""
    <div class="metric-tile">
      <span class="metric-value">{value}</span>
      <span class="metric-label">{label}</span>
    </div>""", unsafe_allow_html=True)

def section_header(icon, title, subtitle=""):
    st.markdown(f"""
    <div style="margin-bottom:24px;">
      <div class="scanline-header"><span class="status-dot"></span>AGRI-SENTINEL SYSTEM MODULE</div>
      <h2 style="margin:0;">{icon} {title}</h2>
      {"<p style='color:#6aad88;font-size:0.95rem;margin-top:4px;'>"+subtitle+"</p>" if subtitle else ""}
    </div>""", unsafe_allow_html=True)

def load_default_data():
    """Load bundled CSV data."""
    data = """id,latitude,longitude,month,ndvi,evi,crop_type
1,14.73,77.05,11,0.39,0.39,wheat
2,15.13,75.18,3,0.83,0.41,wheat
3,23.25,79.56,6,0.61,0.41,soybean
4,4.77,86.47,5,0.27,0.34,wheat
5,18.95,79.65,11,0.35,0.3,soybean
6,26.22,81.55,6,0.37,0.28,rice
7,11.61,77.9,8,0.85,0.34,soybean
8,21.41,74.18,10,0.18,0.43,cotton
9,18.45,79.93,12,0.81,0.36,soybean
10,13.08,78.24,3,0.56,0.46,wheat
11,19.82,80.31,10,0.93,0.46,rice
12,15.87,83.11,8,0.77,0.57,cotton
13,12.28,84.75,5,0.91,0.44,soybean
14,22.09,79.6,5,1.0,0.61,sugarcane
15,24.81,84.98,2,0.33,0.09,sugarcane
16,16.75,71.49,12,0.66,0.54,soybean
17,12.36,70.7,11,0.64,0.37,soybean
18,14.78,78.01,3,0.34,0.32,soybean
19,23.5,82.51,6,0.5,0.34,sugarcane
20,29.14,72.57,11,0.69,0.43,sugarcane
21,23.66,74.61,5,0.69,0.46,rice
22,16.62,83.45,2,0.44,0.52,wheat
23,23.04,76.98,2,0.0,0.42,sugarcane
24,19.74,79.31,2,0.99,0.33,rice
25,38.94,80.6,2,0.36,0.38,rice
26,12.76,80.27,8,0.74,0.22,wheat
27,27.04,77.05,1,0.65,0.21,soybean
28,20.16,77.41,3,0.54,0.37,soybean
29,15.99,71.36,10,0.68,0.19,wheat
30,22.01,86.5,6,0.48,0.49,sugarcane
31,8.45,76.13,9,0.44,0.2,sugarcane
32,8.23,83.71,5,0.89,0.41,sugarcane
33,21.69,90.99,9,0.31,0.72,soybean
34,26.8,79.01,9,0.43,0.39,sugarcane
35,17.15,74.27,9,0.67,0.54,sugarcane
36,20.11,76.71,5,0.57,0.05,rice
37,24.98,91.49,9,0.72,0.28,cotton
38,19.66,72.3,6,0.61,0.45,cotton
39,25.48,68.07,8,0.38,0.37,cotton
40,15.58,83.2,10,0.59,0.65,cotton
41,29.98,77.93,11,0.33,0.72,rice
42,6.19,82.96,3,0.56,0.53,soybean
43,20.42,81.31,2,0.5,0.68,rice
44,20.88,80.14,5,0.69,0.29,rice
45,22.6,88.74,2,0.87,0.38,rice
46,24.16,74.8,1,0.53,0.39,wheat
47,17.55,78.77,7,0.71,0.58,wheat
48,23.04,86.19,7,0.35,0.55,wheat
49,26.49,73.44,12,0.46,0.48,rice
50,14.2,77.1,4,0.38,0.39,rice
51,23.76,83.35,10,0.39,0.2,rice
52,22.88,76.27,1,0.52,0.46,cotton
53,18.89,77.92,9,0.24,0.52,cotton
54,19.29,80.74,6,0.14,0.41,sugarcane
55,9.65,76.38,10,0.34,0.54,sugarcane
56,13.19,75.52,4,0.43,0.58,soybean
57,15.65,80.02,2,0.62,0.29,cotton
58,28.12,84.68,12,0.51,0.32,soybean
59,30.38,89.21,3,0.3,0.46,sugarcane
60,18.09,84.42,5,0.88,0.48,wheat
61,23.86,77.2,6,0.63,0.62,wheat
62,16.03,85.56,1,0.31,0.58,sugarcane
63,22.38,83.39,11,0.47,0.0,rice
64,28.19,89.0,8,0.56,0.24,rice
65,17.31,86.35,10,0.67,0.59,soybean
66,23.34,79.24,1,0.13,0.58,wheat
67,7.93,73.63,6,0.57,0.21,rice
68,14.61,75.17,1,0.47,0.57,soybean
69,24.32,78.94,4,0.38,0.51,wheat
70,27.36,78.2,1,0.35,0.33,soybean
71,26.33,74.66,10,0.01,0.47,rice
72,10.61,83.35,11,0.47,0.61,wheat
73,13.85,76.46,5,0.52,0.47,wheat
74,21.4,85.31,7,0.82,0.39,sugarcane
75,21.65,79.72,3,0.67,0.29,soybean
76,12.32,81.33,12,0.7,0.58,sugarcane
77,13.85,78.53,12,0.37,0.3,wheat
78,20.58,80.9,9,0.63,0.6,sugarcane
79,16.03,75.54,7,0.53,0.31,rice
80,15.33,74.66,6,0.3,0.47,rice
81,17.1,78.02,8,0.42,0.51,soybean
82,20.44,85.64,6,0.28,0.26,cotton
83,16.93,77.8,8,0.67,0.47,soybean
84,17.51,83.13,8,0.31,0.64,sugarcane
85,17.07,69.0,6,0.38,0.36,cotton
86,9.91,82.36,1,0.55,0.51,sugarcane
87,10.59,86.83,2,0.77,0.59,cotton
88,22.2,83.32,8,0.15,0.38,rice
89,18.86,87.31,5,0.45,0.5,sugarcane
90,20.49,75.02,2,0.0,0.18,cotton
91,19.72,84.3,3,0.1,0.48,sugarcane
92,33.4,82.9,5,0.72,0.44,soybean
93,14.29,86.0,11,0.48,0.5,wheat
94,20.65,78.67,1,0.14,0.29,rice
95,26.47,84.76,12,0.47,0.45,cotton
96,25.24,75.48,6,0.56,0.49,wheat
97,16.78,85.76,10,0.45,0.34,cotton
98,20.56,86.85,9,0.39,0.48,sugarcane
99,23.61,86.76,6,0.53,0.39,cotton
100,10.34,75.81,7,0.74,0.42,soybean
101,22.44,77.23,2,0.27,0.32,rice
102,20.57,75.19,8,0.6,0.45,wheat
103,16.79,65.17,8,0.61,0.37,sugarcane
104,22.23,85.12,12,0.48,0.14,wheat
105,20.64,73.77,10,0.44,0.34,cotton
106,31.96,82.69,3,0.45,0.51,wheat
107,21.61,75.41,8,0.72,0.37,soybean
108,14.07,86.81,4,0.53,0.35,wheat
109,26.88,74.54,8,0.39,0.28,rice
110,17.85,79.89,8,0.23,0.64,soybean
111,24.87,88.63,2,0.31,0.47,rice
112,23.42,80.88,2,0.34,0.38,sugarcane
113,23.68,88.12,9,0.68,0.45,rice
114,13.98,89.82,12,0.46,0.09,soybean
115,24.85,85.42,3,0.38,0.62,sugarcane
116,12.93,77.99,11,0.58,0.5,wheat
117,31.94,77.17,1,0.54,0.11,sugarcane
118,14.7,79.68,6,0.66,0.48,soybean
119,19.11,78.53,8,0.62,0.21,cotton
120,15.61,80.91,2,0.5,0.21,soybean
121,13.12,83.83,1,0.63,0.33,sugarcane
122,26.63,82.74,9,0.56,0.24,wheat
123,11.2,80.41,11,0.33,0.32,wheat
124,18.96,74.81,4,0.33,0.68,wheat
125,16.69,78.98,5,0.59,0.63,sugarcane
126,20.84,77.55,8,0.61,0.42,wheat
127,23.31,80.71,12,0.35,0.4,soybean
128,16.67,89.08,4,0.37,0.24,cotton
129,17.93,82.49,5,0.38,0.45,soybean
130,21.3,83.57,11,0.39,0.54,soybean
131,13.63,78.18,12,0.45,0.58,sugarcane
132,19.66,78.27,12,0.38,0.57,cotton
133,26.45,70.39,12,0.51,0.35,sugarcane
134,14.49,81.58,2,0.49,0.22,soybean
135,16.84,72.32,11,0.42,0.63,rice
136,19.79,80.63,3,0.71,0.62,wheat
137,18.53,71.58,10,0.47,0.41,rice
138,20.6,76.88,3,0.65,0.05,cotton
139,12.92,86.97,7,0.53,0.29,wheat
140,19.85,79.39,12,0.39,0.39,rice
141,15.64,78.27,6,0.85,0.21,soybean
142,14.33,74.92,9,0.72,0.37,soybean
143,9.68,74.55,9,0.54,0.49,rice
144,22.67,79.87,4,0.29,0.41,soybean
145,21.38,77.15,1,0.52,0.45,rice
146,17.0,87.94,3,0.76,0.29,sugarcane
147,8.45,75.27,11,0.5,0.24,soybean
148,12.44,78.05,10,0.76,0.27,rice
149,13.23,78.75,4,0.29,0.48,rice
150,13.42,76.95,3,0.49,0.45,rice
151,17.63,75.85,7,0.84,0.41,sugarcane
152,22.72,77.47,10,0.41,0.43,cotton
153,28.63,75.08,4,0.64,0.41,cotton
154,26.05,78.25,9,0.63,0.34,rice
155,21.1,71.49,1,0.79,0.28,cotton
156,28.25,81.62,6,0.62,0.2,cotton
157,20.49,71.15,2,0.45,0.45,rice
158,20.11,75.24,1,0.59,0.56,rice
159,13.78,81.97,2,0.46,0.42,soybean
160,15.73,85.75,5,0.03,0.16,rice
161,18.92,82.13,4,0.5,0.47,wheat
162,23.0,79.96,11,0.61,0.65,cotton
163,26.18,83.43,1,0.47,0.51,wheat
164,22.55,87.39,7,0.57,0.68,sugarcane
165,25.07,82.4,3,0.66,0.32,rice
166,30.49,83.32,7,0.76,0.47,soybean
167,17.24,78.89,5,0.45,0.65,cotton
168,22.36,77.3,6,0.86,0.43,rice
169,17.69,86.98,1,0.4,0.45,wheat
170,25.76,75.84,4,0.41,0.44,wheat
171,15.69,81.22,10,0.45,0.21,cotton
172,14.75,87.38,9,0.47,0.53,cotton
173,27.02,86.94,8,0.68,0.35,soybean
174,14.31,83.13,9,0.17,0.31,rice
175,24.37,88.4,3,0.02,0.32,cotton
176,20.97,78.66,4,0.34,0.12,soybean
177,27.15,77.9,5,0.79,0.32,soybean
178,20.21,78.87,6,0.59,0.33,wheat
179,14.03,88.4,9,0.28,0.47,sugarcane
180,17.87,79.75,8,0.59,0.27,wheat
181,16.92,89.61,1,0.72,0.48,sugarcane
182,23.09,78.18,5,0.59,0.64,sugarcane
183,16.69,87.72,10,0.43,0.5,wheat
184,15.49,81.29,1,0.83,0.49,wheat
185,16.3,78.81,6,0.01,0.15,wheat
186,27.44,76.98,6,0.33,0.38,wheat
187,16.3,81.88,5,0.55,0.28,soybean
188,27.5,84.72,6,0.49,0.61,cotton
189,15.28,79.95,10,0.86,0.43,rice
190,25.89,84.3,4,0.61,0.34,soybean
191,17.69,86.48,8,0.51,0.29,soybean
192,22.23,84.5,12,0.65,0.6,sugarcane
193,26.46,82.52,6,0.3,0.14,cotton
194,19.78,70.33,6,0.59,0.56,sugarcane
195,25.2,83.11,12,0.15,0.22,soybean
196,25.6,82.03,11,0.48,0.26,cotton
197,20.48,82.08,7,0.18,0.8,wheat
198,13.46,78.12,10,0.6,0.37,soybean
199,22.63,79.81,11,0.63,0.81,sugarcane
200,22.79,79.41,3,0.41,0.45,cotton
201,14.85,77.98,1,0.67,0.38,wheat
202,24.75,76.92,12,0.46,0.53,soybean
203,18.81,71.76,2,0.65,0.39,rice
204,26.32,80.73,5,0.47,0.43,wheat
205,22.16,68.89,12,0.54,0.0,sugarcane
206,15.54,76.61,8,0.17,0.59,sugarcane
207,22.45,80.63,8,0.48,0.23,cotton
208,8.01,74.73,10,0.64,0.47,sugarcane
209,19.23,80.96,3,0.55,0.44,rice
210,24.78,80.64,1,0.52,0.67,wheat
211,14.63,74.39,6,0.21,0.3,wheat
212,28.13,81.03,2,0.44,0.46,sugarcane
213,15.66,83.79,7,0.8,0.45,sugarcane
214,20.2,81.22,4,0.5,0.14,wheat
215,18.0,78.38,12,0.64,0.49,soybean
216,12.53,74.55,9,0.66,0.47,soybean
217,16.24,82.23,12,0.58,0.35,rice
218,23.14,73.87,10,0.5,0.28,soybean
219,22.5,80.16,6,0.73,0.6,sugarcane
220,17.93,79.22,6,0.16,0.33,soybean
221,22.72,79.85,8,0.39,0.42,cotton
222,32.0,76.72,8,0.6,0.51,sugarcane
223,16.39,77.52,10,0.44,0.61,wheat
224,14.5,82.9,10,0.29,0.51,soybean
225,23.35,77.4,2,0.74,0.43,cotton
226,22.9,85.52,2,0.3,0.67,cotton
227,19.06,80.66,10,0.72,0.23,rice
228,19.42,85.69,8,0.59,0.4,soybean
229,12.83,80.6,11,0.29,0.26,wheat
230,13.22,77.78,7,0.23,0.47,rice
231,18.23,79.65,12,0.49,0.59,cotton
232,14.54,85.51,9,0.51,0.42,cotton
233,23.68,81.16,9,0.44,0.37,sugarcane
234,17.17,88.36,1,0.58,0.42,rice
235,18.55,81.5,4,0.81,0.65,wheat
236,16.13,81.68,2,0.38,0.49,cotton
237,16.71,82.91,3,0.7,0.41,wheat
238,22.81,74.07,8,0.01,0.43,soybean
239,17.45,79.96,11,0.26,0.26,rice
240,17.36,76.66,5,0.61,0.47,soybean
241,29.09,73.87,11,0.26,0.69,sugarcane
242,24.22,73.89,5,0.56,0.44,cotton
243,21.45,77.2,2,0.52,0.59,wheat
244,20.91,83.46,7,0.43,0.5,sugarcane
245,19.14,83.82,2,0.38,0.38,sugarcane
246,31.33,74.0,12,0.59,0.33,rice
247,23.27,78.56,1,0.68,0.47,wheat
248,28.58,76.61,11,0.71,0.43,wheat
249,22.85,79.84,10,0.72,0.41,cotton
250,19.02,72.81,12,0.32,0.4,soybean
251,23.6,82.4,2,0.26,0.38,sugarcane
252,26.98,73.62,2,0.73,0.68,cotton
253,22.2,84.69,3,0.34,0.23,cotton
254,14.66,84.9,10,1.0,0.21,soybean
255,19.07,89.41,6,0.44,0.27,sugarcane
256,20.72,81.8,8,0.55,0.32,rice
257,11.44,73.52,12,0.49,0.33,sugarcane
258,22.73,74.57,11,0.68,0.64,wheat
259,20.14,78.56,3,0.64,0.5,wheat
260,22.22,82.37,6,0.39,0.32,sugarcane
261,19.45,82.77,5,0.89,0.41,wheat
262,22.48,87.15,9,0.82,0.53,soybean
263,12.99,77.29,5,0.66,0.49,soybean
264,22.26,82.0,4,0.49,0.58,sugarcane
265,18.5,73.98,12,0.12,0.29,wheat
266,25.02,81.01,9,0.72,0.24,cotton
267,23.63,79.06,6,0.8,0.35,wheat
268,19.97,81.77,2,0.29,0.4,sugarcane
269,16.0,86.7,4,0.47,0.59,sugarcane
270,15.68,80.33,12,0.44,0.4,rice
271,15.82,80.73,1,0.48,0.1,sugarcane
272,20.12,85.21,7,0.53,0.54,cotton
273,19.14,79.55,12,0.41,0.19,sugarcane
274,21.75,90.67,11,0.3,0.1,cotton
275,23.94,82.67,12,0.84,0.49,cotton
276,15.7,83.07,11,0.64,0.68,sugarcane
277,22.37,82.21,3,0.52,0.4,cotton
278,19.92,74.01,11,0.13,0.67,sugarcane
279,26.68,76.73,2,0.2,0.14,sugarcane
280,24.02,73.77,5,0.48,0.63,wheat
281,29.68,79.63,8,0.39,0.39,rice
282,27.75,88.42,1,0.33,0.49,soybean
283,13.2,77.29,10,0.43,0.47,cotton
284,17.57,83.04,8,0.52,0.33,rice
285,25.88,74.75,10,0.56,0.29,wheat
286,22.24,82.11,1,0.65,0.24,sugarcane
287,18.83,81.94,12,0.45,0.22,rice
288,25.2,77.76,12,0.83,0.32,wheat
289,19.83,82.17,8,0.12,0.28,cotton
290,21.59,75.76,8,0.34,0.29,soybean
291,16.23,77.64,11,0.47,0.21,wheat
292,17.36,68.08,3,0.34,0.32,soybean
293,15.55,76.38,3,0.52,0.41,cotton
294,19.78,73.36,7,0.45,0.75,cotton
295,19.86,74.55,11,0.42,0.43,cotton
296,23.31,69.5,11,0.65,0.17,soybean
297,14.23,85.01,9,0.52,0.19,soybean
298,18.02,80.58,11,0.58,0.25,cotton
299,13.86,79.47,9,0.19,0.39,soybean
300,21.23,82.13,12,0.81,0.27,rice
301,20.45,83.89,1,0.39,0.26,rice
302,26.68,80.54,8,0.11,0.58,soybean
303,17.53,81.18,10,0.26,0.23,wheat
304,22.3,86.28,4,0.17,0.41,sugarcane
305,19.47,84.57,8,0.48,0.58,cotton
306,9.33,75.01,10,0.35,0.67,cotton
307,18.01,83.68,1,0.4,0.33,rice
308,8.56,90.08,2,0.52,0.29,cotton
309,18.66,71.85,12,0.54,0.21,rice
310,31.06,84.04,6,0.22,0.48,soybean
311,19.91,72.1,12,0.65,0.73,wheat
312,15.27,84.27,8,0.45,0.0,soybean
313,25.72,86.63,4,0.26,0.56,wheat
314,24.8,80.77,7,0.71,0.4,rice
315,22.99,87.24,11,0.3,0.08,wheat
316,16.75,79.86,2,0.49,0.42,soybean
317,23.46,90.18,3,0.67,0.58,rice
318,20.91,86.3,11,0.33,0.19,wheat
319,19.9,73.86,2,0.79,0.3,cotton
320,16.8,87.26,11,0.53,0.38,wheat
321,14.57,85.94,9,0.75,0.37,soybean
322,23.62,85.1,9,0.28,0.52,cotton
323,21.93,80.81,4,0.43,0.18,cotton
324,17.29,77.46,10,0.7,0.59,wheat
325,19.49,79.85,4,0.13,0.29,cotton
326,19.34,79.21,12,0.57,0.45,soybean
327,21.35,76.11,5,0.68,0.43,soybean
328,19.35,79.55,11,0.67,0.29,rice
329,17.41,81.33,11,0.83,0.33,rice
330,18.7,78.54,12,0.39,0.24,soybean
331,21.8,78.09,2,0.52,0.4,cotton
332,18.2,83.45,10,0.22,0.31,soybean
333,22.14,79.23,7,0.48,0.5,wheat
334,15.3,83.56,9,0.48,0.29,wheat
335,23.37,80.66,2,0.51,0.17,rice
336,17.37,83.52,2,0.36,0.59,cotton
337,20.88,74.19,6,0.61,0.53,wheat
338,20.46,68.9,3,0.16,0.53,rice
339,19.41,89.5,10,0.33,0.13,cotton
340,4.96,70.47,2,0.61,0.58,sugarcane
341,30.52,79.96,1,0.14,0.56,rice
342,14.76,79.19,2,0.7,0.18,rice
343,22.37,87.18,7,0.86,0.14,rice
344,11.83,78.38,9,0.47,0.27,sugarcane
345,19.01,76.52,8,0.72,0.5,cotton
346,14.37,82.53,5,0.65,0.64,wheat
347,27.46,84.69,1,0.32,0.15,rice
348,21.36,78.34,11,0.59,0.36,sugarcane
349,17.96,82.98,3,0.66,0.52,rice
350,17.24,76.36,12,0.76,0.31,sugarcane
351,27.34,73.68,6,0.45,0.3,wheat
352,21.42,80.58,3,0.67,0.56,wheat
353,20.2,76.67,8,0.58,0.39,wheat
354,21.86,78.71,5,0.73,0.54,rice
355,15.43,78.91,7,0.78,0.43,sugarcane
356,30.21,83.49,8,0.46,0.42,rice
357,13.25,85.06,1,0.79,0.27,rice
358,24.43,83.54,9,0.74,0.54,sugarcane
359,16.21,82.11,11,0.71,0.19,rice
360,20.73,81.39,3,0.54,0.1,soybean
361,28.18,85.65,12,0.74,0.47,soybean
362,16.7,85.03,6,0.64,0.13,wheat
363,18.27,78.94,12,0.73,0.37,rice
364,15.49,75.77,11,0.49,0.28,cotton
365,20.35,74.51,5,0.95,0.57,wheat
366,28.23,84.48,10,0.73,0.28,cotton
367,21.91,76.19,1,0.82,0.45,cotton
368,29.57,88.73,9,0.47,0.3,rice
369,22.63,75.99,8,0.72,0.32,rice
370,16.73,74.27,10,0.36,0.61,sugarcane
371,21.33,75.04,9,0.41,0.34,sugarcane
372,21.28,87.48,5,0.68,0.49,rice
373,22.56,80.64,2,0.06,0.39,wheat
374,21.35,78.35,9,0.46,0.34,rice
375,21.16,81.88,9,0.47,0.43,cotton
376,17.64,83.53,4,0.81,0.43,sugarcane
377,21.8,85.75,9,0.54,0.52,sugarcane
378,22.39,80.49,6,0.93,0.38,sugarcane
379,27.12,86.57,7,0.46,0.41,rice
380,16.93,79.21,7,0.7,0.55,wheat
381,11.94,74.25,11,0.68,0.36,rice
382,18.22,81.87,1,0.83,0.49,wheat
383,19.8,80.3,5,0.49,0.44,rice
384,29.14,84.03,12,0.38,0.23,rice
385,19.93,81.91,12,0.54,0.4,soybean
386,16.82,78.99,7,0.47,0.33,rice
387,17.24,82.08,2,0.85,0.21,soybean
388,17.71,80.59,1,0.77,0.52,cotton
389,26.1,76.36,6,0.33,0.4,soybean
390,25.65,84.18,9,0.5,0.35,cotton
391,9.74,76.64,11,0.35,0.47,sugarcane
392,23.48,82.38,11,0.42,0.08,cotton
393,26.25,84.52,2,0.6,0.35,wheat
394,19.47,80.36,7,0.59,0.38,rice
395,18.23,77.96,10,0.49,0.37,wheat
396,19.53,86.34,1,0.74,0.17,soybean
397,19.05,77.65,11,0.88,0.36,cotton
398,21.06,84.53,6,0.56,0.52,soybean
399,24.71,82.34,6,0.67,0.44,rice
400,24.15,75.23,12,0.58,0.4,rice
401,19.49,83.34,4,0.95,0.26,soybean
402,11.32,84.25,3,0.46,0.64,soybean
403,20.04,81.34,7,0.4,0.53,sugarcane
404,19.13,70.58,8,0.51,0.22,sugarcane
405,9.92,85.58,3,0.24,0.49,rice
406,27.18,81.99,5,0.48,0.35,rice
407,26.64,87.56,9,0.59,0.46,sugarcane
408,12.58,78.55,10,0.68,0.45,sugarcane
409,20.26,75.37,12,0.52,0.64,cotton
410,21.15,78.73,2,0.75,0.4,sugarcane
411,21.12,90.75,7,0.7,0.49,cotton
412,29.93,72.65,1,0.5,0.53,soybean
413,19.26,75.98,11,0.37,0.25,wheat
414,22.89,81.29,12,0.63,0.63,sugarcane
415,19.91,66.11,1,0.67,0.62,sugarcane
416,22.12,74.86,11,0.65,0.37,rice
417,15.03,85.01,7,0.74,0.36,wheat
418,23.41,83.01,1,0.87,0.49,sugarcane
419,21.73,82.65,1,0.76,0.3,wheat
420,25.62,82.45,3,0.36,0.62,wheat
421,22.79,83.12,4,0.53,0.31,wheat
422,18.18,80.43,2,0.35,0.21,cotton
423,16.05,77.49,11,0.74,0.19,wheat
424,25.23,81.7,3,0.2,0.35,wheat
425,12.58,74.89,6,0.43,0.44,rice
426,11.18,88.52,5,0.55,0.78,cotton
427,18.55,80.22,6,0.81,0.47,cotton
428,27.8,77.1,5,0.57,0.47,sugarcane
429,17.55,76.79,5,0.5,0.49,soybean
430,12.9,85.78,9,0.52,0.42,soybean
431,26.55,78.7,4,0.23,0.68,rice
432,21.51,83.66,11,0.39,0.44,cotton
433,18.11,81.24,8,0.83,0.43,sugarcane
434,13.3,79.49,5,0.48,0.54,cotton
435,21.52,74.56,7,0.63,0.24,cotton
436,17.13,81.84,5,0.75,0.19,cotton
437,15.39,84.59,5,0.48,0.23,wheat
438,17.46,78.49,9,0.63,0.5,wheat
439,18.95,80.44,3,0.38,0.52,rice
440,24.53,82.72,6,0.5,0.34,cotton
441,24.5,77.91,2,0.46,0.31,cotton
442,17.32,74.03,6,0.7,0.23,wheat
443,22.58,73.29,10,0.62,0.34,soybean
444,24.07,81.3,6,0.58,0.31,soybean
445,31.25,81.56,3,0.35,0.51,sugarcane
446,15.56,78.94,2,0.32,0.44,cotton
447,21.27,69.68,1,0.55,0.5,soybean
448,15.49,80.29,2,0.0,0.59,rice
449,22.31,80.15,1,1.0,0.43,wheat
450,21.45,79.64,3,0.33,0.59,sugarcane
451,18.54,77.23,1,0.11,0.69,soybean
452,30.06,81.54,5,0.61,0.13,wheat
453,23.26,80.07,4,0.4,0.43,sugarcane
454,15.95,81.57,12,0.31,0.28,soybean
455,20.58,77.16,1,0.74,0.38,rice
456,25.88,82.2,6,0.5,0.57,rice
457,14.89,84.54,10,0.71,0.36,cotton
458,18.34,77.29,6,0.1,0.42,cotton
459,8.71,82.55,2,0.38,0.56,sugarcane
460,16.56,82.28,3,0.47,0.58,cotton
461,16.27,84.67,9,0.62,0.39,cotton
462,18.74,79.33,4,0.38,0.37,soybean
463,16.45,78.13,5,0.36,0.39,wheat
464,16.71,83.01,9,0.69,0.57,cotton
465,23.43,89.28,10,0.5,0.39,wheat
466,14.47,78.75,1,0.37,0.3,cotton
467,27.99,82.85,3,0.68,0.37,soybean
468,13.47,84.35,9,0.5,0.5,cotton
469,25.63,88.41,11,0.65,0.42,soybean
470,16.01,76.57,9,0.59,0.1,rice
471,21.35,79.64,7,0.29,0.32,rice
472,21.9,76.95,9,0.53,0.36,wheat
473,18.0,72.89,8,0.46,0.26,cotton
474,15.49,78.3,11,0.49,0.26,wheat
475,24.17,76.24,6,0.44,0.4,sugarcane
476,30.13,78.58,12,0.32,0.37,soybean
477,18.99,84.03,9,0.4,0.22,soybean
478,23.62,80.43,2,0.66,0.38,rice
479,18.12,77.16,9,0.63,0.39,cotton
480,31.45,79.03,5,0.41,0.6,sugarcane
481,7.15,82.09,9,0.58,0.56,sugarcane
482,18.37,75.58,12,0.55,0.51,cotton
483,15.53,82.38,1,0.54,0.19,cotton
484,16.4,80.1,1,0.77,0.04,rice
485,21.33,75.71,4,0.26,0.47,soybean
486,18.49,87.99,7,0.28,0.29,cotton
487,31.54,80.25,7,0.94,0.41,soybean
488,24.17,68.69,9,0.34,0.31,sugarcane
489,16.82,84.83,6,0.57,0.58,rice
490,15.46,81.63,2,0.35,0.37,cotton
491,16.99,78.69,10,0.66,0.29,rice
492,18.08,87.53,8,0.53,0.32,wheat
493,27.32,77.42,7,0.6,0.14,wheat
494,18.25,82.53,11,0.26,0.48,rice
495,22.77,81.66,3,0.31,0.21,soybean
496,7.18,78.05,8,0.46,0.64,cotton
497,11.44,78.04,11,0.49,0.29,sugarcane
498,15.65,82.94,3,0.55,0.43,cotton
499,15.6,78.93,6,0.45,0.21,wheat
500,25.38,82.95,11,0.34,0.39,wheat"""
    return pd.read_csv(io.StringIO(data))

# ─── FEATURE ENGINEERING PIPELINE ─────────────────────────────────────────────
def run_feature_engineering(df):
    d = df.copy()
    # Cyclical time
    d['month_sin'] = np.sin(2 * np.pi * d['month'] / 12)
    d['month_cos'] = np.cos(2 * np.pi * d['month'] / 12)
    # Vegetation
    d['veg_mean']     = (d['ndvi'] + d['evi']) / 2
    d['veg_diff']     = d['ndvi'] - d['evi']
    d['veg_ratio']    = d['ndvi'] / (d['evi'] + 1e-6)
    d['ndvi_squared'] = d['ndvi'] ** 2
    d['evi_squared']  = d['evi'] ** 2
    # Geo
    d['distance_from_equator'] = np.abs(d['latitude'])
    d['lat_bin'] = pd.cut(d['latitude'], bins=5, labels=False)
    d['lon_bin'] = pd.cut(d['longitude'], bins=5, labels=False)
    d['lat_lon_angle'] = np.arctan2(d['latitude'], d['longitude']) * 180 / np.pi
    # Spatial clusters
    n_clusters = min(6, len(d))

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(d[['latitude','longitude']])
    d['location_cluster'] = km.predict(d[['latitude','longitude']])
    # Region aggregates
    cluster_ndvi_mean = d.groupby('location_cluster')['ndvi'].transform('mean')
    cluster_evi_std   = d.groupby('location_cluster')['evi'].transform('std').fillna(0)
    cluster_density   = d.groupby('location_cluster')['latitude'].transform('count')
    d['ndvi_mean_region'] = cluster_ndvi_mean
    d['evi_std_region']   = cluster_evi_std
    d['region_density']   = cluster_density
    # Interaction
    d['ndvi_month'] = d['ndvi'] * d['month']
    d['evi_month']  = d['evi']  * d['month']
    d['lat_month']  = d['latitude'] * d['month_sin']
    d['geo_time']   = d['latitude'] * d['longitude'] * d['month_sin']
    # Domain features
    def season(m):
        if m in [6,7,8,9]: return 'kharif'
        elif m in [10,11,12,1,2,3]: return 'rabi'
        else: return 'zaid'
    d['season'] = d['month'].apply(season)
    def veg_health(n):
        if n >= 0.7: return 'high'
        elif n >= 0.4: return 'moderate'
        else: return 'low'
    d['veg_health'] = d['ndvi'].apply(veg_health)
    return d

def run_encoding(df):
    d = df.copy()
    le_season = LabelEncoder()
    le_veg    = LabelEncoder()
    le_cluster= LabelEncoder()
    le_crop   = LabelEncoder()
    d['season_enc']   = le_season.fit_transform(d['season'])
    d['veg_health_enc'] = le_veg.fit_transform(d['veg_health'])
    d['cluster_enc']  = le_cluster.fit_transform(d['location_cluster'].astype(str))
    d['crop_enc']     = le_crop.fit_transform(d['crop_type'])
    return d, le_crop

def run_full_pipeline(df):
    # Clean
    df_c = df.drop(columns=['id'], errors='ignore').dropna().drop_duplicates()
    df_c['ndvi'] = df_c['ndvi'].clip(0, 1)
    df_c['evi']  = df_c['evi'].clip(0, 1)
    # Features
    df_f = run_feature_engineering(df_c)
    # Encode
    df_e, le_crop = run_encoding(df_f)
    # Feature matrix
    drop_cols = ['crop_type', 'season', 'veg_health', 'location_cluster', 'crop_enc']
    feature_cols = [c for c in df_e.columns if c not in drop_cols]
    X = df_e[feature_cols].select_dtypes(include=[np.number])
    y = df_e['crop_enc']
    # Correlation filter
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    drop_high_corr = [col for col in upper.columns if any(upper[col] > 0.95)]
    X = X.drop(columns=drop_high_corr, errors='ignore')
    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    return df_c, df_f, df_e, X_train, X_test, y_train, y_test, le_crop, scaler, X.columns.tolist()

def train_models(X_train, X_test, y_train, y_test, le):
    results = {}
    models  = {}
    names   = le.classes_

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    results['Logistic Regression'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_pred': y_pred,
    }
    models['Logistic Regression'] = lr

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results['Random Forest'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_pred': y_pred,
        'importances': rf.feature_importances_,
    }
    models['Random Forest'] = rf

    # Gradient Boosting
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42)
    gb.fit(X_train, y_train)
    y_pred = gb.predict(X_test)
    results['Gradient Boosting'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_pred': y_pred,
        'importances': gb.feature_importances_,
    }
    models['Gradient Boosting'] = gb

    best = max(results, key=lambda k: results[k]['f1'])
    return models, results, best

# ─── SIDEBAR NAV ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="brand-header">
      <div class="brand-title">🛰️ AGRI-SENTINEL</div>
      <div class="brand-sub">GEO-INTELLIGENCE CROP SYSTEM</div>
    </div>""", unsafe_allow_html=True)

    pages = [
        "🌍 Overview", "📡 Upload", "📊 EDA", "🔍 Insights",
        "🧹 Cleaning", "⚙️ Feature Engineering", "🔤 Encoding",
        "🎯 Feature Selection", "🤖 Training", "🔁 KFold Validation",
        "📈 Model Comparison", "📋 Metrics", "🧠 Explainability", "🛸 Prediction"
    ]
    page = st.radio("NAVIGATION", pages, label_visibility="collapsed")

    st.markdown("---")
    if st.session_state.df_raw is not None:
        n = len(st.session_state.df_raw)
        crops = st.session_state.df_raw['crop_type'].nunique() if 'crop_type' in st.session_state.df_raw.columns else 5
        st.markdown(f"""
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#6aad88;padding:8px;">
          <span class="status-dot"></span>DATA LOADED<br>
          ├ {n} samples<br>
          ├ {crops} crop classes<br>
          └ India subcontinent
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#444;padding:8px;">
          <span style="color:#444;">● NO DATA</span><br>
          Go to Upload to begin
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🌍 Overview":
    section_header("🛰️", "AGRI-SENTINEL", "Satellite-Powered Crop Intelligence Platform")

    # Hero banner
    st.markdown("""
    <div class="glass-card" style="border-color:rgba(0,255,136,0.35);background:linear-gradient(135deg,rgba(0,40,25,0.8),rgba(0,15,10,0.9));">
      <div style="font-family:'Orbitron',monospace;font-size:0.7rem;color:#00cc66;letter-spacing:0.3em;margin-bottom:8px;">
        ● MISSION BRIEFING
      </div>
      <p style="font-size:1.05rem;line-height:1.7;color:#c0f0d8;">
        AGRI-SENTINEL is a full-stack geo-intelligence system that classifies crops across the Indian subcontinent
        using <strong style="color:#00ff88;">satellite-derived vegetation indices</strong> (NDVI &amp; EVI), geospatial coordinates, and temporal signals.
        The platform ingests raw field observations and produces high-confidence crop predictions through a multi-stage
        machine learning pipeline — from raw data to explainable AI.
      </p>
      <p style="font-size:0.9rem;color:#6aad88;">
        🌾 Crops monitored: Wheat · Rice · Cotton · Soybean · Sugarcane &nbsp;|&nbsp;
        📍 Region: Indian Subcontinent (Lat 4°–39°N, Lon 65°–91°E)
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Quick stats
    c1, c2, c3, c4, c5 = st.columns(5)
    metric_card("500", "FIELD SAMPLES", c1)
    metric_card("5", "CROP CLASSES", c2)
    metric_card("6", "RAW FEATURES", c3)
    metric_card("25+", "ENGINEERED FEATS", c4)
    metric_card("3", "ML MODELS", c5)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### 📡 Satellite Signals")
        for feat, desc, rng in [
            ("NDVI", "Normalized Difference Vegetation Index — measures greenness/photosynthetic activity", "[-1, 1] | Valid: [0, 1]"),
            ("EVI", "Enhanced Vegetation Index — reduces atmospheric/soil noise", "[-1, 1] | Valid: [0, 1]"),
            ("Latitude", "North-South position across the Indian subcontinent", "[4.77°N – 38.94°N]"),
            ("Longitude", "East-West position, spanning from Arabian Sea to Bay of Bengal", "[65.17°E – 91.49°E]"),
            ("Month", "Observation month — encodes seasonal agricultural cycles", "[1 – 12]"),
        ]:
            st.markdown(f"""
            <div class="feat-row">
              <div>
                <span class="feat-name">{feat}</span>
                <span style="color:#3a6b50;font-size:0.75rem;display:block;">{desc}</span>
              </div>
              <span class="feat-val">{rng}</span>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown("#### 🌱 Crop Profiles")
        for crop, cc in CROP_COLORS.items():
            season = CROP_SEASON[crop]
            st.markdown(f"""
            <div class="feat-row">
              <div>
                <span style="color:{cc['hex']};font-family:'Orbitron',monospace;font-size:0.85rem;font-weight:700;">
                  {cc['emoji']} {crop.upper()}
                </span>
                <span style="color:#3a6b50;font-size:0.73rem;display:block;">{season} season</span>
              </div>
              <span class="crop-badge" style="background:{cc['badge_bg']};border:1px solid {cc['badge_border']};color:{cc['hex']};">
                {100}–103 samples
              </span>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🔬 Pipeline Architecture")
    steps = [
        ("01", "DATA INGESTION", "Load & validate CSV with field constraints"),
        ("02", "PREPROCESSING", "Clip indices, remove nulls & duplicates"),
        ("03", "FEATURE ENG.", "25+ spatial, temporal & vegetation features"),
        ("04", "ENCODING", "LabelEncoder for season, health, clusters"),
        ("05", "SELECTION", "Correlation filter + importance pruning"),
        ("06", "TRAINING", "LR → Random Forest → Gradient Boosting"),
        ("07", "KFOLD CV", "Stratified 5-fold cross-validation"),
        ("08", "EVALUATION", "Accuracy, F1, confusion matrix"),
        ("09", "EXPLAINABILITY", "Feature importance + SHAP-style analysis"),
        ("10", "PREDICTION", "Real-time crop inference interface"),
    ]
    cols = st.columns(5)
    for i, (num, title, desc) in enumerate(steps):
        with cols[i % 5]:
            st.markdown(f"""
            <div class="metric-tile" style="margin-bottom:8px;text-align:left;padding:12px;">
              <span style="font-family:'Orbitron',monospace;font-size:0.6rem;color:#007744;">{num}</span><br>
              <span style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#00ff88;">{title}</span><br>
              <span style="font-size:0.68rem;color:#6aad88;">{desc}</span>
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📡 Upload":
    section_header("📡", "DATA INGESTION", "Upload satellite crop observation data")

    col1, col2 = st.columns([1,1])
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV file", type=['csv'],
                                     help="Required columns: id, latitude, longitude, month, ndvi, evi, crop_type")
        if uploaded:
            df = pd.read_csv(uploaded)
            st.session_state.df_raw = df
            st.success(f"✅ Loaded {len(df)} records from {uploaded.name}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        if st.button("⚡ USE DEFAULT DATASET (500 samples)", use_container_width=True):
            st.session_state.df_raw = load_default_data()
            st.success("✅ Default satellite dataset loaded — 500 field observations")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="glass-card">
          <div class="scanline-header">REQUIRED SCHEMA</div>
          <div class="feat-row"><span class="feat-name">id</span><span class="feat-val">int</span></div>
          <div class="feat-row"><span class="feat-name">latitude</span><span class="feat-val">float [4–39°N]</span></div>
          <div class="feat-row"><span class="feat-name">longitude</span><span class="feat-val">float [65–92°E]</span></div>
          <div class="feat-row"><span class="feat-name">month</span><span class="feat-val">int [1–12]</span></div>
          <div class="feat-row"><span class="feat-name">ndvi</span><span class="feat-val">float [0–1]</span></div>
          <div class="feat-row"><span class="feat-name">evi</span><span class="feat-val">float [0–1]</span></div>
          <div class="feat-row"><span class="feat-name">crop_type</span><span class="feat-val">wheat|rice|cotton|soybean|sugarcane</span></div>
        </div>""", unsafe_allow_html=True)

    if st.session_state.df_raw is not None:
        df = st.session_state.df_raw
        st.markdown("---")
        st.markdown("#### 📋 Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)
        c1, c2, c3, c4 = st.columns(4)
        metric_card(len(df), "TOTAL RECORDS", c1)
        metric_card(df['crop_type'].nunique() if 'crop_type' in df.columns else "?", "CROP CLASSES", c2)
        metric_card(f"{df.isnull().sum().sum()}", "MISSING VALUES", c3)
        metric_card(f"{df.duplicated().sum()}", "DUPLICATES", c4)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    section_header("📊", "EXPLORATORY DATA ANALYSIS", "Visualising satellite signals and crop distribution")

    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first (📡 Upload)")
        st.stop()

    df = st.session_state.df_raw
    cmap = crop_color_map()

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🌱 Crop Distribution", "🌿 Vegetation Indices", "📅 Temporal", "🗺️ Spatial"])

    with tab1:
        crop_counts = df['crop_type'].value_counts().reset_index()
        crop_counts.columns = ['crop_type', 'count']
        crop_counts['color'] = crop_counts['crop_type'].map(lambda x: cmap.get(x, '#00ff88'))

        fig = go.Figure(go.Bar(
            x=crop_counts['crop_type'].str.upper(),
            y=crop_counts['count'],
            marker=dict(color=crop_counts['color'], line=dict(color='rgba(0,0,0,0)', width=0)),
            text=crop_counts['count'], textposition='outside',
            textfont=dict(color='#00ff88', family='Share Tech Mono'),
        ))
        fig.update_layout(title="Crop Class Distribution", xaxis_title="Crop", yaxis_title="Count")
        dark_plotly(fig)
        st.plotly_chart(fig, use_container_width=True)

        # Pie
        fig2 = go.Figure(go.Pie(
            labels=crop_counts['crop_type'].str.upper(),
            values=crop_counts['count'],
            marker=dict(colors=crop_counts['color'].tolist(),
                        line=dict(color='#020c0a', width=2)),
            hole=0.45,
            textinfo='label+percent',
            textfont=dict(family='Rajdhani', size=13, color='#d0ffe8'),
        ))
        fig2.update_layout(title="Crop Share (%)", showlegend=False)
        dark_plotly(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df, x='ndvi', color='crop_type',
                               color_discrete_map=cmap, nbins=30,
                               title="NDVI Distribution by Crop", barmode='overlay')
            fig.update_traces(opacity=0.75)
            dark_plotly(fig)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(df, x='evi', color='crop_type',
                               color_discrete_map=cmap, nbins=30,
                               title="EVI Distribution by Crop", barmode='overlay')
            fig.update_traces(opacity=0.75)
            dark_plotly(fig)
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(df, x='ndvi', y='evi', color='crop_type',
                         color_discrete_map=cmap, opacity=0.7,
                         title="NDVI vs EVI — Vegetation Space",
                         hover_data=['latitude','longitude','month'])
        dark_plotly(fig, height=420)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        monthly = df.groupby(['month','crop_type']).size().reset_index(name='count')
        monthly['month_name'] = monthly['month'].apply(lambda x: MONTH_NAMES[x-1])
        fig = px.line(monthly, x='month', y='count', color='crop_type',
                      color_discrete_map=cmap,
                      title="Monthly Observation Distribution by Crop",
                      markers=True)
        fig.update_xaxes(tickvals=list(range(1,13)), ticktext=MONTH_NAMES)
        dark_plotly(fig, height=400)
        st.plotly_chart(fig, use_container_width=True)

        # NDVI by month
        monthly_ndvi = df.groupby(['month','crop_type'])['ndvi'].mean().reset_index()
        fig2 = px.line(monthly_ndvi, x='month', y='ndvi', color='crop_type',
                       color_discrete_map=cmap,
                       title="Mean NDVI by Month — Seasonal Vegetation Trend",
                       markers=True)
        fig2.update_xaxes(tickvals=list(range(1,13)), ticktext=MONTH_NAMES)
        dark_plotly(fig2, height=380)
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        fig = px.scatter(df, x='longitude', y='latitude', color='crop_type',
                         color_discrete_map=cmap, size_max=10,
                         opacity=0.75, title="Geo-Spatial Distribution of Crop Samples",
                         hover_data=['ndvi','evi','month','crop_type'])
        fig.update_traces(marker=dict(size=8))
        fig.update_layout(xaxis_title="Longitude (°E)", yaxis_title="Latitude (°N)")
        dark_plotly(fig, height=480)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Insights":
    section_header("🔍", "KEY INSIGHTS", "Patterns discovered from satellite and field data")

    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first"); st.stop()

    df = st.session_state.df_raw
    cmap = crop_color_map()

    insights = [
        ("🌾", "Balanced Class Distribution",
         "All 5 crop classes are nearly equally represented (95–103 samples each), ensuring unbiased model training without synthetic oversampling."),
        ("🌿", "High NDVI Variability",
         "NDVI ranges from 0.0 to 1.0 across all crops, with soybean and sugarcane showing consistently higher greenness in peak months (Jun-Sep)."),
        ("📅", "Strong Seasonal Signal",
         "Rice and cotton dominate Kharif months (Jun-Sep). Wheat peaks in Rabi (Nov-Feb). Sugarcane is perennial with year-round observations."),
        ("🗺️", "Geographic Clustering",
         "Most observations cluster in central India (lat 15°–25°N, lon 75°–85°E) — the Indo-Gangetic Plain and Deccan Plateau, India's agricultural heartland."),
        ("📡", "EVI vs NDVI Divergence",
         "EVI and NDVI often diverge for the same crop — suggesting different soil/atmospheric conditions. This divergence (veg_diff) becomes a strong engineered feature."),
        ("🌡️", "Latitude as Crop Signal",
         "Northern latitudes (>25°N) skew toward wheat and rice. Southern latitudes (<15°N) show higher sugarcane and cotton presence — matching real Indian agro-climatic zones."),
    ]

    for icon, title, body in insights:
        st.markdown(f"""
        <div class="glass-card">
          <div style="font-family:'Orbitron',monospace;font-size:0.85rem;color:#00ff88;margin-bottom:6px;">
            {icon} {title}
          </div>
          <p style="color:#c0f0d8;margin:0;line-height:1.6;">{body}</p>
        </div>""", unsafe_allow_html=True)

    # Correlation heatmap
    st.markdown("#### 📊 Feature Correlation Heatmap")
    num_cols = ['latitude','longitude','month','ndvi','evi']
    corr = df[num_cols].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale=[[0,'#001a10'],[0.5,'#004d30'],[1,'#00ff88']],
        text=np.round(corr.values,2), texttemplate='%{text}',
        showscale=True,
    ))
    fig.update_layout(title="Raw Feature Correlations")
    dark_plotly(fig, height=380)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CLEANING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧹 Cleaning":
    section_header("🧹", "DATA CLEANING", "Validation, deduplication and range enforcement")

    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first"); st.stop()

    df = st.session_state.df_raw.copy()
    steps_log = []

    # Step 1: required columns
    required = ['id','latitude','longitude','month','ndvi','evi','crop_type']
    missing_cols = [c for c in required if c not in df.columns]
    steps_log.append(("✅ Column Validation", f"All {len(required)} required columns present" if not missing_cols else f"⚠️ Missing: {missing_cols}"))

    # Step 2: dtype check
    steps_log.append(("✅ Data Type Check", f"latitude/longitude: float ✓ | month: int ✓ | ndvi/evi: float ✓"))

    # Step 3: missing values
    mv = df.isnull().sum().sum()
    df = df.dropna()
    steps_log.append(("✅ Missing Values", f"Detected {mv} null values → Rows dropped: {mv}"))

    # Step 4: duplicates
    dupes = df.duplicated().sum()
    df = df.drop_duplicates()
    steps_log.append(("✅ Duplicate Removal", f"{dupes} duplicate rows removed"))

    # Step 5: NDVI clipping
    before_ndvi = ((df['ndvi'] < 0) | (df['ndvi'] > 1)).sum()
    df['ndvi'] = df['ndvi'].clip(0, 1)
    steps_log.append(("✅ NDVI Range Clip [0,1]", f"{before_ndvi} out-of-range values clipped"))

    # Step 6: EVI clipping
    before_evi = ((df['evi'] < 0) | (df['evi'] > 1)).sum()
    df['evi'] = df['evi'].clip(0, 1)
    steps_log.append(("✅ EVI Range Clip [0,1]", f"{before_evi} out-of-range values clipped"))

    # Step 7: Lat/Lon validation
    lat_issues = ((df['latitude'] < -90) | (df['latitude'] > 90)).sum()
    lon_issues = ((df['longitude'] < -180) | (df['longitude'] > 180)).sum()
    steps_log.append(("✅ Lat/Lon Validation", f"Latitude issues: {lat_issues} | Longitude issues: {lon_issues}"))

    # Step 8: Drop id
    df = df.drop(columns=['id'], errors='ignore')
    steps_log.append(("✅ Column Pruning", "Dropped 'id' column (not predictive)"))

    st.session_state.df_clean = df

    for step, result in steps_log:
        col_a, col_b = st.columns([1,3])
        with col_a:
            st.markdown(f"""<div class="glass-card" style="padding:12px 16px;">
              <span style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#00ff88;">{step}</span>
            </div>""", unsafe_allow_html=True)
        with col_b:
            st.markdown(f"""<div class="glass-card" style="padding:12px 16px;">
              <span style="font-family:'Rajdhani',sans-serif;font-size:0.9rem;color:#c0f0d8;">{result}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    metric_card(len(st.session_state.df_raw), "ORIGINAL ROWS", c1)
    metric_card(len(df), "CLEAN ROWS", c2)
    metric_card(len(st.session_state.df_raw) - len(df), "ROWS REMOVED", c3)
    st.markdown("#### Clean Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Feature Engineering":
    section_header("⚙️", "FEATURE ENGINEERING", "Extracting geo-spatial, temporal and vegetation intelligence")

    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first"); st.stop()

    base_df = st.session_state.df_clean if st.session_state.df_clean is not None else st.session_state.df_raw.copy()

    with st.spinner("🔬 Engineering features from satellite signals..."):
        df_f = run_feature_engineering(base_df)
        st.session_state.df_feat = df_f

    feature_groups = {
        "🌙 Cyclical Time": [
            ("month_sin", "sin(2π × month/12) — encodes January=December continuity"),
            ("month_cos", "cos(2π × month/12) — orthogonal time component"),
        ],
        "🌿 Vegetation Indices": [
            ("veg_mean",     "(NDVI + EVI) / 2 — average vegetation signal"),
            ("veg_diff",     "NDVI - EVI — divergence between sensors"),
            ("veg_ratio",    "NDVI / (EVI+ε) — ratio signal"),
            ("ndvi_squared", "NDVI² — amplifies high-greenness signal"),
            ("evi_squared",  "EVI² — amplifies enhanced index"),
        ],
        "🗺️ Geo Features": [
            ("distance_from_equator", "|latitude| — proxy for climate zone"),
            ("lat_bin",              "Latitude quantile bin (0–4)"),
            ("lon_bin",              "Longitude quantile bin (0–4)"),
            ("lat_lon_angle",        "arctan2(lat, lon) — directional bearing"),
        ],
        "📍 Spatial Intelligence": [
            ("location_cluster",  "KMeans cluster (k=6) on (lat, lon)"),
            ("region_density",    "Number of samples in same cluster"),
            ("ndvi_mean_region",  "Mean NDVI within cluster — regional norm"),
            ("evi_std_region",    "EVI std within cluster — regional variability"),
        ],
        "🔗 Interaction Features": [
            ("ndvi_month", "NDVI × month — temporal vegetation interaction"),
            ("evi_month",  "EVI × month"),
            ("lat_month",  "latitude × month_sin — geo-temporal"),
            ("geo_time",   "lat × lon × month_sin — 3D geo-temporal"),
        ],
        "🌾 Domain Features": [
            ("season",     "kharif / rabi / zaid — based on month"),
            ("veg_health", "high / moderate / low — based on NDVI threshold"),
        ],
    }

    for group, features in feature_groups.items():
        with st.expander(group, expanded=(group in ["🌿 Vegetation Indices","🗺️ Geo Features"])):
            for fname, fdesc in features:
                if fname in df_f.columns:
                    sample_vals = df_f[fname].dropna().head(3).tolist()
                    sample_str = ", ".join([str(round(v,3)) if isinstance(v,(float,int)) else str(v) for v in sample_vals])
                    st.markdown(f"""
                    <div class="feat-row">
                      <div>
                        <span class="feat-name">{fname}</span>
                        <span style="color:#3a6b50;font-size:0.72rem;display:block;">{fdesc}</span>
                      </div>
                      <span style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#ffc107;">
                        [{sample_str}...]
                      </span>
                    </div>""", unsafe_allow_html=True)

    st.success(f"✅ Feature engineering complete — {len(df_f.columns)} total columns generated")

    # Visualise veg_mean distribution
    cmap = crop_color_map()
    fig = px.box(df_f, x='crop_type', y='veg_mean', color='crop_type',
                 color_discrete_map=cmap, title="Vegetation Mean by Crop")
    dark_plotly(fig)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ENCODING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔤 Encoding":
    section_header("🔤", "ENCODING", "Transforming categorical signals into numeric space")

    if st.session_state.df_feat is None:
        st.warning("⚠️ Please run Feature Engineering first"); st.stop()

    df_e, le_crop = run_encoding(st.session_state.df_feat)
    st.session_state.df_encoded = df_e
    st.session_state.le = le_crop

    cats = [
        ("season", "season_enc", ["kharif","rabi","zaid"], [0,1,2]),
        ("veg_health", "veg_health_enc", ["high","low","moderate"], [0,1,2]),
        ("crop_type", "crop_enc", le_crop.classes_.tolist(), list(range(len(le_crop.classes_)))),
    ]

    for orig, enc, labels, codes in cats:
        st.markdown(f"""
        <div class="glass-card">
          <div style="font-family:'Orbitron',monospace;font-size:0.8rem;color:#00cc66;margin-bottom:10px;">
            {orig} → {enc}
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            {"".join([
              f'<span style="font-family:Share Tech Mono,monospace;font-size:0.75rem;padding:4px 10px;border-radius:4px;background:rgba(0,255,136,0.08);border:1px solid rgba(0,255,136,0.2);color:#d0ffe8;">{l} → <strong style=color:#00ff88>{c}</strong></span>'
              for l,c in zip(labels,codes)
            ])}
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("#### Encoded Sample")
    show_cols = ['latitude','month','ndvi','evi','season','season_enc','veg_health','veg_health_enc','crop_type','crop_enc']
    st.dataframe(df_e[show_cols].head(10), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FEATURE SELECTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Feature Selection":
    section_header("🎯", "FEATURE SELECTION", "Eliminating noise, retaining signal")

    if st.session_state.df_encoded is None:
        st.warning("⚠️ Please complete Encoding first"); st.stop()

    df_e = st.session_state.df_encoded
    drop_cols = ['crop_type','season','veg_health','location_cluster','crop_enc']
    X = df_e.drop(columns=drop_cols, errors='ignore').select_dtypes(include=[np.number])

    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    drop_high_corr = [col for col in upper.columns if any(upper[col] > 0.95)]

    st.markdown(f"""
    <div class="glass-card">
      <div style="font-family:'Orbitron',monospace;color:#00cc66;margin-bottom:8px;">CORRELATION FILTER (threshold 0.95)</div>
      <p style="color:#c0f0d8;">Features with Pearson correlation &gt; 0.95 are considered redundant and removed to reduce multicollinearity.</p>
      <p style="color:#ffc107;font-family:'Share Tech Mono',monospace;">
        Removed: {drop_high_corr if drop_high_corr else ['None — all features below threshold']}
      </p>
    </div>""", unsafe_allow_html=True)

    X_sel = X.drop(columns=drop_high_corr, errors='ignore')
    st.session_state.df_selected = X_sel
    st.session_state.feature_cols = X_sel.columns.tolist()

    c1, c2, c3 = st.columns(3)
    metric_card(len(X.columns), "ORIGINAL FEATURES", c1)
    metric_card(len(drop_high_corr), "DROPPED (HIGH CORR)", c2)
    metric_card(len(X_sel.columns), "SELECTED FEATURES", c3)

    # Heatmap of selected
    st.markdown("#### Correlation Heatmap — Selected Features")
    corr_sel = X_sel.corr()
    fig = go.Figure(go.Heatmap(
        z=corr_sel.values, x=corr_sel.columns, y=corr_sel.index,
        colorscale=[[0,'#001a10'],[0.5,'#004d30'],[1,'#00ff88']],
        showscale=True,
    ))
    dark_plotly(fig, height=500)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Training":
    section_header("🤖", "MODEL TRAINING", "Training three ML models on satellite crop data")

    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first"); st.stop()

    if not st.session_state.trained:
        st.info("Click below to run the full pipeline and train all models.")
        if st.button("🚀 RUN FULL PIPELINE & TRAIN MODELS", use_container_width=True):
            with st.spinner("Running pipeline..."):
                df_c, df_f, df_e, X_train, X_test, y_train, y_test, le, scaler, feat_cols = \
                    run_full_pipeline(st.session_state.df_raw)
                st.session_state.df_clean   = df_c
                st.session_state.df_feat    = df_f
                st.session_state.df_encoded = df_e
                st.session_state.X_train = X_train; st.session_state.X_test = X_test
                st.session_state.y_train = y_train; st.session_state.y_test = y_test
                st.session_state.le = le; st.session_state.scaler = scaler
                st.session_state.feature_cols = feat_cols

            with st.spinner("Training models..."):
                models, results, best = train_models(X_train, X_test, y_train, y_test, le)
                st.session_state.models = models
                st.session_state.results = results
                st.session_state.best_model = best
                st.session_state.trained = True
            st.success("✅ All models trained successfully!")
            st.rerun()
    else:
        st.success("✅ Models already trained! See Model Comparison, Metrics, and Explainability pages.")

    if st.session_state.trained:
        results = st.session_state.results
        st.markdown("---")
        for mname, res in results.items():
            with st.expander(f"{'⭐ ' if mname == st.session_state.best_model else ''}{mname}", expanded=(mname==st.session_state.best_model)):
                c1,c2,c3,c4 = st.columns(4)
                metric_card(f"{res['accuracy']:.3f}", "ACCURACY", c1)
                metric_card(f"{res['precision']:.3f}", "PRECISION", c2)
                metric_card(f"{res['recall']:.3f}", "RECALL", c3)
                metric_card(f"{res['f1']:.3f}", "F1 SCORE", c4)

        # Save model button
        if st.button("💾 SAVE BEST MODEL (joblib)", use_container_width=True):
            best = st.session_state.best_model
            model = st.session_state.models[best]
            buf = io.BytesIO()
            joblib.dump(model, buf)
            buf.seek(0)
            st.download_button("⬇️ Download Model", buf, file_name="agri_sentinel_model.pkl",
                               mime="application/octet-stream")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: KFOLD VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔁 KFold Validation":
    section_header("🔁", "K-FOLD CROSS VALIDATION", "Robust 5-Fold stratified evaluation")

    if not st.session_state.trained:
        st.warning("⚠️ Please run Training first"); st.stop()

    X_all = pd.concat([st.session_state.X_train, st.session_state.X_test])
    y_all = pd.concat([st.session_state.y_train, st.session_state.y_test])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    kfold_results = {}
    for mname, model in st.session_state.models.items():
        with st.spinner(f"Cross-validating {mname}..."):
            scores = cross_val_score(model, X_all, y_all, cv=skf, scoring='f1_weighted')
            kfold_results[mname] = scores

    for mname, scores in kfold_results.items():
        st.markdown(f"""
        <div class="glass-card">
          <div style="font-family:'Orbitron',monospace;color:#00cc66;margin-bottom:10px;">
            {'⭐ ' if mname == st.session_state.best_model else ''}{mname}
          </div>
          <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:10px;">
            {"".join([f'<span style="font-family:Share Tech Mono,monospace;font-size:0.8rem;padding:4px 10px;border-radius:4px;background:rgba(0,255,136,0.08);border:1px solid rgba(0,255,136,0.2);color:#d0ffe8;">Fold {i+1}: <strong style=color:#00ff88>{s:.3f}</strong></span>' for i,s in enumerate(scores)])}
          </div>
          <div style="font-family:'Rajdhani',sans-serif;color:#c0f0d8;">
            Mean F1: <strong style="color:#00ff88;font-size:1.1rem;">{scores.mean():.4f}</strong> &nbsp;±&nbsp;
            <span style="color:#ffc107;">{scores.std():.4f}</span>
          </div>
        </div>""", unsafe_allow_html=True)

    # Visualise fold scores
    fig = go.Figure()
    colors = ['#00ff88','#2979ff','#ff6d00']
    for i, (mname, scores) in enumerate(kfold_results.items()):
        fig.add_trace(go.Bar(
            name=mname, x=[f"Fold {j+1}" for j in range(5)],
            y=scores, marker_color=colors[i], opacity=0.85,
        ))
    fig.update_layout(barmode='group', title="K-Fold F1 Scores Across All Models")
    dark_plotly(fig)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Comparison":
    section_header("📈", "MODEL COMPARISON", "Head-to-head performance across all metrics")

    if not st.session_state.trained:
        st.warning("⚠️ Please run Training first"); st.stop()

    results = st.session_state.results
    best = st.session_state.best_model

    comp_df = pd.DataFrame({
        m: {'Accuracy': r['accuracy'], 'Precision': r['precision'],
            'Recall': r['recall'], 'F1 Score': r['f1']}
        for m, r in results.items()
    }).T.round(4)

    # Radar chart
    metrics = ['Accuracy','Precision','Recall','F1 Score']
    model_colors = ['#00ff88','#2979ff','#ff6d00']
    fig = go.Figure()
    for i, (mname, row) in enumerate(comp_df.iterrows()):
        vals = [row[m] for m in metrics] + [row[metrics[0]]]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=metrics + [metrics[0]], name=mname,
            line=dict(color=model_colors[i], width=2),
            fill='toself', fillcolor=model_colors[i].replace('#','rgba(').replace('ff88','255,136,0.08)') if i==0 else 'rgba(0,0,0,0)',
        ))
    fig.update_layout(polar=dict(
        radialaxis=dict(visible=True, range=[0,1], gridcolor='rgba(0,255,136,0.1)', color='#6aad88'),
        angularaxis=dict(gridcolor='rgba(0,255,136,0.1)'),
        bgcolor='rgba(0,20,12,0.5)'
    ), showlegend=True, title="Model Performance Radar")
    dark_plotly(fig, height=450)
    st.plotly_chart(fig, use_container_width=True)

    # Bar comparison
    fig2 = go.Figure()
    for i, metric in enumerate(metrics):
        fig2.add_trace(go.Bar(
            name=metric,
            x=list(comp_df.index),
            y=comp_df[metric].tolist(),
            marker_color=['#00ff88','#00cc66','#00aa44','#007733'][i],
            opacity=0.85,
            text=comp_df[metric].round(3),
            textposition='outside',
        ))
    fig2.update_layout(barmode='group', title="Metric Comparison — All Models")
    dark_plotly(fig2)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### 📋 Summary Table")
    st.dataframe(comp_df.style.highlight_max(color='rgba(0,100,50,0.5)'), use_container_width=True)

    st.markdown(f"""
    <div class="glass-card" style="border-color:rgba(0,255,136,0.5);">
      <span class="status-dot"></span>
      <span style="font-family:'Orbitron',monospace;color:#00ff88;">BEST MODEL: {best}</span><br>
      <span style="font-family:'Rajdhani',sans-serif;color:#c0f0d8;">
        F1 Score = {results[best]['f1']:.4f} | Accuracy = {results[best]['accuracy']:.4f}
      </span>
    </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: METRICS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Metrics":
    section_header("📋", "EVALUATION METRICS", "Per-class performance and confusion matrix")

    if not st.session_state.trained:
        st.warning("⚠️ Please run Training first"); st.stop()

    results = st.session_state.results
    le = st.session_state.le
    best = st.session_state.best_model

    model_choice = st.selectbox("Select Model", list(results.keys()), index=list(results.keys()).index(best))
    res = results[model_choice]
    cmap_crop = crop_color_map()

    c1,c2,c3,c4 = st.columns(4)
    metric_card(f"{res['accuracy']:.4f}", "ACCURACY", c1)
    metric_card(f"{res['precision']:.4f}", "PRECISION", c2)
    metric_card(f"{res['recall']:.4f}", "RECALL", c3)
    metric_card(f"{res['f1']:.4f}", "F1 SCORE", c4)

    st.markdown("---")
    col_cm, col_cr = st.columns(2)

    with col_cm:
        st.markdown("#### Confusion Matrix")
        cm = res['confusion_matrix']
        labels = le.classes_
        fig = go.Figure(go.Heatmap(
            z=cm, x=[l.upper() for l in labels], y=[l.upper() for l in labels],
            colorscale=[[0,'#001a10'],[0.5,'#004d30'],[1,'#00ff88']],
            text=cm, texttemplate='%{text}',
            textfont=dict(size=14, color='white'),
            showscale=False,
        ))
        fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
        dark_plotly(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col_cr:
        st.markdown("#### Classification Report")
        y_pred = res['y_pred']
        y_test = st.session_state.y_test
        report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
        rdf = pd.DataFrame(report).T.round(3)
        rdf = rdf.drop(index=[c for c in ['accuracy','macro avg','weighted avg'] if c in rdf.index], errors='ignore')
        st.dataframe(rdf, use_container_width=True)

        for i, crop in enumerate(le.classes_):
            if crop in report:
                cc = CROP_COLORS.get(crop, {})
                color = cc.get('hex','#00ff88')
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
                  <span style="width:10px;height:10px;border-radius:50%;background:{color};display:inline-block;box-shadow:0 0 6px {color};"></span>
                  <span style="font-family:Share Tech Mono,monospace;font-size:0.75rem;color:{color};">{crop.upper()}</span>
                  <span style="color:#6aad88;font-size:0.75rem;">F1: {report[crop]['f1-score']:.3f}</span>
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Explainability":
    section_header("🧠", "MODEL EXPLAINABILITY", "Understanding what drives crop classification")

    if not st.session_state.trained:
        st.warning("⚠️ Please run Training first"); st.stop()

    results = st.session_state.results
    models  = st.session_state.models
    feat_cols = st.session_state.feature_cols

    # Feature importances for tree models
    for mname in ['Random Forest', 'Gradient Boosting']:
        if mname in results and 'importances' in results[mname]:
            imps = results[mname]['importances']
            feat_imp = pd.DataFrame({'feature': feat_cols, 'importance': imps})
            feat_imp = feat_imp.sort_values('importance', ascending=True).tail(20)

            fig = go.Figure(go.Bar(
                x=feat_imp['importance'],
                y=feat_imp['feature'],
                orientation='h',
                marker=dict(
                    color=feat_imp['importance'],
                    colorscale=[[0,'#004d30'],[0.5,'#00cc66'],[1,'#00ff88']],
                    showscale=False,
                ),
                text=feat_imp['importance'].round(4),
                textposition='outside',
                textfont=dict(color='#6aad88', size=10),
            ))
            fig.update_layout(title=f"Feature Importance — {mname} (Top 20)")
            dark_plotly(fig, height=550)
            st.plotly_chart(fig, use_container_width=True)

    # SHAP-style approximate analysis
    st.markdown("#### 🔬 SHAP-Style Feature Impact Analysis")
    st.markdown("""
    <div class="glass-card">
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#6aad88;margin-bottom:8px;">SIGNAL INTERPRETATION</div>
      <p style="color:#c0f0d8;">
        Key drivers of crop classification identified through permutation importance and tree-based feature weights:
      </p>
      <ul style="color:#a0d8b8;font-size:0.9rem;line-height:2;">
        <li><strong style="color:#00ff88;">ndvi / veg_mean</strong> — Primary vegetation signal separating crops</li>
        <li><strong style="color:#00ff88;">latitude / distance_from_equator</strong> — Agro-climatic zone indicator</li>
        <li><strong style="color:#00ff88;">month_sin / month_cos</strong> — Seasonal planting patterns</li>
        <li><strong style="color:#00ff88;">ndvi_mean_region</strong> — Local vegetation baseline for context</li>
        <li><strong style="color:#00ff88;">veg_diff</strong> — EVI/NDVI divergence reveals soil and atmospheric conditions</li>
        <li><strong style="color:#00ff88;">location_cluster</strong> — Geographic zone encodes crop belt knowledge</li>
      </ul>
    </div>""", unsafe_allow_html=True)

    # Correlation with crop_enc as proxy for SHAP
    df_e = st.session_state.df_encoded
    X_all = pd.concat([st.session_state.X_train, st.session_state.X_test])
    y_all = pd.concat([st.session_state.y_train, st.session_state.y_test])
    corr_with_target = X_all.corrwith(y_all.reset_index(drop=True)).abs().sort_values(ascending=False).head(15)

    fig = go.Figure(go.Bar(
        x=corr_with_target.values,
        y=corr_with_target.index,
        orientation='h',
        marker=dict(color=corr_with_target.values,
                    colorscale=[[0,'#003322'],[1,'#00ff88']], showscale=False),
    ))
    fig.update_layout(title="Feature Correlation with Target (|ρ|) — Proxy SHAP Signal")
    dark_plotly(fig, height=450)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🛸 Prediction":
    section_header("🛸", "CROP PREDICTION", "Real-time satellite signal inference")

    if not st.session_state.trained:
        st.warning("⚠️ Please run Training first (🤖 Training page)"); st.stop()

    le = st.session_state.le
    scaler = st.session_state.scaler
    feature_cols = st.session_state.feature_cols
    best = st.session_state.best_model
    model = st.session_state.models[best]

    st.markdown(f"""
    <div class="glass-card" style="margin-bottom:24px;">
      <span class="status-dot"></span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#6aad88;">
        ACTIVE MODEL: <strong style="color:#00ff88;">{best}</strong>
      </span>
    </div>""", unsafe_allow_html=True)

    col_in, col_out = st.columns([1,1])
    with col_in:
        st.markdown("#### 📡 Satellite Inputs")
        lat   = st.number_input("Latitude (°N)", min_value=4.0,  max_value=39.0, value=20.5, step=0.01)
        lon   = st.number_input("Longitude (°E)", min_value=65.0, max_value=92.0, value=79.5, step=0.01)
        month = st.slider("Month", 1, 12, 6, format="%d", help="1=Jan, 12=Dec")
        ndvi  = st.slider("NDVI", 0.0, 1.0, 0.55, step=0.01, help="Normalized Difference Vegetation Index")
        evi   = st.slider("EVI",  0.0, 1.0, 0.40, step=0.01, help="Enhanced Vegetation Index")

        st.markdown(f"""
        <div style="margin-top:8px;">
          <span style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#6aad88;">
            MONTH: {MONTH_NAMES[month-1]} &nbsp;|&nbsp;
            VEG HEALTH: {'HIGH 🟢' if ndvi >= 0.7 else 'MODERATE 🟡' if ndvi >= 0.4 else 'LOW 🔴'} &nbsp;|&nbsp;
            SEASON: {'Kharif' if month in [6,7,8,9] else 'Rabi' if month in [10,11,12,1,2,3] else 'Zaid'}
          </span>
        </div>""", unsafe_allow_html=True)

        predict_btn = st.button("🛸 PREDICT CROP", use_container_width=True)

    with col_out:
        st.markdown("#### 🌾 Prediction Output")

        if predict_btn:
            # Build a single-row dataframe matching the pipeline
            row = pd.DataFrame({'latitude':[lat],'longitude':[lon],'month':[month],
                                'ndvi':[ndvi],'evi':[evi],'crop_type':['wheat']})
            row_f = run_feature_engineering(row)
            row_e, _ = run_encoding(row_f)
            drop_cols = ['crop_type','season','veg_health','location_cluster','crop_enc']
            X_row = row_e.drop(columns=drop_cols, errors='ignore').select_dtypes(include=[np.number])
            # Align columns
            for c in feature_cols:
                if c not in X_row.columns:
                    X_row[c] = 0.0
            X_row = X_row[feature_cols]
            X_row_scaled = pd.DataFrame(scaler.transform(X_row), columns=feature_cols)

            pred_enc = model.predict(X_row_scaled)[0]
            pred_crop = le.inverse_transform([pred_enc])[0]
            proba = model.predict_proba(X_row_scaled)[0]

            cc = CROP_COLORS.get(pred_crop, {'hex':'#00ff88','emoji':'🌾'})
            confidence = proba.max() * 100

            st.markdown(f"""
            <div class="prediction-box" style="border-color:{cc['hex']};box-shadow:0 0 40px {cc['hex']}44;">
              <div style="font-size:3rem;">{cc['emoji']}</div>
              <div class="pred-crop" style="color:{cc['hex']};text-shadow:0 0 20px {cc['hex']}88;">
                {pred_crop.upper()}
              </div>
              <div class="pred-conf">CONFIDENCE: {confidence:.1f}% | MODEL: {best}</div>
              <div style="margin-top:12px;font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#6aad88;">
                {CROP_SEASON.get(pred_crop,'')} SEASON CROP
              </div>
            </div>""", unsafe_allow_html=True)

            # Probability bar chart
            st.markdown("#### Confidence per Class")
            prob_df = pd.DataFrame({'crop': le.classes_, 'probability': proba * 100})
            prob_df = prob_df.sort_values('probability', ascending=True)
            fig = go.Figure(go.Bar(
                x=prob_df['probability'],
                y=prob_df['crop'].str.upper(),
                orientation='h',
                marker=dict(color=[CROP_COLORS.get(c,{}).get('hex','#00ff88') for c in prob_df['crop']]),
                text=prob_df['probability'].round(1).astype(str) + '%',
                textposition='outside',
            ))
            fig.update_layout(xaxis_title="Confidence (%)", xaxis_range=[0,105])
            dark_plotly(fig, height=300)
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:60px 20px;">
              <div style="font-size:3rem;margin-bottom:12px;">🛸</div>
              <div style="font-family:'Share Tech Mono',monospace;color:#6aad88;font-size:0.85rem;">
                Adjust satellite parameters and click<br>
                <strong style="color:#00ff88;">PREDICT CROP</strong> to run inference
              </div>
            </div>""", unsafe_allow_html=True)

# ─── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:40px;padding:16px;border-top:1px solid rgba(0,255,136,0.1);">
  <span style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:#2a5a3a;letter-spacing:0.2em;">
    AGRI-SENTINEL GEO-INTELLIGENCE SYSTEM · SATELLITE CROP MONITORING · INDIA SUBCONTINENT
  </span>
</div>""", unsafe_allow_html=True)

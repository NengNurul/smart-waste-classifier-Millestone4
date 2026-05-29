import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
import json
import os
import base64
from io import BytesIO
from datetime import datetime

st.set_page_config(
    page_title="Smart Waste Classifier",
    page_icon="🗑️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    box-sizing: border-box;
}
.stApp {
    background: radial-gradient(ellipse at 70% 30%, #0e2a4a 0%, #071428 55%, #060f20 100%);
    min-height: 100vh;
}
#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding: 1rem !important;
    max-width: 1100px !important;
}
@media (min-width: 768px) {
    .block-container { padding: 2rem !important; }
}

/* ── OUTER CARD ── */
.outer-card {
    background: rgba(8,24,48,0.92);
    border: 1px solid rgba(0,180,255,0.2);
    border-radius: 20px;
    box-shadow: 0 16px 48px rgba(0,0,0,0.6);
    padding: 1.5rem 1.2rem 0 1.2rem;
    margin-bottom: 1rem;
}
@media (min-width: 768px) {
    .outer-card { padding: 2rem 2rem 0 2rem; }
}

/* ── HEADER ── */
.hdr {
    display: flex;
    flex-direction: column;
    gap: 0.8rem;
    margin-bottom: 1.4rem;
}
@media (min-width: 480px) {
    .hdr { flex-direction: row; justify-content: space-between; align-items: center; margin-bottom: 1.8rem; }
}
.hdr-left { display:flex; align-items:center; gap:0.9rem; }
.hdr-icon {
    width: 52px; height: 52px;
    background: rgba(0,180,255,0.12);
    border: 1.5px solid rgba(0,180,255,0.3);
    border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.hdr-title {
    color: #f0f8ff;
    font-size: 1.35rem;
    font-weight: 800;
    line-height: 1.1;
}
@media (min-width: 768px) { .hdr-title { font-size: 1.85rem; } }
.hdr-sub {
    color: rgba(160,200,255,0.5);
    font-size: 0.75rem;
    margin-top: 3px;
}
.badge-aktif {
    background: rgba(0,255,120,0.1);
    border: 1.5px solid rgba(0,255,120,0.35);
    color: #00ff88;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    display: flex; align-items: center; gap: 6px;
    align-self: flex-start;
    white-space: nowrap;
}
@media (min-width: 480px) { .badge-aktif { align-self: center; } }
.badge-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #00ff88;
    box-shadow: 0 0 8px #00ff88;
    display: inline-block;
    animation: pulse-dot 2s infinite;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* ── METRICS GRID ── */
.metrics {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 0.6rem;
    margin-bottom: 1.5rem;
}
@media (min-width: 640px) {
    .metrics { grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
}
.mcard {
    background: rgba(12,32,62,0.8);
    border: 1px solid rgba(0,180,255,0.12);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    display: flex; align-items: center; gap: 0.75rem;
    transition: border-color 0.2s;
}
.mcard:hover { border-color: rgba(0,180,255,0.3); }
.mcard-icon {
    width: 40px; height: 40px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
@media (min-width: 768px) { .mcard-icon { width: 46px; height: 46px; } }
.icon-cyan  { background:rgba(0,210,255,0.15); border:1px solid rgba(0,210,255,0.3); }
.icon-blue  { background:rgba(50,130,255,0.15); border:1px solid rgba(50,130,255,0.3); }
.icon-amber { background:rgba(255,160,0,0.15);  border:1px solid rgba(255,160,0,0.3); }
.icon-green { background:rgba(0,220,100,0.15);  border:1px solid rgba(0,220,100,0.3); }
.mcard-num { color:#f0f8ff; font-size:1rem; font-weight:800; line-height:1; }
@media (min-width: 768px) { .mcard-num { font-size:1.45rem; } }
.mcard-lbl-cyan  { color:#00c8ff; font-size:0.7rem; margin-top:3px; font-weight:500; }
.mcard-lbl-blue  { color:#5599ff; font-size:0.7rem; margin-top:3px; font-weight:500; }
.mcard-lbl-amber { color:#ffaa00; font-size:0.7rem; margin-top:3px; font-weight:500; }
.mcard-lbl-green { color:#00dd77; font-size:0.7rem; margin-top:3px; font-weight:500; }
.hdivider { height:1px; background:rgba(0,180,255,0.1); margin:0 -1.2rem; }
@media (min-width: 768px) { .hdivider { margin: 0 -2rem; } }

/* ── SECTION LABEL ── */
.sec-label {
    display:flex; align-items:center; gap:8px;
    font-size:0.7rem; font-weight:700;
    color:#00c8ff; letter-spacing:1.2px;
    text-transform:uppercase;
    margin-bottom:0.7rem; margin-top:1rem;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] section {
    background: rgba(0,150,255,0.04) !important;
    border: 1.5px dashed rgba(0,180,255,0.35) !important;
    border-radius: 14px !important;
    padding: 1.2rem !important;
    transition: all 0.2s !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: rgba(0,200,255,0.6) !important;
    background: rgba(0,180,255,0.07) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] div span {
    color: rgba(200,230,255,0.8) !important;
    font-size:0.85rem !important; font-weight:600 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] div small {
    color: rgba(140,180,255,0.45) !important;
}
[data-testid="stFileUploader"] section button {
    background: rgba(0,180,255,0.15) !important;
    border: 1px solid rgba(0,200,255,0.4) !important;
    color: #00c8ff !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

/* ── CHIPS ── */
.chips-lbl { color:rgba(140,180,255,0.4); font-size:0.72rem; margin:0.9rem 0 0.45rem; }
.chips { display:flex; flex-wrap:wrap; gap:0.4rem; }
.chip {
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.72rem; font-weight:600;
    display:flex; align-items:center; gap:4px;
}
.chip-g { background:rgba(0,180,80,0.2); border:1px solid rgba(0,220,100,0.3); color:#55eea0; }
.chip-b { background:rgba(0,120,255,0.15); border:1px solid rgba(0,160,255,0.3); color:#66bbff; }

/* ── RESULT CARDS ── */
.res-card-g {
    background: rgba(0,200,100,0.08);
    border: 1px solid rgba(0,220,100,0.22);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    display:flex; align-items:center; gap:1rem;
    margin-bottom:1rem;
}
.res-card-b {
    background: rgba(0,140,255,0.08);
    border: 1px solid rgba(0,180,255,0.22);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    display:flex; align-items:center; gap:1rem;
    margin-bottom:1rem;
}
.res-label-g { color:#00ee77; font-size:1.5rem; font-weight:800; letter-spacing:1px; }
.res-label-b { color:#44aaff; font-size:1.5rem; font-weight:800; letter-spacing:1px; }
.res-conf { font-size:0.85rem; color:rgba(200,230,255,0.7); margin-top:4px; }
.res-conf strong { color:#00ee77; }
.res-conf-b strong { color:#44aaff; }
.res-time { font-size:0.72rem; color:rgba(140,180,255,0.3); margin-top:4px; }

/* ── LOW CONFIDENCE WARNING ── */
.low-conf-warn {
    background: rgba(255,160,0,0.08);
    border: 1px solid rgba(255,160,0,0.25);
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    font-size: 0.78rem;
    color: rgba(255,210,100,0.9);
    margin-bottom: 0.8rem;
    display:flex; gap:0.5rem; align-items:flex-start;
    line-height: 1.5;
}

/* ── PROGRESS ── */
.prog-row { margin-bottom:0.75rem; }
.prog-hdr {
    display:flex; justify-content:space-between; align-items:center;
    font-size:0.8rem; color:rgba(180,220,255,0.7);
    margin-bottom:5px; font-weight:500;
}
.prog-track {
    height:9px; border-radius:5px;
    background:rgba(255,255,255,0.06); overflow:hidden;
}
.prog-g { height:100%; border-radius:5px; background:linear-gradient(90deg,#00c8ff 0%,#00ff88 100%); }
.prog-b { height:100%; border-radius:5px; background:linear-gradient(90deg,#1a3fff 0%,#44aaff 100%); }

/* ── TIP BOX ── */
.tip-box {
    background: rgba(200,140,0,0.07);
    border: 1px solid rgba(220,160,0,0.22);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.8rem;
    color: rgba(255,215,100,0.85);
    margin-top: 0.8rem;
    line-height: 1.5;
    display:flex; gap:0.5rem; align-items:flex-start;
}

/* ── HISTORY CARD ── */
.history-card {
    background: rgba(8,24,48,0.92);
    border: 1px solid rgba(0,180,255,0.2);
    border-radius: 20px;
    box-shadow: 0 16px 48px rgba(0,0,0,0.6);
    padding: 1.4rem 1.2rem;
    margin-top: 1rem;
}
@media (min-width: 768px) { .history-card { padding: 2rem; margin-top: 1.5rem; } }

.history-title {
    color:#f0f8ff; font-size:1.05rem; font-weight:700;
    margin-bottom:0.4rem;
    display:flex; align-items:center; gap:0.5rem;
}
.history-sub { color:rgba(140,180,255,0.4); font-size:0.75rem; margin-bottom:1.2rem; }

/* ── FILTER TABS ── */
.filter-tabs { display:flex; gap:0.4rem; margin-bottom:1rem; flex-wrap:wrap; }
.ftab {
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid rgba(0,180,255,0.2);
    color: rgba(160,200,255,0.6);
    background: transparent;
}
.ftab.active {
    background: rgba(0,180,255,0.15);
    border-color: rgba(0,180,255,0.45);
    color: #00c8ff;
}

/* ── HISTORY ENTRY ── */
.h-entry {
    background: rgba(12,32,62,0.6);
    border: 1px solid rgba(0,180,255,0.1);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.7rem;
    transition: border-color 0.2s;
}
.h-entry:hover { border-color: rgba(0,180,255,0.22); }
.h-entry-row {
    display:flex; gap:0.85rem; align-items:flex-start;
}
.h-thumb {
    width:56px; height:56px; border-radius:10px;
    object-fit:cover; flex-shrink:0;
    border:1px solid rgba(0,180,255,0.15);
}
.h-thumb-placeholder {
    width:56px; height:56px; border-radius:10px; flex-shrink:0;
    background:rgba(0,180,255,0.06);
    border:1px dashed rgba(0,180,255,0.2);
    display:flex; align-items:center; justify-content:center;
    font-size:1.4rem;
}
.h-entry-body { flex:1; min-width:0; }
.h-entry-top {
    display:flex; justify-content:space-between; align-items:flex-start;
    flex-wrap:wrap; gap:0.4rem; margin-bottom:0.4rem;
}
.h-fname {
    color:rgba(200,230,255,0.9); font-size:0.82rem; font-weight:600;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
    max-width: 180px;
}
.h-time { color:rgba(140,180,255,0.4); font-size:0.68rem; margin-top:1px; }
.h-badges { display:flex; align-items:center; gap:0.4rem; flex-shrink:0; }
.tag-org {
    background:rgba(0,200,100,0.15); border:1px solid rgba(0,220,100,0.3);
    color:#00ee77; padding:3px 10px; border-radius:999px;
    font-size:0.72rem; font-weight:700;
}
.tag-anorg {
    background:rgba(0,140,255,0.15); border:1px solid rgba(0,180,255,0.3);
    color:#44aaff; padding:3px 10px; border-radius:999px;
    font-size:0.72rem; font-weight:700;
}
.edited-badge {
    background:rgba(255,160,0,0.12); border:1px solid rgba(255,160,0,0.3);
    color:#ffaa00; padding:2px 7px; border-radius:999px;
    font-size:0.68rem; font-weight:600;
}
.h-conf { color:rgba(160,200,255,0.5); font-size:0.7rem; margin-bottom:0.5rem; }

/* ── HISTORY PROGRESS ── */
.h-prog-wrap { margin-top: 0.4rem; }
.h-prog-labels {
    display:flex; justify-content:space-between;
    font-size:0.68rem; color:rgba(160,200,255,0.4);
    margin-bottom:3px;
}
.h-prog-track { height:6px; border-radius:3px; background:rgba(255,255,255,0.05); overflow:hidden; position:relative; }
.h-prog-g { height:100%; border-radius:3px; background:linear-gradient(90deg,#00c8ff,#00ff88); position:absolute; left:0; top:0; }
.h-prog-b { height:100%; border-radius:3px; background:linear-gradient(90deg,#1a3fff,#44aaff); position:absolute; right:0; top:0; }

/* ── ACTION BUTTONS ── */
.action-row {
    display:flex; justify-content:flex-end; gap:0.4rem; margin-top:0.6rem;
}
div[data-testid="column"] { padding: 0 !important; }
[data-testid="stImage"] img { border-radius:12px; border:1px solid rgba(0,180,255,0.15); }

/* ── FOOTER ── */
.dash-footer {
    padding:0.8rem 0; margin-top:1rem;
    border-top:1px solid rgba(0,180,255,0.08);
    display:flex; justify-content:center; align-items:center;
    gap:0.5rem; font-size:0.72rem;
    color:rgba(140,180,255,0.3); flex-wrap:wrap; text-align:center;
}
.dash-footer a { color:#00aaff; text-decoration:none; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── SVG ICONS ────────────────────────────────────────────────────
SVG = {
    "accuracy":   '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#00c8ff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "auc":        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#5599ff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
    "f1":         '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffaa00" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="18" y="3" width="4" height="18"/><rect x="10" y="8" width="4" height="13"/><rect x="2" y="13" width="4" height="8"/></svg>',
    "arch":       '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#00dd77" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "trash":      '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00c8ff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>',
    "upload_lbl": '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#00c8ff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "chart_lbl":  '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#00c8ff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="18" y="3" width="4" height="18"/><rect x="10" y="8" width="4" height="13"/><rect x="2" y="13" width="4" height="8"/></svg>',
    "leaf":       '<svg width="42" height="42" viewBox="0 0 24 24" fill="none" stroke="#00ee77" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>',
    "recycle":    '<svg width="42" height="42" viewBox="0 0 24 24" fill="none" stroke="#44aaff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 19H4.815a1.83 1.83 0 0 1-1.57-2.756L5.5 13"/><path d="M17 19h2.185a1.83 1.83 0 0 0 1.57-2.756L19 13"/><path d="M12 19v-6"/><path d="M12 13l-3 3"/><path d="M12 13l3 3"/><path d="M4 7l1.5-3h11L18 7"/><path d="M4 7h16"/></svg>',
    "tip":        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#ffaa00" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="9" y1="18" x2="15" y2="18"/><line x1="10" y1="22" x2="14" y2="22"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>',
    "warn":       '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#ffaa00" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "history":    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#00c8ff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "github":     '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="#00aaff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"/></svg>',
}

# ── PATHS ───────────────────────────────────────────────────────
HISTORY_PATH = '/content/drive/MyDrive/ML/models/history.json'
IMAGES_DIR   = '/content/drive/MyDrive/ML/models/history_images'
MODEL_PATH   = '/content/drive/MyDrive/ML/models/best_model.keras'
METRICS_PATH = '/content/drive/MyDrive/ML/models/metrics.json'

os.makedirs(IMAGES_DIR, exist_ok=True)

# ── MIGRASI DATA UNTUK HISTORY LAMA (LENGKAP) ───────────────────
def migrate_history():
    """Update history lama ke format baru dengan semua field yang diperlukan"""
    try:
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, 'r') as f:
                history = json.load(f)
            
            updated = False
            for idx, entry in enumerate(history):
                # Tambahkan id jika tidak ada
                if 'id' not in entry:
                    entry['id'] = int(datetime.now().timestamp() * 1000) + idx
                    updated = True
                
                # Tambahkan label_edited jika tidak ada
                if 'label_edited' not in entry:
                    entry['label_edited'] = entry.get('label', 'organik')
                    updated = True
                
                # Tambahkan is_edited jika tidak ada
                if 'is_edited' not in entry:
                    entry['is_edited'] = False
                    updated = True
                
                # Tambahkan pct_organik dan pct_anorganik jika tidak ada
                if 'pct_organik' not in entry:
                    conf = entry.get('confidence', 50.0)
                    entry['pct_organik'] = conf if entry.get('label', 'organik') == 'organik' else 100 - conf
                    updated = True
                
                if 'pct_anorganik' not in entry:
                    conf = entry.get('confidence', 50.0)
                    entry['pct_anorganik'] = conf if entry.get('label', 'organik') == 'anorganik' else 100 - conf
                    updated = True
                
                # Tambahkan timestamp jika tidak ada
                if 'timestamp' not in entry:
                    entry['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    updated = True
                
                # Tambahkan filename jika tidak ada
                if 'filename' not in entry:
                    entry['filename'] = f"unknown_{entry['id']}.jpg"
                    updated = True
                
                # Tambahkan elapsed_ms jika tidak ada
                if 'elapsed_ms' not in entry:
                    entry['elapsed_ms'] = 500
                    updated = True
                
                # Tambahkan thumb jika tidak ada
                if 'thumb' not in entry:
                    entry['thumb'] = ""
                    updated = True
            
            if updated:
                with open(HISTORY_PATH, 'w') as f:
                    json.dump(history, f, indent=2, ensure_ascii=False)
                print("✅ Data history berhasil dimigrasi ke format baru (dengan ID)")
                return True
    except Exception as e:
        print(f"⚠️ Error migrasi history: {e}")
    return False

# Jalankan migrasi
migrate_history()

# ── HELPERS ─────────────────────────────────────────────────────
def image_to_b64_thumb(img: Image.Image, size=(56, 56)) -> str:
    """Convert PIL image to base64 thumbnail string."""
    thumb = img.copy()
    thumb.thumbnail(size, Image.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, format='JPEG', quality=80)
    return base64.b64encode(buf.getvalue()).decode()

def b64_thumb_html(b64: str) -> str:
    return f'<img class="h-thumb" src="data:image/jpeg;base64,{b64}" />'

def placeholder_thumb(label: str) -> str:
    icon = "🌿" if label == "organik" else "♻️"
    return f'<div class="h-thumb-placeholder">{icon}</div>'

def safe_get(entry, key, default=None):
    """Safe get from dictionary dengan fallback"""
    val = entry.get(key, default)
    return val if val is not None else default

# ── CRUD FUNCTIONS ───────────────────────────────────────────────
def load_history():
    try:
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, 'r') as f:
                return json.load(f)
    except:
        pass
    return []

def save_history(history):
    try:
        with open(HISTORY_PATH, 'w') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        return True
    except:
        return False

def create_entry(filename, label, confidence, pct_org, pct_anorg, elapsed_ms, thumb_b64=None):
    history = load_history()
    entry = {
        "id":           int(datetime.now().timestamp() * 1000),
        "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename":     filename,
        "label":        label,
        "label_edited": label,
        "confidence":   round(confidence * 100, 1),
        "pct_organik":  round(pct_org, 1),
        "pct_anorganik":round(pct_anorg, 1),
        "elapsed_ms":   round(elapsed_ms),
        "is_edited":    False,
        "thumb":        thumb_b64 or "",
    }
    history.insert(0, entry)
    save_history(history)
    return entry

def update_entry_label(entry_id, new_label):
    history = load_history()
    for e in history:
        if e.get("id") == entry_id:
            e["label_edited"] = new_label
            e["is_edited"]    = (new_label != e.get("label", "organik"))
            break
    save_history(history)

def delete_entry(entry_id):
    history = load_history()
    history = [e for e in history if e.get("id") != entry_id]
    save_history(history)

def delete_all_history():
    save_history([])

# ── MODEL ── ─────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_metrics():
    model = tf.keras.models.load_model(MODEL_PATH)
    try:
        with open(METRICS_PATH, 'r') as f:
            metrics = json.load(f)
    except:
        metrics = {"accuracy": 96.34, "auc": 0.9446, "f1": 68.97}
    return model, metrics

def predict(image, model):
    """Improved predict function with proper threshold logic"""
    img = image.resize((224, 224))
    arr = np.array(img) / 255.0
    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    arr = np.expand_dims(arr, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    
    # Direct interpretation without artificial threshold
    if prob >= 0.5:
        label = 'organik'
        confidence = prob
        pct_org = prob * 100
        pct_anorg = (1 - prob) * 100
    else:
        label = 'anorganik'
        confidence = 1 - prob
        pct_org = prob * 100
        pct_anorg = (1 - prob) * 100
    
    return label, confidence, pct_org, pct_anorg

# ── SESSION STATE ────────────────────────────────────────────────
for key, default in [
    ('edit_mode_id', None),
    ('prev_file', None),
    ('hist_filter', 'semua'),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── LOAD MODEL ───────────────────────────────────────────────────
model, metrics = load_model_and_metrics()
acc_str = f'{metrics["accuracy"]:.2f}%'
auc_str = f'{metrics["auc"]:.4f}'
f1_str  = f'{metrics["f1"]:.2f}%'

# ══════════════════════════════════════════════════════════════════
# HEADER + METRICS
# ══════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="outer-card">
  <div class="hdr">
    <div class="hdr-left">
      <div class="hdr-icon">{SVG['trash']}</div>
      <div>
        <div class="hdr-title">Smart Waste Classifier</div>
        <div class="hdr-sub">MobileNetV2 &nbsp;•&nbsp; Transfer Learning &nbsp;•&nbsp; Kelompok 7</div>
      </div>
    </div>
    <div class="badge-aktif"><span class="badge-dot"></span> Model aktif</div>
  </div>
  <div class="metrics">
    <div class="mcard">
      <div class="mcard-icon icon-cyan">{SVG['accuracy']}</div>
      <div><div class="mcard-num">{acc_str}</div><div class="mcard-lbl-cyan">Accuracy</div></div>
    </div>
    <div class="mcard">
      <div class="mcard-icon icon-blue">{SVG['auc']}</div>
      <div><div class="mcard-num">{auc_str}</div><div class="mcard-lbl-blue">AUC-ROC</div></div>
    </div>
    <div class="mcard">
      <div class="mcard-icon icon-amber">{SVG['f1']}</div>
      <div><div class="mcard-num">{f1_str}</div><div class="mcard-lbl-amber">F1-Score</div></div>
    </div>
    <div class="mcard">
      <div class="mcard-icon icon-green">{SVG['arch']}</div>
      <div><div class="mcard-num">MobileNetV2</div><div class="mcard-lbl-green">Arsitektur</div></div>
    </div>
  </div>
  <div class="hdivider"></div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# UPLOAD + HASIL
# ══════════════════════════════════════════════════════════════════
st.markdown(f'<div class="sec-label">{SVG["upload_lbl"]} UPLOAD GAMBAR</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Seret & lepas gambar atau klik Browse",
    type=['jpg', 'jpeg', 'png', 'webp'],
    help="Format: JPG, PNG, WEBP · Maks 200MB"
)

st.markdown('<div class="chips-lbl">Contoh sampah:</div>', unsafe_allow_html=True)
st.markdown("""
<div class="chips">
  <span class="chip chip-g">🌿 Sisa makanan</span>
  <span class="chip chip-g">🍃 Daun</span>
  <span class="chip chip-b">🧴 Plastik</span>
  <span class="chip chip-b">🥫 Kaleng</span>
  <span class="chip chip-b">📦 Kardus</span>
  <span class="chip chip-b">🔋 Baterai</span>
</div>
""", unsafe_allow_html=True)

if uploaded:
    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        image = Image.open(uploaded).convert('RGB')
        st.image(image, use_container_width=True)

    with col2:
        st.markdown(f'<div class="sec-label">{SVG["chart_lbl"]} HASIL KLASIFIKASI</div>', unsafe_allow_html=True)

        if st.session_state.prev_file != uploaded.name:
            with st.spinner("Menganalisis gambar..."):
                t0 = time.time()
                label, confidence, pct_org, pct_anorg = predict(image, model)
                elapsed = time.time() - t0

            thumb_b64 = image_to_b64_thumb(image)

            st.session_state.prev_file    = uploaded.name
            st.session_state.last_label   = label
            st.session_state.last_conf    = confidence
            st.session_state.last_pct_org = pct_org
            st.session_state.last_pct_ano = pct_anorg
            st.session_state.last_elapsed = elapsed

            create_entry(
                filename   = uploaded.name,
                label      = label,
                confidence = confidence,
                pct_org    = pct_org,
                pct_anorg  = pct_anorg,
                elapsed_ms = elapsed * 1000,
                thumb_b64  = thumb_b64,
            )
        else:
            label      = st.session_state.last_label
            confidence = st.session_state.last_conf
            pct_org    = st.session_state.last_pct_org
            pct_anorg  = st.session_state.last_pct_ano
            elapsed    = st.session_state.last_elapsed

        # Low confidence warning
        if confidence < 0.40:
            st.markdown(f"""
            <div class="low-conf-warn">
              {SVG['warn']}
              <div><strong>Kepercayaan rendah ({confidence*100:.1f}%).</strong> Model kurang yakin — coba foto dengan pencahayaan lebih baik atau sudut berbeda.</div>
            </div>""", unsafe_allow_html=True)

        if label == 'organik':
            st.markdown(f"""
            <div class="res-card-g">
              {SVG['leaf']}
              <div>
                <div class="res-label-g">ORGANIK</div>
                <div class="res-conf">Confidence: <strong>{confidence*100:.1f}%</strong></div>
                <div class="res-time">⏱ {elapsed*1000:.0f} ms</div>
              </div>
            </div>""", unsafe_allow_html=True)
            tip = "Sampah organik dapat dikompos. Masukkan ke tempat sampah hijau atau buat pupuk kompos."
        else:
            st.markdown(f"""
            <div class="res-card-b">
              {SVG['recycle']}
              <div>
                <div class="res-label-b">ANORGANIK</div>
                <div class="res-conf res-conf-b">Confidence: <strong>{confidence*100:.1f}%</strong></div>
                <div class="res-time">⏱ {elapsed*1000:.0f} ms</div>
              </div>
            </div>""", unsafe_allow_html=True)
            tip = "Sampah anorganik dapat didaur ulang. Pilah berdasarkan jenis materialnya (plastik, logam, kertas)."

        # Progress bars
        st.markdown(f"""
        <div class="prog-row">
          <div class="prog-hdr"><span>🌿 Organik</span><span>{pct_org:.1f}%</span></div>
          <div class="prog-track"><div class="prog-g" style="width:{pct_org:.1f}%"></div></div>
        </div>
        <div class="prog-row">
          <div class="prog-hdr"><span>♻️ Anorganik</span><span>{pct_anorg:.1f}%</span></div>
          <div class="prog-track"><div class="prog-b" style="width:{pct_anorg:.1f}%"></div></div>
        </div>
        <div class="tip-box">
          {SVG['tip']} <div><strong>Tips:</strong> {tip}</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# RIWAYAT KLASIFIKASI (DENGAN SAFE ACCESS UNTUK SEMUA FIELD)
# ══════════════════════════════════════════════════════════════════
history = load_history()

# Safe access function untuk berbagai field
def get_entry_id(entry):
    return entry.get('id', hash(str(entry)) % 1000000)

def get_label_edited(entry):
    return entry.get('label_edited', entry.get('label', 'organik'))

def get_confidence(entry):
    return entry.get('confidence', 50.0)

def get_pct_organik(entry):
    return entry.get('pct_organik', get_confidence(entry))

def get_pct_anorganik(entry):
    return entry.get('pct_anorganik', 100 - get_confidence(entry))

def get_filename(entry):
    return entry.get('filename', 'unknown')

def get_timestamp(entry):
    return entry.get('timestamp', 'unknown')

def get_elapsed_ms(entry):
    return entry.get('elapsed_ms', 0)

def get_thumb(entry):
    return entry.get('thumb', '')

def get_is_edited(entry):
    return entry.get('is_edited', False)

total = len(history)
n_org = sum(1 for e in history if get_label_edited(e) == 'organik')
n_anorg = total - n_org

st.markdown(f"""
<div class="history-card">
  <div class="history-title">{SVG['history']} &nbsp;Riwayat Klasifikasi</div>
  <div class="history-sub">📋 {total} total &nbsp;•&nbsp; 🌿 {n_org} organik &nbsp;•&nbsp; ♻️ {n_anorg} anorganik</div>
</div>
""", unsafe_allow_html=True)

if not history:
    st.info("Belum ada riwayat. Upload gambar untuk memulai klasifikasi.")
else:
    # Filter + Hapus Semua
    fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1.2, 2])
    with fc1:
        if st.button("🔵 Semua", use_container_width=True,
                     type="primary" if st.session_state.hist_filter == 'semua' else "secondary"):
            st.session_state.hist_filter = 'semua'
            st.rerun()
    with fc2:
        if st.button("🌿 Organik", use_container_width=True,
                     type="primary" if st.session_state.hist_filter == 'organik' else "secondary"):
            st.session_state.hist_filter = 'organik'
            st.rerun()
    with fc3:
        if st.button("♻️ Anorganik", use_container_width=True,
                     type="primary" if st.session_state.hist_filter == 'anorganik' else "secondary"):
            st.session_state.hist_filter = 'anorganik'
            st.rerun()
    with fc4:
        if st.button("🗑️ Hapus Semua", use_container_width=True, type="secondary"):
            delete_all_history()
            st.session_state.hist_filter = 'semua'
            st.success("Semua riwayat dihapus.")
            st.rerun()

    st.markdown("<div style='margin-top:0.6rem'></div>", unsafe_allow_html=True)

    # Apply filter
    filt = st.session_state.hist_filter
    shown = [e for e in history if filt == 'semua' or get_label_edited(e) == filt]

    if not shown:
        st.info(f"Tidak ada riwayat untuk kategori '{filt}'.")
    else:
        for entry in shown:
            entry_id = get_entry_id(entry)
            lbl = get_label_edited(entry)
            edited = get_is_edited(entry)
            conf = get_confidence(entry)
            pct_o = get_pct_organik(entry)
            pct_a = get_pct_anorganik(entry)
            filename = get_filename(entry)
            timestamp = get_timestamp(entry)
            elapsed_ms = get_elapsed_ms(entry)
            thumb_b64 = get_thumb(entry)

            tag = '<span class="tag-org">🌿 ORGANIK</span>' if lbl == "organik" else '<span class="tag-anorg">♻️ ANORGANIK</span>'
            badge = '<span class="edited-badge">✏️ diedit</span>' if edited else ''

            # Thumbnail
            if thumb_b64:
                thumb_html = b64_thumb_html(thumb_b64)
            else:
                thumb_html = placeholder_thumb(lbl)

            # Display entry
            st.markdown(f"""
            <div class="h-entry">
              <div class="h-entry-row">
                {thumb_html}
                <div class="h-entry-body">
                  <div class="h-entry-top">
                    <div>
                      <div class="h-fname">📁 {filename}</div>
                      <div class="h-time">{timestamp} &nbsp;•&nbsp; ⏱ {elapsed_ms} ms</div>
                    </div>
                    <div class="h-badges">{tag}{badge}</div>
                  </div>
                  <div class="h-conf">Confidence: {conf}%</div>
                  <div class="h-prog-wrap">
                    <div class="h-prog-labels">
                      <span>🌿 Organik {pct_o:.1f}%</span>
                      <span>♻️ Anorganik {pct_a:.1f}%</span>
                    </div>
                    <div class="h-prog-track" style="height:6px">
                      <div class="h-prog-g" style="width:{pct_o:.1f}%"></div>
                    </div>
                    <div class="h-prog-track" style="height:6px; margin-top:3px">
                      <div class="h-prog-b" style="width:{pct_a:.1f}%"></div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Edit & Delete buttons
            b1, b2, b3 = st.columns([4, 1, 1])
            with b2:
                if st.button("✏️", key=f"edit_{entry_id}", use_container_width=True, help="Edit label"):
                    st.session_state.edit_mode_id = entry_id
            with b3:
                if st.button("🗑️", key=f"del_{entry_id}", use_container_width=True, help="Hapus entri"):
                    delete_entry(entry_id)
                    st.success("Entri dihapus.")
                    st.rerun()

            if st.session_state.edit_mode_id == entry_id:
                with st.container():
                    current_label = lbl
                    new_label = st.radio(
                        "Koreksi label:",
                        ["organik", "anorganik"],
                        index=0 if current_label == "organik" else 1,
                        horizontal=True,
                        key=f"radio_{entry_id}"
                    )
                    s1, s2 = st.columns(2)
                    with s1:
                        if st.button("✅ Simpan", key=f"save_{entry_id}", use_container_width=True):
                            update_entry_label(entry_id, new_label)
                            st.session_state.edit_mode_id = None
                            st.success("Label diperbarui!")
                            st.rerun()
                    with s2:
                        if st.button("❌ Batal", key=f"cancel_{entry_id}", use_container_width=True):
                            st.session_state.edit_mode_id = None
                            st.rerun()

# ── FOOTER ───────────────────────────────────────────────────────
st.markdown(f"""
<div class="dash-footer">
  Kelompok 7 &nbsp;•&nbsp; Machine Learning &nbsp;•&nbsp; Informatika 2025
  &nbsp;&nbsp;
  <a href="https://github.com/" target="_blank">{SVG['github']} GitHub ↗</a>
</div>
""", unsafe_allow_html=True)

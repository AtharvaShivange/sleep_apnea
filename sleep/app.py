# streamlit_app.py
import streamlit as st
st.set_page_config(page_title="SnoreSleep — Audio Sleep Analyzer", layout="wide")

import joblib
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import tempfile
import io
import soundfile as sf
import time

# Optional: local recording (only works if streamlit is run locally and the server has access to mic)
try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    SOUNDDEVICE_AVAILABLE = False

# ----------------- Config (edit model path) -----------------
MODEL_PATH = r"D:\sleep\xgb_pipeline.joblib"
SR = 16000
WIN_SEC = 1.0
HOP_SEC = 1.0
PROB_THRESHOLD = 0.5
PAUSE_THRESHOLD = 10.0  # seconds threshold for long pauses in report

# ----------------- Load model (cached) -----------------
@st.cache_resource
def load_pipeline(path):
    pipe = joblib.load(path)
    # get expected feature order
    if hasattr(pipe.named_steps['scaler'], "feature_names_in_"):
        expected = list(pipe.named_steps['scaler'].feature_names_in_)
    elif hasattr(pipe, "feature_names_in_"):
        expected = list(pipe.feature_names_in_)
    else:
        raise RuntimeError("Saved pipeline missing feature names; please ensure scaler has feature_names_in_.")
    return pipe, expected

pipe, EXPECTED_FEATURE_NAMES = load_pipeline(MODEL_PATH)

# ----------------- Feature extractor (matches training) -----------------
def extract_125_features_from_audio(y, sr=SR, n_mfcc=13):
    # if short, pad
    if len(y) < int(sr * 0.01):  # very short -> pad
        y = np.pad(y, (0, max(0, int(sr*WIN_SEC)-len(y))))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_d = librosa.feature.delta(mfcc)
    mfcc_d2 = librosa.feature.delta(mfcc, order=2)
    feats = []
    for arr in (mfcc, mfcc_d, mfcc_d2):
        feats += list(np.mean(arr, axis=1))
        feats += list(np.std(arr, axis=1))
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats += list(np.mean(chroma, axis=1))
    feats += list(np.std(chroma, axis=1))
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    feats += list(np.mean(contrast, axis=1))
    feats += list(np.std(contrast, axis=1))
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats.append(float(np.mean(rolloff)))
    feats.append(float(np.std(rolloff)))
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    feats.append(float(np.mean(bandwidth)))
    feats.append(float(np.std(bandwidth)))
    zcr = librosa.feature.zero_crossing_rate(y)
    feats.append(float(np.mean(zcr)))
    feats.append(float(np.std(zcr)))
    rms = librosa.feature.rms(y=y)
    feats.append(float(np.mean(rms)))
    feats.append(float(np.std(rms)))
    feats.append(float(librosa.get_duration(y=y, sr=sr)))
    vec = np.array(feats, dtype=float)
    if vec.shape[0] != len(EXPECTED_FEATURE_NAMES):
        raise ValueError(f"Extracted {vec.shape[0]} features but pipeline expects {len(EXPECTED_FEATURE_NAMES)}")
    return vec

# ----------------- Core: analyze a full WAV file -----------------
def analyze_night(wav_bytes_or_path, sr=SR, win_sec=WIN_SEC, hop_sec=HOP_SEC, prob_thresh=PROB_THRESHOLD):
    # Accept either bytes (uploaded) or a filesystem path
    if isinstance(wav_bytes_or_path, (bytes, io.BytesIO)):
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(wav_bytes_or_path if isinstance(wav_bytes_or_path, bytes) else wav_bytes_or_path.read())
        tmp.flush()
        wav_path = tmp.name
    else:
        wav_path = str(wav_bytes_or_path)
    y_all, _ = librosa.load(wav_path, sr=sr)
    total_duration = librosa.get_duration(y=y_all, sr=sr)
    win_len = int(win_sec * sr)
    hop_len = int(hop_sec * sr)
    n_windows = max(1, 1 + (len(y_all) - win_len) // hop_len) if len(y_all) >= win_len else 1

    rows = []
    for i in range(n_windows):
        start = i * hop_len
        end = start + win_len
        clip = y_all[start:end]
        if len(clip) < win_len:
            clip = np.pad(clip, (0, win_len - len(clip)))
        feat = extract_125_features_from_audio(clip, sr=sr)
        X_df = pd.DataFrame([feat], columns=EXPECTED_FEATURE_NAMES)
        proba = float(pipe.predict_proba(X_df)[:,1][0])
        label = int(proba >= prob_thresh)
        rms = float(np.mean(librosa.feature.rms(y=clip)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=clip)))
        rows.append({"index": i, "start_s": start/sr, "end_s": end/sr, "prob_snore": proba, "label_snore": label, "rms": rms, "zcr": zcr})
    df = pd.DataFrame(rows)
    # aggregate events
    events = []
    in_event = False
    for _, r in df.iterrows():
        if r["label_snore"] == 1:
            if not in_event:
                in_event = True
                ev_start = r["start_s"]
                ev_end = r["end_s"]
                probs = [r["prob_snore"]]
                rms_vals = [r["rms"]]
            else:
                ev_end = r["end_s"]
                probs.append(r["prob_snore"])
                rms_vals.append(r["rms"])
        else:
            if in_event:
                events.append({"start_s": ev_start, "end_s": ev_end, "duration_s": ev_end-ev_start, 
                               "mean_prob": float(np.mean(probs)), "max_prob": float(np.max(probs)), "mean_rms": float(np.mean(rms_vals))})
                in_event = False
    if in_event:
        events.append({"start_s": ev_start, "end_s": ev_end, "duration_s": ev_end-ev_start, 
                       "mean_prob": float(np.mean(probs)), "max_prob": float(np.max(probs)), "mean_rms": float(np.mean(rms_vals))})
    events_df = pd.DataFrame(events)
    # long pauses
    long_pauses = []
    if len(events_df) > 0:
        if events_df.loc[0,"start_s"] >= PAUSE_THRESHOLD:
            long_pauses.append({"start_s": 0.0, "end_s": events_df.loc[0,"start_s"], "gap_s": events_df.loc[0,"start_s"]})
        for i in range(1, len(events_df)):
            gap = events_df.loc[i,"start_s"] - events_df.loc[i-1,"end_s"]
            if gap >= PAUSE_THRESHOLD:
                long_pauses.append({"start_s": events_df.loc[i-1,"end_s"], "end_s": events_df.loc[i,"start_s"], "gap_s": gap})
        end_gap = total_duration - events_df.loc[len(events_df)-1,"end_s"]
        if end_gap >= PAUSE_THRESHOLD:
            long_pauses.append({"start_s": events_df.loc[len(events_df)-1,"end_s"], "end_s": total_duration, "gap_s": end_gap})
    else:
        if total_duration >= PAUSE_THRESHOLD:
            long_pauses.append({"start_s": 0.0, "end_s": total_duration, "gap_s": total_duration})
    long_pauses_df = pd.DataFrame(long_pauses)
    # summary
    total_snore_seconds = float(events_df["duration_s"].sum()) if len(events_df)>0 else 0.0
    snore_fraction = total_snore_seconds / total_duration if total_duration>0 else 0.0
    snore_count = len(events_df)
    avg_snore_duration = float(events_df["duration_s"].mean()) if len(events_df)>0 else 0.0
    snores_per_hour = snore_count / (total_duration/3600.0) if total_duration>0 else 0.0
    mean_snore_rms = float(events_df["mean_rms"].mean()) if len(events_df)>0 else 0.0

    summary = {
        "file": str(wav_path),
        "duration_s": float(total_duration),
        "total_snore_seconds": total_snore_seconds,
        "snore_fraction": snore_fraction,
        "snore_count": int(snore_count),
        "avg_snore_duration_s": avg_snore_duration,
        "snores_per_hour": snores_per_hour,
        "num_long_pauses": int(len(long_pauses_df)),
        "mean_snore_rms": mean_snore_rms
    }
    return df, events_df, long_pauses_df, summary

# ----------------- PDF generator -----------------
def generate_pdf_report(summary, timeline_df, events_df, long_pauses_df, out_filelike):
    # out_filelike can be a path or a BytesIO
    # create matplotlib pages and save to pdf
    if isinstance(out_filelike, (str, Path)):
        pdf_path = out_filelike
        pdf_file = open(pdf_path, "wb")
        pdf_file.close()
        target = pdf_path
    else:
        target = out_filelike  # BytesIO
    # build multi-page PDF
    if isinstance(target, (str, Path)):
        pp = PdfPages(target)
    else:
        # BytesIO: write to a temporary path then read bytes
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        pp = PdfPages(tmp.name)
    # Page 1 - summary + timeline
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.text(0.02, 0.96, "Sleep Night Report", fontsize=18, weight="bold")
    ax.text(0.02, 0.92, f"File: {summary['file']}")
    ax.text(0.02, 0.88, f"Duration (min): {summary['duration_s']/60:.1f}")
    ax.text(0.02, 0.84, f"Total snore (s): {summary['total_snore_seconds']:.1f}")
    ax.text(0.02, 0.80, f"Snore fraction: {summary['snore_fraction']*100:.2f}%")
    ax.text(0.02, 0.76, f"Snore episodes: {summary['snore_count']}")
    ax.text(0.02, 0.72, f"Avg snore dur (s): {summary['avg_snore_duration_s']:.2f}")
    ax.text(0.02, 0.68, f"Snores/hour: {summary['snores_per_hour']:.2f}")
    ax.text(0.02, 0.64, f"Long pauses (>{PAUSE_THRESHOLD}s): {summary['num_long_pauses']}")
    # timeline plot inset
    ax_t = fig.add_axes([0.05, 0.1, 0.9, 0.5])
    ax_t.plot(timeline_df["start_s"], timeline_df["prob_snore"], lw=0.8)
    ax_t.fill_between(timeline_df["start_s"], 0, timeline_df["prob_snore"], alpha=0.25)
    for _, ev in events_df.iterrows():
        ax_t.axvspan(ev["start_s"], ev["end_s"], color="red", alpha=0.12)
    for _, lp in long_pauses_df.iterrows():
        ax_t.axvspan(lp["start_s"], lp["end_s"], color="blue", alpha=0.08)
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("P(snore)")
    ax_t.set_title("Snore timeline")
    pp.savefig(fig)
    plt.close(fig)
    # Page 2 - events table
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.text(0.02, 0.96, "Detected Snore Events (first 50)", fontsize=14, weight='bold')
    if len(events_df)>0:
        table_df = events_df.head(50).copy()
        table_df["start_s"] = table_df["start_s"].round(2)
        table_df["end_s"] = table_df["end_s"].round(2)
        table_df["duration_s"] = table_df["duration_s"].round(2)
        ax.table(cellText=table_df.values, colLabels=table_df.columns, loc='center', cellLoc='center')
    else:
        ax.text(0.02, 0.6, "No snore events detected.")
    pp.savefig(fig)
    plt.close(fig)
    pp.close()
    if not isinstance(target, (str, Path)):
        # return bytes
        with open(tmp.name, "rb") as f:
            data = f.read()
        return data
    return target

# ----------------- Streamlit UI -----------------
st.title("SnoreSleep — Audio Sleep Analyzer (Upload WAV to analyze)")

col1, col2 = st.columns([2,1])

with col1:
    st.header("Upload or record")
    uploaded = st.file_uploader("Upload a WAV file (full night or short clip)", type=["wav"], accept_multiple_files=False)
    if SOUNDDEVICE_AVAILABLE:
        st.text("Local mic recording available (works when running locally).")
        rec_dur = st.slider("Record duration (seconds, local-only)", min_value=1, max_value=30, value=5)
        if st.button("Record (local mic)"):
            st.info("Recording... speak or simulate snore now.")
            rec = sd.rec(int(rec_dur*SR), samplerate=SR, channels=1, dtype='float32')
            sd.wait()
            tmpfile = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            sf.write(tmpfile.name, rec, SR)
            st.success(f"Saved local recording to {tmpfile.name}")
            uploaded = open(tmpfile.name, "rb")
    st.write("Or try our example test file (synthetic).")
    if st.button("Use example (short)"):
        # Generate a small synthetic snore-like wav for demonstration
        t = np.linspace(0, 5, int(SR*5))
        # synthetic low-frequency periodic + noise
        snore_sig = 0.25*np.sin(2*np.pi*90*t) * (1 + 0.3*np.sin(2*np.pi*2*t)) + 0.02*np.random.randn(len(t))
        tmpfile = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmpfile.name, snore_sig, SR)
        uploaded = open(tmpfile.name, "rb")
        st.success("Generated synthetic example audio.")

    analyze_btn = st.button("Analyze uploaded WAV")

with col2:
    st.header("Settings")
    st.number_input("Probability threshold for snore", min_value=0.0, max_value=1.0, value=PROB_THRESHOLD, key="pth")
    st.number_input("Window length (s)", min_value=0.5, max_value=5.0, value=WIN_SEC, key="wsec")
    st.number_input("Hop length (s)", min_value=0.25, max_value=5.0, value=HOP_SEC, key="hsec")
    st.number_input("Long-pause threshold (s)",min_value=3.0,max_value=30.0,value=float(PAUSE_THRESHOLD),step=1.0,key="pause")


# Run analysis when requested
if analyze_btn:
    if not uploaded:
        st.warning("Please upload a WAV (or record locally) first.")
    else:
        bytes_data = uploaded.read() if hasattr(uploaded, "read") else uploaded
        st.info("Running analysis — extracting features and predicting (may take a minute)...")
        t0 = time.time()
        try:
            # use chosen params
            WIN_SEC = st.session_state["wsec"]
            HOP_SEC = st.session_state["hsec"]
            PROB_THRESHOLD = st.session_state["pth"]
            PAUSE_THRESHOLD = st.session_state["pause"]
            timeline_df, events_df, long_pauses_df, summary = analyze_night(bytes_data, sr=SR, win_sec=WIN_SEC, hop_sec=HOP_SEC, prob_thresh=PROB_THRESHOLD)
            t1 = time.time()
            st.success(f"Analysis finished in {t1-t0:.1f}s")
            # show key metrics
            st.metric("Total duration (min)", f"{summary['duration_s']/60:.1f}")
            st.metric("Total snore (minutes)", f"{summary['total_snore_seconds']/60:.2f}")
            st.metric("Snore fraction (%)", f"{summary['snore_fraction']*100:.2f}")
            st.metric("Snore episodes", f"{summary['snore_count']}")
            st.metric("Snores per hour", f"{summary['snores_per_hour']:.2f}")

            # Plot timeline
            fig, ax = plt.subplots(figsize=(10,3))
            ax.plot(timeline_df["start_s"], timeline_df["prob_snore"], lw=0.8)
            ax.fill_between(timeline_df["start_s"], 0, timeline_df["prob_snore"], alpha=0.25)
            for _, ev in events_df.iterrows():
                ax.axvspan(ev["start_s"], ev["end_s"], color="red", alpha=0.12)
            for _, lp in long_pauses_df.iterrows():
                ax.axvspan(lp["start_s"], lp["end_s"], color="blue", alpha=0.08)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("P(snore)")
            ax.set_title("Snore timeline")
            st.pyplot(fig)

            # show events table
            if len(events_df)>0:
                st.subheader("Detected snore events (first 50)")
                st.dataframe(events_df.head(50))
            else:
                st.info("No snore events detected.")

            # download CSVs
            csv_bytes = timeline_df.to_csv(index=False).encode()
            st.download_button("Download timeline CSV", data=csv_bytes, file_name="night_timeline.csv", mime="text/csv")
            events_csv_bytes = events_df.to_csv(index=False).encode()
            st.download_button("Download events CSV", data=events_csv_bytes, file_name="snore_events.csv", mime="text/csv")

            # Generate PDF to BytesIO and provide download
            pdf_bytes = generate_pdf_report(summary, timeline_df, events_df, long_pauses_df, out_filelike=io.BytesIO())
            st.download_button("Download PDF report", data=pdf_bytes, file_name="sleep_report.pdf", mime="application/pdf")
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            import traceback; st.text(traceback.format_exc())

st.caption("Note: This is an informational tool and not a medical diagnosis. For health concerns consult a professional.")

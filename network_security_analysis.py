"""
=============================================================
  NETWORK SECURITY ANALYSIS USING DATA SCIENCE
=============================================================
Features:
  1. Synthetic Network Traffic Generation (realistic simulation)
  2. Exploratory Data Analysis (EDA)
  3. Anomaly Detection (Isolation Forest + Z-Score)
  4. Threat Classification (Random Forest, XGBoost)
  5. Port Scan Detection
  6. DDoS Detection
  7. Feature Importance & Visualization
  8. Security Report Generation
=============================================================
Install dependencies:
  pip install pandas numpy scikit-learn matplotlib seaborn xgboost tabulate
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime, timedelta
import random
import os

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score)
from sklearn.decomposition import PCA
from scipy import stats

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[INFO] XGBoost not installed. Skipping XGBoost classifier.")
BASE_DIR = os.getcwd()
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)



# ─────────────────────────────────────────────
# 1. SYNTHETIC NETWORK TRAFFIC GENERATION
# ─────────────────────────────────────────────
def generate_network_traffic(n_normal=4000, n_attack=1000, seed=42):
    """Generate realistic synthetic network traffic data."""
    np.random.seed(seed)
    random.seed(seed)

    now = datetime.now()
    common_ports = [80, 443, 22, 21, 25, 53, 3306, 8080, 8443, 3389]
    protocols = ["TCP", "UDP", "ICMP"]
    services = ["HTTP", "HTTPS", "SSH", "FTP", "SMTP", "DNS", "MySQL", "HTTP-Alt", "HTTPS-Alt", "RDP"]

    def make_ip(private=True):
        if private:
            return f"192.168.{random.randint(0,5)}.{random.randint(1,254)}"
        return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"

    records = []

    # ── Normal Traffic ──
    for i in range(n_normal):
        port = random.choice(common_ports)
        proto = "TCP" if port not in [53] else "UDP"
        svc = services[common_ports.index(port)]
        records.append({
            "timestamp": now - timedelta(seconds=random.randint(0, 86400)),
            "src_ip": make_ip(True),
            "dst_ip": make_ip(random.random() > 0.3),
            "src_port": random.randint(1024, 65535),
            "dst_port": port,
            "protocol": proto,
            "service": svc,
            "duration": round(np.random.exponential(2.5), 3),
            "bytes_sent": int(np.random.lognormal(7, 1.5)),
            "bytes_received": int(np.random.lognormal(8, 1.5)),
            "packets_sent": random.randint(1, 100),
            "packets_received": random.randint(1, 150),
            "flag_syn": random.choices([0, 1], weights=[0.3, 0.7])[0],
            "flag_ack": random.choices([0, 1], weights=[0.2, 0.8])[0],
            "flag_fin": random.choices([0, 1], weights=[0.6, 0.4])[0],
            "flag_rst": random.choices([0, 1], weights=[0.9, 0.1])[0],
            "ttl": random.choice([64, 128, 255]),
            "window_size": random.choice([512, 1024, 4096, 8192, 65535]),
            "connection_count": random.randint(1, 30),
            "failed_logins": 0,
            "attack_type": "Normal",
            "label": 0,
        })

    # ── Attack Traffic ──
    attack_configs = [
        ("DDoS",        0.40, dict(packets_sent=(500, 5000), bytes_sent=(50000, 500000), duration=(0.001, 0.5), connection_count=(200, 1000), flag_syn=1, flag_rst=0)),
        ("Port Scan",   0.15, dict(packets_sent=(1, 5),    bytes_sent=(40, 100),       duration=(0.001, 0.1), connection_count=(100, 500),  flag_syn=1, flag_rst=1)),
        ("Brute Force", 0.30, dict(packets_sent=(5, 50),   bytes_sent=(200, 2000),     duration=(0.1, 2.0),   connection_count=(50, 300),   failed_logins=(5, 50))),
        ("SQL Inject",  0.25, dict(packets_sent=(3, 30),   bytes_sent=(500, 10000),    duration=(0.5, 5.0),   connection_count=(5, 50),     flag_ack=1)),
        ("Malware",     0.20, dict(packets_sent=(10, 200), bytes_sent=(1000, 100000),  duration=(1.0, 60.0),  connection_count=(2, 20),     ttl=random.randint(1, 30))),
    ]

    for _ in range(n_attack):
        # Pick attack type by weight
        atype, _, cfg = random.choices(attack_configs, weights=[c[1] for c in attack_configs])[0]
        port = random.choice([22, 3389, 3306, 80, 443] if atype == "Brute Force" else [random.randint(1, 65535)])
        proto = random.choice(protocols) if atype == "DDoS" else "TCP"
        rec = {
            "timestamp": now - timedelta(seconds=random.randint(0, 86400)),
            "src_ip": make_ip(random.random() > 0.5),
            "dst_ip": make_ip(True),
            "src_port": random.randint(1024, 65535),
            "dst_port": port,
            "protocol": proto,
            "service": random.choice(services),
            "duration": round(random.uniform(*cfg.get("duration", (0.001, 5))), 3),
            "bytes_sent": random.randint(*cfg.get("bytes_sent", (100, 50000))),
            "bytes_received": random.randint(40, 5000),
            "packets_sent": random.randint(*cfg.get("packets_sent", (1, 500))),
            "packets_received": random.randint(1, 50),
            "flag_syn": cfg.get("flag_syn", random.randint(0, 1)),
            "flag_ack": cfg.get("flag_ack", random.randint(0, 1)),
            "flag_fin": 0,
            "flag_rst": cfg.get("flag_rst", random.randint(0, 1)),
            "ttl": cfg.get("ttl", random.randint(1, 64)),
            "window_size": random.choice([64, 128, 512]),
            "connection_count": random.randint(*cfg.get("connection_count", (1, 100))),
            "failed_logins": random.randint(*cfg.get("failed_logins", (0, 2))),
            "attack_type": atype,
            "label": 1,
        }
        records.append(rec)

    df = pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Derived features
    df["bytes_ratio"] = df["bytes_sent"] / (df["bytes_received"] + 1)
    df["packet_ratio"] = df["packets_sent"] / (df["packets_received"] + 1)
    df["bytes_per_packet"] = df["bytes_sent"] / (df["packets_sent"] + 1)
    df["hour"] = df["timestamp"].dt.hour
    df["is_well_known_port"] = (df["dst_port"] < 1024).astype(int)

    return df

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
def exploratory_analysis(df):
    print("\n" + "="*60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("="*60)
    print(f"\nDataset Shape     : {df.shape}")
    print(f"Normal Traffic    : {(df['label']==0).sum():,}")
    print(f"Attack Traffic    : {(df['label']==1).sum():,}")
    print(f"\nAttack Type Distribution:\n{df[df['label']==1]['attack_type'].value_counts().to_string()}")
    print(f"\nProtocol Distribution:\n{df['protocol'].value_counts().to_string()}")
    print(f"\nNumerical Stats (bytes_sent, packets_sent, duration):")
    print(df[["bytes_sent","packets_sent","duration","connection_count"]].describe().round(2).to_string())

# ─────────────────────────────────────────────
# 3. ANOMALY DETECTION
# ─────────────────────────────────────────────
def anomaly_detection(df):
    print("\n" + "="*60)
    print("  ANOMALY DETECTION (Isolation Forest + Z-Score)")
    print("="*60)

    features = ["bytes_sent","bytes_received","packets_sent","packets_received",
                "duration","connection_count","bytes_ratio","packet_ratio","bytes_per_packet"]
    X = df[features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Isolation Forest
    iso = IsolationForest(contamination=0.15, random_state=42, n_estimators=100)
    df["iso_anomaly"] = iso.fit_predict(X_scaled)
    df["iso_anomaly"] = (df["iso_anomaly"] == -1).astype(int)
    df["iso_score"] = -iso.score_samples(X_scaled)

    # Z-Score anomaly
    z_scores = np.abs(stats.zscore(X_scaled))
    df["zscore_anomaly"] = (z_scores > 3).any(axis=1).astype(int)
    df["combined_anomaly"] = ((df["iso_anomaly"] == 1) | (df["zscore_anomaly"] == 1)).astype(int)

    detected = df[df["combined_anomaly"] == 1]
    true_attacks = df[df["label"] == 1]

    print(f"\nIsolation Forest Anomalies : {df['iso_anomaly'].sum():,}")
    print(f"Z-Score Anomalies          : {df['zscore_anomaly'].sum():,}")
    print(f"Combined Anomalies         : {df['combined_anomaly'].sum():,}")
    print(f"True Attacks in Dataset    : {len(true_attacks):,}")

    overlap = df[(df["combined_anomaly"] == 1) & (df["label"] == 1)]
    print(f"True Positives (overlap)   : {len(overlap):,}")
    precision = len(overlap) / (df["combined_anomaly"].sum() + 1e-9)
    recall = len(overlap) / (len(true_attacks) + 1e-9)
    print(f"Anomaly Precision          : {precision:.2%}")
    print(f"Anomaly Recall             : {recall:.2%}")

    return df

# ─────────────────────────────────────────────
# 4. THREAT CLASSIFICATION
# ─────────────────────────────────────────────
def threat_classification(df):
    print("\n" + "="*60)
    print("  THREAT CLASSIFICATION")
    print("="*60)

    features = ["bytes_sent","bytes_received","packets_sent","packets_received",
                "duration","connection_count","failed_logins","bytes_ratio",
                "packet_ratio","bytes_per_packet","flag_syn","flag_ack",
                "flag_fin","flag_rst","ttl","window_size","is_well_known_port",
                "src_port","dst_port","hour"]

    le_proto = LabelEncoder()
    df["protocol_enc"] = le_proto.fit_transform(df["protocol"])
    features.append("protocol_enc")

    X = df[features].fillna(0)
    y_binary = df["label"]

    le_attack = LabelEncoder()
    df["attack_label"] = le_attack.fit_transform(df["attack_type"])
    y_multi = df["attack_label"]

    X_train, X_test, yb_train, yb_test, ym_train, ym_test = train_test_split(
        X, y_binary, y_multi, test_size=0.2, random_state=42, stratify=y_binary)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    results = {}

    # ── Random Forest (Binary) ──
    print("\n[1] Random Forest — Binary Classification (Normal vs Attack)")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, yb_train)
    yb_pred = rf.predict(X_test_s)
    yb_prob = rf.predict_proba(X_test_s)[:, 1]
    acc = accuracy_score(yb_test, yb_pred)
    auc = roc_auc_score(yb_test, yb_prob)
    print(f"  Accuracy : {acc:.4f}  |  AUC-ROC : {auc:.4f}")
    print(classification_report(yb_test, yb_pred, target_names=["Normal","Attack"]))
    results["rf"] = {"model": rf, "pred": yb_pred, "prob": yb_prob,
                     "acc": acc, "auc": auc, "features": features, "scaler": scaler}

    # ── Random Forest (Multi-class) ──
    print("[2] Random Forest — Multi-class Attack Classification")
    rf_multi = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf_multi.fit(X_train_s, ym_train)
    ym_pred = rf_multi.predict(X_test_s)
    acc_m = accuracy_score(ym_test, ym_pred)
    print(f"  Accuracy : {acc_m:.4f}")
    print(classification_report(ym_test, ym_pred, target_names=le_attack.classes_))
    results["rf_multi"] = {"model": rf_multi, "pred": ym_pred, "le": le_attack}

    # ── XGBoost (Binary) ──
    if XGBOOST_AVAILABLE:
        print("[3] XGBoost — Binary Classification")
        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                            eval_metric="logloss", random_state=42, n_jobs=-1)
        xgb.fit(X_train_s, yb_train)
        xgb_pred = xgb.predict(X_test_s)
        xgb_prob = xgb.predict_proba(X_test_s)[:, 1]
        xgb_acc = accuracy_score(yb_test, xgb_pred)
        xgb_auc = roc_auc_score(yb_test, xgb_prob)
        print(f"  Accuracy : {xgb_acc:.4f}  |  AUC-ROC : {xgb_auc:.4f}")
        results["xgb"] = {"model": xgb, "pred": xgb_pred, "prob": xgb_prob,
                          "acc": xgb_acc, "auc": xgb_auc}

    return results, X_test_s, yb_test, ym_test, features

# ─────────────────────────────────────────────
# 5. PORT SCAN DETECTION
# ─────────────────────────────────────────────
def detect_port_scans(df, time_window=60, port_threshold=20):
    print("\n" + "="*60)
    print("  PORT SCAN DETECTION")
    print("="*60)
    df_sorted = df.sort_values("timestamp")
    scanners = []
    for src_ip, grp in df_sorted.groupby("src_ip"):
        grp = grp.sort_values("timestamp")
        start = grp["timestamp"].min()
        end   = grp["timestamp"].max()
        window_secs = (end - start).total_seconds() or 1
        unique_ports = grp["dst_port"].nunique()
        unique_dsts  = grp["dst_ip"].nunique()
        scan_rate    = unique_ports / max(window_secs / 60, 1)
        if unique_ports >= port_threshold:
            scanners.append({
                "src_ip": src_ip,
                "unique_ports_accessed": unique_ports,
                "unique_dst_ips": unique_dsts,
                "total_connections": len(grp),
                "scan_rate_per_min": round(scan_rate, 2),
                "duration_seconds": round(window_secs, 1),
                "risk_level": "CRITICAL" if unique_ports > 100 else ("HIGH" if unique_ports > 50 else "MEDIUM"),
            })
    scanners_df = pd.DataFrame(scanners)
    if not scanners_df.empty:
        scanners_df = scanners_df.sort_values("unique_ports_accessed", ascending=False).head(10)
    if not scanners_df.empty:
        print(f"\nDetected {len(scanners_df)} potential port scanners:")
        print(scanners_df.to_string(index=False))
    else:
        print("No port scans detected above threshold.")
    return scanners_df

# ─────────────────────────────────────────────
# 6. DDoS DETECTION
# ─────────────────────────────────────────────
def detect_ddos(df, pps_threshold=1000, bps_threshold=500000):
    print("\n" + "="*60)
    print("  DDoS ATTACK DETECTION")
    print("="*60)
    df["minute"] = df["timestamp"].dt.floor("min")
    traffic_per_min = df.groupby(["dst_ip","minute"]).agg(
        total_packets=("packets_sent","sum"),
        total_bytes=("bytes_sent","sum"),
        unique_sources=("src_ip","nunique"),
        total_connections=("src_ip","count"),
    ).reset_index()

    ddos_candidates = traffic_per_min[
        (traffic_per_min["total_packets"] > pps_threshold) |
        (traffic_per_min["total_bytes"] > bps_threshold)
    ].copy()
    ddos_candidates["severity"] = ddos_candidates.apply(
        lambda r: "CRITICAL" if r["total_bytes"] > 2_000_000 else (
                  "HIGH"     if r["total_bytes"] > 1_000_000 else "MEDIUM"), axis=1)

    print(f"\nDDoS Suspects (>{pps_threshold} pkt/min or >{bps_threshold/1000:.0f}KB/min):")
    if not ddos_candidates.empty:
        print(ddos_candidates.head(10).to_string(index=False))
    else:
        print("No DDoS patterns detected.")
    return ddos_candidates

# ─────────────────────────────────────────────
# 7. VISUALIZATION
# ─────────────────────────────────────────────
def create_visualizations(df, results, X_test, yb_test, features):
    print("\n[*] Generating visualizations...")
    fig = plt.figure(figsize=(22, 28))
    fig.patch.set_facecolor("#0d1117")
    gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)
    DARK_BG, CARD_BG = "#0d1117", "#161b22"
    TEXT, ACCENT   = "#e6edf3", "#58a6ff"
    GREEN, RED     = "#3fb950", "#f85149"
    ORANGE         = "#d29922"
    PALETTE = [GREEN, RED, ORANGE, "#a371f7", "#79c0ff"]

    def style_ax(ax, title):
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.title.set_color(ACCENT)
        ax.title.set_fontsize(10)
        ax.title.set_fontweight("bold")
        for sp in ax.spines.values(): sp.set_color("#30363d")
        ax.set_title(title, pad=8)

    # 1. Traffic Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    labels_pie = ["Normal", "Attack"]
    sizes = [df["label"].eq(0).sum(), df["label"].eq(1).sum()]
    wedges, texts, autotexts = ax1.pie(sizes, labels=labels_pie,
        colors=[GREEN, RED], autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(width=0.6, edgecolor=DARK_BG, linewidth=2))
    for t in texts+autotexts: t.set_color(TEXT); t.set_fontsize(9)
    style_ax(ax1, "Traffic Distribution")

    # 2. Attack Type Breakdown
    ax2 = fig.add_subplot(gs[0, 1])
    atk = df[df["label"]==1]["attack_type"].value_counts()
    bars = ax2.barh(atk.index, atk.values, color=PALETTE[:len(atk)])
    ax2.set_xlabel("Count", color=TEXT, fontsize=8)
    for bar, val in zip(bars, atk.values):
        ax2.text(bar.get_width()+10, bar.get_y()+bar.get_height()/2,
                 f"{val}", va="center", color=TEXT, fontsize=7)
    style_ax(ax2, "Attack Type Distribution")

    # 3. Protocol Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    proto = df["protocol"].value_counts()
    ax3.bar(proto.index, proto.values, color=[ACCENT, ORANGE, RED])
    ax3.set_ylabel("Count", color=TEXT, fontsize=8)
    style_ax(ax3, "Protocol Distribution")

    # 4. Bytes Sent Distribution (log scale)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(df[df["label"]==0]["bytes_sent"], bins=50, alpha=0.7, color=GREEN,
             label="Normal", log=True)
    ax4.hist(df[df["label"]==1]["bytes_sent"], bins=50, alpha=0.7, color=RED,
             label="Attack", log=True)
    ax4.legend(facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)
    ax4.set_xlabel("Bytes Sent", color=TEXT, fontsize=8)
    ax4.set_ylabel("Count (log)", color=TEXT, fontsize=8)
    style_ax(ax4, "Bytes Sent Distribution")

    # 5. Connection Count Box Plot
    ax5 = fig.add_subplot(gs[1, 1])
    data_box = [df[df["label"]==0]["connection_count"].values,
                df[df["label"]==1]["connection_count"].values]
    bp = ax5.boxplot(data_box, patch_artist=True, labels=["Normal","Attack"],
                     medianprops=dict(color=ACCENT, linewidth=2))
    for patch, c in zip(bp["boxes"], [GREEN, RED]):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    for elem in ["whiskers","caps","fliers"]:
        for item in bp[elem]: item.set_color(TEXT)
    ax5.set_ylabel("Connection Count", color=TEXT, fontsize=8)
    style_ax(ax5, "Connection Count by Class")

    # 6. Feature Importance
    ax6 = fig.add_subplot(gs[1, 2])
    fi = pd.Series(results["rf"]["model"].feature_importances_, index=features).nlargest(12)
    fi[::-1].plot(kind="barh", ax=ax6, color=ACCENT)
    ax6.set_xlabel("Importance", color=TEXT, fontsize=8)
    style_ax(ax6, "Top 12 Feature Importances (RF)")

    # 7. Confusion Matrix (RF Binary)
    ax7 = fig.add_subplot(gs[2, 0])
    cm = confusion_matrix(yb_test, results["rf"]["pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax7,
                xticklabels=["Normal","Attack"], yticklabels=["Normal","Attack"],
                annot_kws={"size":11, "weight":"bold"}, linewidths=1)
    ax7.set_xlabel("Predicted", color=TEXT, fontsize=8)
    ax7.set_ylabel("Actual", color=TEXT, fontsize=8)
    style_ax(ax7, "Confusion Matrix — Random Forest")

    # 8. ROC Curves
    ax8 = fig.add_subplot(gs[2, 1])
    fpr_rf, tpr_rf, _ = roc_curve(yb_test, results["rf"]["prob"])
    ax8.plot(fpr_rf, tpr_rf, color=GREEN, lw=2,
             label=f"RF (AUC={results['rf']['auc']:.3f})")
    if XGBOOST_AVAILABLE and "xgb" in results:
        fpr_xg, tpr_xg, _ = roc_curve(yb_test, results["xgb"]["prob"])
        ax8.plot(fpr_xg, tpr_xg, color=ORANGE, lw=2,
                 label=f"XGB (AUC={results['xgb']['auc']:.3f})")
    ax8.plot([0,1],[0,1], color="#30363d", linestyle="--", lw=1)
    ax8.set_xlabel("False Positive Rate", color=TEXT, fontsize=8)
    ax8.set_ylabel("True Positive Rate", color=TEXT, fontsize=8)
    ax8.legend(facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)
    style_ax(ax8, "ROC Curves")

    # 9. Anomaly Score Distribution
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.hist(df[df["label"]==0]["iso_score"], bins=50, alpha=0.7, color=GREEN, label="Normal")
    ax9.hist(df[df["label"]==1]["iso_score"], bins=50, alpha=0.7, color=RED,   label="Attack")
    ax9.axvline(df["iso_score"].quantile(0.85), color=ORANGE, linestyle="--",
                lw=1.5, label="85th pct threshold")
    ax9.set_xlabel("Anomaly Score", color=TEXT, fontsize=8)
    ax9.set_ylabel("Count", color=TEXT, fontsize=8)
    ax9.legend(facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)
    style_ax(ax9, "Isolation Forest Anomaly Scores")

    # 10. Traffic over Time
    ax10 = fig.add_subplot(gs[3, :2])
    df_t = df.set_index("timestamp").resample("30min")
    normal_ts = df_t["label"].apply(lambda x: (x==0).sum())
    attack_ts = df_t["label"].apply(lambda x: (x==1).sum())
    ax10.fill_between(normal_ts.index, normal_ts, alpha=0.4, color=GREEN, label="Normal")
    ax10.fill_between(attack_ts.index, attack_ts, alpha=0.6, color=RED,   label="Attack")
    ax10.set_xlabel("Time", color=TEXT, fontsize=8)
    ax10.set_ylabel("Event Count", color=TEXT, fontsize=8)
    ax10.legend(facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)
    style_ax(ax10, "Network Traffic Timeline (30-min bins)")

    # 11. PCA 2D
    ax11 = fig.add_subplot(gs[3, 2])
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_test[:500])
    colors_pca = [GREEN if l==0 else RED for l in yb_test.values[:500]]
    ax11.scatter(X_pca[:,0], X_pca[:,1], c=colors_pca, alpha=0.5, s=10)
    from matplotlib.patches import Patch
    ax11.legend(handles=[Patch(color=GREEN, label="Normal"), Patch(color=RED, label="Attack")],
                facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)
    ax11.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", color=TEXT, fontsize=8)
    ax11.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", color=TEXT, fontsize=8)
    style_ax(ax11, "PCA — Feature Space Separation")

    # Title
    fig.suptitle("🛡️  NETWORK SECURITY ANALYSIS DASHBOARD",
                 fontsize=18, fontweight="bold", color=ACCENT,
                 y=0.98, backgroundcolor="#161b22")

    path = f"{OUTPUT_DIR}/network_security_dashboard.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  → Dashboard saved: {path}")
    return path

# ─────────────────────────────────────────────
# 8. SECURITY REPORT
# ─────────────────────────────────────────────
def generate_security_report(df, results, scanners_df, ddos_df):
    print("\n" + "="*60)
    print("  SECURITY ANALYSIS REPORT")
    print("="*60)
    total = len(df)
    attacks = df["label"].sum()
    anomalies = df["combined_anomaly"].sum()

    report = f"""
╔══════════════════════════════════════════════════════════════════╗
║          NETWORK SECURITY ANALYSIS — EXECUTIVE REPORT           ║
╚══════════════════════════════════════════════════════════════════╝
  Generated : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

────────────────────────────────────────
  TRAFFIC SUMMARY
────────────────────────────────────────
  Total Events Analyzed  : {total:,}
  Normal Traffic         : {total - attacks:,}  ({(total-attacks)/total:.1%})
  Attack Traffic         : {attacks:,}  ({attacks/total:.1%})
  Anomalies Detected     : {anomalies:,}  ({anomalies/total:.1%})

────────────────────────────────────────
  ATTACK BREAKDOWN
────────────────────────────────────────"""
    for atype, cnt in df[df["label"]==1]["attack_type"].value_counts().items():
        report += f"\n  {atype:<20} : {cnt:>5} events"

    report += f"""

────────────────────────────────────────
  MODEL PERFORMANCE
────────────────────────────────────────
  Random Forest Accuracy  : {results['rf']['acc']:.4f}
  Random Forest AUC-ROC   : {results['rf']['auc']:.4f}"""
    if XGBOOST_AVAILABLE and "xgb" in results:
        report += f"""
  XGBoost Accuracy        : {results['xgb']['acc']:.4f}
  XGBoost AUC-ROC         : {results['xgb']['auc']:.4f}"""

    report += f"""

────────────────────────────────────────
  THREAT INTELLIGENCE
────────────────────────────────────────
  Port Scan Sources Detected : {len(scanners_df)}
  DDoS Events Detected       : {len(ddos_df)}

────────────────────────────────────────
  RISK ASSESSMENT
────────────────────────────────────────
  Overall Risk Level : {"CRITICAL" if attacks/total > 0.2 else ("HIGH" if attacks/total > 0.1 else "MEDIUM")}

  RECOMMENDATIONS:
  [1] Implement rate limiting on detected scanner IPs
  [2] Deploy DDoS mitigation for flagged destination IPs
  [3] Enable multi-factor authentication (Brute Force detected)
  [4] Inspect outbound traffic for C2 communication (Malware)
  [5] Sanitize all SQL inputs & deploy WAF (SQL Injection detected)
  [6] Review firewall rules and segment high-risk subnets
  [7] Enable real-time alerting for anomaly_score > 0.85

════════════════════════════════════════════════════════════════════
"""
    print(report)
    path = f"{OUTPUT_DIR}/security_report.txt"
    with open(path, "w") as f:
        f.write(report)
    print(f"  → Report saved: {path}")
    return path

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("   NETWORK SECURITY ANALYSIS — DATA SCIENCE PIPELINE")
    print("="*60)

    # Step 1: Generate data
    print("\n[1/7] Generating synthetic network traffic...")
    df = generate_network_traffic(n_normal=4000, n_attack=1000)
    print(f"      → {len(df):,} records generated")

    # Step 2: EDA
    print("\n[2/7] Exploratory Data Analysis...")
    exploratory_analysis(df)

    # Step 3: Anomaly Detection
    print("\n[3/7] Anomaly Detection...")
    df = anomaly_detection(df)

    # Step 4: Classification
    print("\n[4/7] Threat Classification...")
    results, X_test, yb_test, ym_test, features = threat_classification(df)

    # Step 5: Port Scan Detection
    print("\n[5/7] Port Scan Detection...")
    scanners_df = detect_port_scans(df)

    # Step 6: DDoS Detection
    print("\n[6/7] DDoS Detection...")
    ddos_df = detect_ddos(df)

    # Step 7: Visualize & Report
    print("\n[7/7] Generating Dashboard & Report...")
    viz_path    = create_visualizations(df, results, X_test, yb_test, features)
    report_path = generate_security_report(df, results, scanners_df, ddos_df)

    print("\n" + "="*60)
    print("  ✅  ANALYSIS COMPLETE!")
    print(f"  Dashboard  → {viz_path}")
    print(f"  Report     → {report_path}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()

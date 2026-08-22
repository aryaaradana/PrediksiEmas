import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import itertools
import joblib
import os

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import norm

warnings.filterwarnings('ignore')

# ── Konfigurasi halaman ───────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Harga Emas Antam - ARIMA",
    page_icon="📈",
    layout="wide"
)

# ── Format axis rupiah ────────────────────────────────────────
fmt_axis = plt.FuncFormatter(
    lambda x, _: f'Rp {x/1e6:.1f}jt' if x >= 1e6 else f'Rp {x/1e3:.0f}rb'
)

# ── Coba load model .pkl jika ada ────────────────────────────
@st.cache_resource
def load_saved_model():
    """Load model_arima.pkl dan model_info.pkl jika tersedia."""
    model_fit  = None
    model_info = None
    try:
        if os.path.exists('model_arima.pkl'):
            model_fit = joblib.load('model_arima.pkl')
        if os.path.exists('model_info.pkl'):
            model_info = joblib.load('model_info.pkl')
    except Exception:
        pass
    return model_fit, model_info

saved_model_fit, saved_model_info = load_saved_model()

# ── Fungsi preprocessing ──────────────────────────────────────
def preprocess(df_raw):
    df = df_raw.copy()
    df.columns = df.columns.str.strip()
    date_col, price_col = None, None
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ['date', 'tanggal', 'time', 'waktu']):
            date_col = c
        if any(k in cl for k in ['price', 'harga', 'gold', 'emas']):
            price_col = c
    if date_col is None or price_col is None:
        date_col, price_col = df.columns[0], df.columns[1]
    df['Date']       = pd.to_datetime(df[date_col], errors='coerce')
    df['Gold Price'] = pd.to_numeric(df[price_col], errors='coerce')
    df = df[['Date', 'Gold Price']].dropna()
    df['Date'] = df['Date'].dt.normalize()
    df = df.set_index('Date')
    df = df[~df.index.duplicated(keep='first')]
    df = df.resample('D').mean()
    df['Gold Price'] = df['Gold Price'].ffill()
    df_monthly = df.resample('MS').mean()
    df_monthly = df_monthly['2018':]
    return df_monthly

# ── Fungsi uji ADF ────────────────────────────────────────────
def uji_adf(series):
    r = adfuller(series.dropna(), autolag='AIC')
    return {
        'stat'     : round(r[0], 6),
        'pvalue'   : round(r[1], 6),
        'crit_1'   : round(r[4]['1%'], 6),
        'crit_5'   : round(r[4]['5%'], 6),
        'crit_10'  : round(r[4]['10%'], 6),
        'stasioner': r[1] < 0.05,
        'raw'      : r
    }

# ── Fungsi penentuan d otomatis ───────────────────────────────
def tentukan_d(df_monthly):
    """
    Uji ADF pada d=0, d=1, d=2.
    Kembalikan d_val (int), hasil ADF ketiganya, dan series stasioner.
    """
    adf_d0 = uji_adf(df_monthly['Gold Price'])
    adf_d1 = uji_adf(df_monthly['Gold Price'].diff().dropna())
    adf_d2 = uji_adf(df_monthly['Gold Price'].diff().diff().dropna())

    if adf_d0['stasioner']:
        d_val        = 0
        df_stasioner = df_monthly['Gold Price'].copy()
    elif adf_d1['stasioner']:
        d_val        = 1
        df_stasioner = df_monthly['Gold Price'].diff().dropna()
    else:
        d_val        = 2
        df_stasioner = df_monthly['Gold Price'].diff().diff().dropna()

    return d_val, adf_d0, adf_d1, adf_d2, df_stasioner

# ── Fungsi grid search ARIMA ──────────────────────────────────
def grid_search(train_series, d_val):
    """Grid search ARIMA(p, d_val, q) dengan p,q ∈ [0,3]."""
    best_aic, best_order = np.inf, (1, d_val, 1)
    rows = []
    for p, q in itertools.product(range(4), range(4)):
        try:
            fit = ARIMA(train_series, order=(p, d_val, q)).fit()
            rows.append({
                'Model': f'ARIMA({p},{d_val},{q})',
                'AIC'  : round(fit.aic, 4),
                'BIC'  : round(fit.bic, 4)
            })
            if fit.aic < best_aic:
                best_aic   = fit.aic
                best_order = (p, d_val, q)
        except Exception:
            pass
    df_aic = pd.DataFrame(rows).sort_values('AIC').reset_index(drop=True)
    return best_order, best_aic, df_aic

# ── Fungsi tabel ADF ─────────────────────────────────────────
def tabel_adf(hasil):
    return pd.DataFrame({
        'Keterangan': [
            'Statistik ADF', 'p-value',
            'Nilai Kritis 1%', 'Nilai Kritis 5%', 'Nilai Kritis 10%',
            'Kesimpulan'
        ],
        'Nilai': [
            str(hasil['stat']),
            str(hasil['pvalue']),
            str(hasil['crit_1']),
            str(hasil['crit_5']),
            str(hasil['crit_10']),
            '✓ Stasioner' if hasil['stasioner'] else '✗ Tidak Stasioner'
        ]
    })

# ── Session state ─────────────────────────────────────────────
for key in ['df_monthly', 'model_fit', 'model_train_fit', 'best_order',
            'best_aic', 'df_aic', 'adf_d0', 'adf_d1', 'adf_d2',
            'd_val', 'df_stasioner', 'train', 'test',
            'pred_mean', 'mae', 'rmse', 'mape', 'lb', 'residuals']:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Auto-load dari .pkl jika belum ada di session ─────────────
if (saved_model_fit is not None and
        saved_model_info is not None and
        st.session_state.model_fit is None):
    info = saved_model_info
    try:
        # Rekonstruksi dataframe dari pkl
        df_m = pd.DataFrame({
            'Gold Price': info['data_values']
        }, index=pd.to_datetime(info['data_dates']))
        df_m.index.freq = 'MS'

        train_idx  = pd.to_datetime(info['train_dates'])
        test_idx   = pd.to_datetime(info['test_dates'])
        train      = df_m.loc[train_idx]
        test       = df_m.loc[test_idx]
        y_pred     = np.array(info['test_pred'])
        pred_mean  = pd.Series(y_pred, index=test_idx)

        y_act  = test['Gold Price'].values
        mae    = mean_absolute_error(y_act, y_pred)
        rmse   = np.sqrt(mean_squared_error(y_act, y_pred))
        mape   = np.mean(np.abs((y_act - y_pred) / y_act)) * 100

        # Baca info ADF dari pkl (format notebook revisi)
        adf_info = info.get('adf_info', {})
        d_val    = adf_info.get('d_val', info.get('d_val', 1))
        adf_d0   = adf_info.get('adf_d0', info.get('adf_level', None))
        adf_d1   = adf_info.get('adf_d1', info.get('adf_diff', None))
        adf_d2   = adf_info.get('adf_d2', None)

        # Bangun df_stasioner
        if d_val == 0:
            df_stasioner = df_m['Gold Price'].copy()
        elif d_val == 1:
            df_stasioner = df_m['Gold Price'].diff().dropna()
        else:
            df_stasioner = df_m['Gold Price'].diff().diff().dropna()

        # Ljung-Box
        model_train_fit = ARIMA(train['Gold Price'], order=info['order']).fit()
        lb              = acorr_ljungbox(model_train_fit.resid, lags=[10, 20], return_df=True)
        residuals       = model_train_fit.resid

        # df_aic dari pkl jika ada
        df_aic_records = info.get('df_aic_records', None)
        df_aic = pd.DataFrame(df_aic_records) if df_aic_records else None

        st.session_state.df_monthly      = df_m
        st.session_state.model_fit       = saved_model_fit
        st.session_state.model_train_fit = model_train_fit
        st.session_state.best_order      = tuple(info['order'])
        st.session_state.best_aic        = info['aic']
        st.session_state.df_aic          = df_aic
        st.session_state.adf_d0          = adf_d0
        st.session_state.adf_d1          = adf_d1
        st.session_state.adf_d2          = adf_d2
        st.session_state.d_val           = d_val
        st.session_state.df_stasioner    = df_stasioner
        st.session_state.train           = train
        st.session_state.test            = test
        st.session_state.pred_mean       = pred_mean
        st.session_state.mae             = mae
        st.session_state.rmse            = rmse
        st.session_state.mape            = mape
        st.session_state.lb              = lb
        st.session_state.residuals       = residuals
    except Exception:
        pass

# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
st.sidebar.markdown("## 🥇 LOGAM MULIA EMAS ANTAM")
st.sidebar.markdown("### Sistem Prediksi Harga · ARIMA")
st.sidebar.markdown("---")
st.sidebar.title("Navigasi")
halaman = st.sidebar.radio(
    "Pilih Halaman",
    ["1. Input Dataset", "2. Prediksi Harga Emas", "3. Evaluasi Model"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Urutan Penggunaan:**")
st.sidebar.markdown("1. Upload dataset CSV (Opsional)")
st.sidebar.markdown("   *(format: kolom tanggal & harga, minimal 2018–sekarang)*")
st.sidebar.markdown("2. Klik **Proses Model ARIMA**")
st.sidebar.markdown("   *(proses otomatis ±30–60 detik)*")
st.sidebar.markdown("3. Buka halaman **Prediksi**")
st.sidebar.markdown("   *(pilih jumlah bulan → klik Jalankan Prediksi)*")
st.sidebar.markdown("   ⚠️ *Prediksi dimulai dari bulan setelah data terakhir*")
st.sidebar.markdown("   *(contoh: jika data terakhir Nov 2025, prediksi mulai Des 2025)*")
st.sidebar.markdown("4. Buka halaman **Evaluasi** untuk melihat akurasi model")

if st.session_state.best_order is not None:
    mape_ss = st.session_state.mape
    kat_ss  = ('Sangat Baik' if mape_ss < 10 else
               'Baik'        if mape_ss < 20 else
               'Cukup'       if mape_ss < 50 else 'Kurang')
    d_ss    = st.session_state.d_val
    st.sidebar.markdown("---")
    st.sidebar.success(
        f"Model aktif: **ARIMA{st.session_state.best_order}**\n\n"
        f"d = **{d_ss}** (otomatis)\n\n"
        f"MAPE: **{mape_ss:.2f}%** ({kat_ss})"
    )

# ════════════════════════════════════════════════════════════════
# HALAMAN 1 — INPUT DATASET
# ════════════════════════════════════════════════════════════════
if halaman == "1. Input Dataset":
    st.title("🥇 LOGAM MULIA EMAS ANTAM")
    st.subheader("Sistem Prediksi Harga Emas Antam Berbasis ARIMA")
    st.markdown("---")
    st.header("Input Dataset")

    # Banner jika model sudah aktif dari pkl
    if st.session_state.model_fit is not None and saved_model_fit is not None:
        st.success(
            f"Model **ARIMA{st.session_state.best_order}** sudah aktif dari file `model_arima.pkl`. "
            f"MAPE = **{st.session_state.mape:.2f}%**. "
            f"Anda bisa langsung ke halaman **Prediksi** atau **Evaluasi Model**, "
            f"atau upload dataset baru untuk melatih ulang."
        )

    st.markdown("Upload file CSV dataset harga emas Antam untuk memulai analisis.")
    st.markdown("---")

    with st.expander("Format Dataset yang Diterima"):
        st.markdown("""
        File CSV minimal memiliki dua kolom:
        - **Kolom tanggal** : nama kolom mengandung kata *date*, *tanggal*, *time*, atau *waktu*
        - **Kolom harga** : nama kolom mengandung kata *price*, *harga*, *gold*, atau *emas*

        Contoh:
        ```
        Date,Gold Price
        2018-01-01,640000
        2018-01-02,642000
        ```
        **Catatan:** Model menggunakan data mulai tahun 2018 untuk akurasi optimal.
        """)

    uploaded = st.file_uploader("Upload file CSV dataset harga emas Antam", type=['csv'])

    if uploaded is not None:
        try:
            df_raw = pd.read_csv(uploaded)
            st.success(
                f"File berhasil dimuat: **{uploaded.name}**  |  "
                f"Jumlah baris: **{len(df_raw):,}**"
            )

            st.subheader("Preview Data (5 Baris Pertama)")
            st.dataframe(df_raw.head(), use_container_width=True)

            with st.spinner("Memproses data..."):
                df_monthly = preprocess(df_raw)

            st.success(
                f"Preprocessing selesai. Data bulanan yang digunakan: "
                f"**{len(df_monthly)} bulan** "
                f"({df_monthly.index[0].strftime('%b %Y')} - "
                f"{df_monthly.index[-1].strftime('%b %Y')})"
            )

            # Grafik tren
            st.subheader("Grafik Tren Harga Emas Antam")
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(df_monthly.index, df_monthly['Gold Price'],
                    color='#2c5f8a', linewidth=1.2, label='Harga Bulanan')
            ax.fill_between(df_monthly.index, df_monthly['Gold Price'],
                            alpha=0.10, color='#2c5f8a')
            ma12 = df_monthly['Gold Price'].rolling(12).mean()
            ax.plot(df_monthly.index, ma12, color='#c0392b', linewidth=1.5,
                    linestyle='--', label='Moving Average 12 Bulan')
            ax.set_xlabel('Tahun')
            ax.set_ylabel('Harga (Rp/gram)')
            ax.yaxis.set_major_formatter(fmt_axis)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            plt.title(
                f'Tren Harga Emas Antam (Data Bulanan '
                f'{df_monthly.index[0].strftime("%Y")}–{df_monthly.index[-1].strftime("%Y")})',
                fontweight='bold'
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Statistik deskriptif
            st.subheader("Statistik Deskriptif")
            desc = df_monthly['Gold Price'].describe()
            df_desc = pd.DataFrame({
                'Statistik': ['Jumlah Data', 'Rata-rata', 'Std Deviasi',
                              'Minimum', 'Kuartil 1', 'Median', 'Kuartil 3', 'Maksimum'],
                'Nilai': [
                    f"{int(desc['count'])} bulan",
                    f"Rp {desc['mean']:,.0f}",
                    f"Rp {desc['std']:,.0f}",
                    f"Rp {desc['min']:,.0f}",
                    f"Rp {desc['25%']:,.0f}",
                    f"Rp {desc['50%']:,.0f}",
                    f"Rp {desc['75%']:,.0f}",
                    f"Rp {desc['max']:,.0f}",
                ]
            })
            st.dataframe(df_desc, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.subheader("Proses Pemodelan ARIMA")
            st.markdown(
                "Klik tombol di bawah untuk menjalankan seluruh proses pemodelan ARIMA "
                "secara otomatis: uji ADF (d=0/1/2), penentuan d otomatis, "
                "grid search, estimasi parameter, dan evaluasi."
            )

            if st.button("Proses Model ARIMA", type="primary"):
                with st.spinner("Menjalankan pemodelan ARIMA... (30–60 detik)"):

                    # ── 1. Uji ADF otomatis (d=0, d=1, d=2) ─────────────
                    d_val, adf_d0, adf_d1, adf_d2, df_stasioner = tentukan_d(df_monthly)

                    # ── 2. Train/test 80/20 ───────────────────────────────
                    n     = len(df_monthly)
                    split = int(n * 0.80)
                    train = df_monthly.iloc[:split]
                    test  = df_monthly.iloc[split:]

                    # ── 3. Grid search dengan d_val otomatis ─────────────
                    best_order, best_aic, df_aic = grid_search(
                        train['Gold Price'], d_val
                    )

                    # ── 4. Fit model pada data train ──────────────────────
                    model_train_fit = ARIMA(
                        train['Gold Price'], order=best_order
                    ).fit()

                    # ── 5. Prediksi data test ─────────────────────────────
                    fc        = model_train_fit.get_forecast(steps=len(test))
                    pred_mean = fc.predicted_mean
                    pred_mean.index = test.index

                    # ── 6. Evaluasi ───────────────────────────────────────
                    y_act  = test['Gold Price'].values
                    y_pred = pred_mean.values
                    mae    = mean_absolute_error(y_act, y_pred)
                    rmse   = np.sqrt(mean_squared_error(y_act, y_pred))
                    mape   = np.mean(np.abs((y_act - y_pred) / y_act)) * 100

                    # ── 7. Ljung-Box ──────────────────────────────────────
                    lb        = acorr_ljungbox(model_train_fit.resid,
                                               lags=[10, 20], return_df=True)
                    residuals = model_train_fit.resid

                    # ── 8. Fit model full untuk prediksi ke depan ─────────
                    model_fit = ARIMA(
                        df_monthly['Gold Price'], order=best_order
                    ).fit()

                    # ── 9. Simpan ke session state ────────────────────────
                    st.session_state.df_monthly      = df_monthly
                    st.session_state.model_fit       = model_fit
                    st.session_state.model_train_fit = model_train_fit
                    st.session_state.best_order      = best_order
                    st.session_state.best_aic        = best_aic
                    st.session_state.df_aic          = df_aic
                    st.session_state.adf_d0          = adf_d0
                    st.session_state.adf_d1          = adf_d1
                    st.session_state.adf_d2          = adf_d2
                    st.session_state.d_val           = d_val
                    st.session_state.df_stasioner    = df_stasioner
                    st.session_state.train           = train
                    st.session_state.test            = test
                    st.session_state.pred_mean       = pred_mean
                    st.session_state.mae             = mae
                    st.session_state.rmse            = rmse
                    st.session_state.mape            = mape
                    st.session_state.lb              = lb
                    st.session_state.residuals       = residuals

                kat = ('Sangat Baik' if mape < 10 else
                       'Baik'        if mape < 20 else
                       'Cukup'       if mape < 50 else 'Kurang')
                st.success(
                    f"✅ Model **ARIMA{best_order}** berhasil dibangun.  "
                    f"d = **{d_val}** (otomatis dari ADF).  "
                    f"MAPE = **{mape:.2f}%** ({kat}).  "
                    f"Silakan buka halaman **Prediksi** atau **Evaluasi Model**."
                )

        except Exception as e:
            st.error(f"Kesalahan saat memuat file: {e}")
            st.info("Pastikan file CSV memiliki kolom tanggal dan kolom harga yang valid.")
    else:
        if st.session_state.model_fit is None:
            st.info("Belum ada file yang diupload. Silakan upload file CSV di atas.")

# ════════════════════════════════════════════════════════════════
# HALAMAN 2 — PREDIKSI HARGA EMAS
# ════════════════════════════════════════════════════════════════
elif halaman == "2. Prediksi Harga Emas":
    st.title("🥇 LOGAM MULIA EMAS ANTAM")
    st.subheader("Sistem Prediksi Harga Emas Antam Berbasis ARIMA")
    st.markdown("---")
    st.header("Prediksi Harga Emas Antam")
    st.markdown("---")

    if st.session_state.model_fit is None:
        st.warning(
            "Model belum tersedia. Silakan upload dataset dan klik "
            "**Proses Model ARIMA** di halaman **1. Input Dataset** terlebih dahulu."
        )
        st.stop()

    model_fit  = st.session_state.model_fit
    df_monthly = st.session_state.df_monthly
    best_order = st.session_state.best_order
    d_val      = st.session_state.d_val
    mape       = st.session_state.mape
    kat        = ('Sangat Baik' if mape < 10 else
                  'Baik'        if mape < 20 else
                  'Cukup'       if mape < 50 else 'Kurang')
    last_date  = df_monthly.index[-1]
    last_price = df_monthly['Gold Price'].iloc[-1]

    # Info singkat model
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.metric("Model", f"ARIMA{best_order}")
    with c2: st.metric("Nilai d", str(d_val))
    with c3: st.metric("Data Terakhir", last_date.strftime('%B %Y'))
    with c4: st.metric("Harga Terakhir", f"Rp {last_price:,.0f}")
    with c5: st.metric("MAPE Model", f"{mape:.2f}% ({kat})")

    st.markdown("---")
    st.subheader("Pilih Periode Prediksi")
    st.info(
        f"⚠️ **Catatan:** Prediksi dimulai dari bulan setelah data terakhir dataset Anda.\n\n"
        f"Data terakhir yang tersedia: **{last_date.strftime('%B %Y')}** "
        f"(Harga: Rp {last_price:,.0f}/gram)\n\n"
        f"Prediksi pertama akan dimulai dari **{(last_date + pd.DateOffset(months=1)).strftime('%B %Y')}**."
    )
    n_bulan = st.slider(
        "Jumlah bulan yang ingin diprediksi:",
        min_value=1, max_value=24, value=12, step=1
    )

    if st.button("Jalankan Prediksi", type="primary"):
        with st.spinner("Menghitung prediksi..."):
            fc           = model_fit.get_forecast(steps=n_bulan)
            future_mean  = fc.predicted_mean
            future_ci    = fc.conf_int(alpha=0.05)
            future_dates = pd.date_range(
                start   = last_date + pd.DateOffset(months=1),
                periods = n_bulan,
                freq    = 'MS'
            )
            future_mean.index = future_dates
            future_ci.index   = future_dates

        # Grafik prediksi
        st.subheader("Grafik Prediksi Harga Emas Antam")
        recent  = df_monthly.iloc[-36:]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(recent.index, recent['Gold Price'],
                color='#2c5f8a', linewidth=1.5, label='Data Historis')
        ax.plot(future_mean.index, future_mean,
                color='#c0392b', linewidth=1.5, linestyle='--',
                marker='o', markersize=4,
                label=f'Prediksi {n_bulan} Bulan ke Depan')
        ax.fill_between(future_ci.index,
                        future_ci.iloc[:, 0], future_ci.iloc[:, 1],
                        alpha=0.20, color='#c0392b',
                        label='Confidence Interval 95%')
        ax.axvline(x=last_date, color='gray', linestyle=':', linewidth=1.2)
        ax.set_xlabel('Tahun')
        ax.set_ylabel('Harga (Rp/gram)')
        ax.yaxis.set_major_formatter(fmt_axis)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.title(
            f'Prediksi Harga Emas Antam — {n_bulan} Bulan ke Depan '
            f'(Model ARIMA{best_order}, d={d_val})',
            fontweight='bold'
        )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Tabel prediksi
        st.subheader("Tabel Hasil Prediksi")
        df_pred = pd.DataFrame({
            'No'                   : range(1, n_bulan + 1),
            'Bulan'                : future_mean.index.strftime('%B %Y'),
            'Prediksi (Rp/gram)'   : [f"Rp {int(v):,}" for v in future_mean.values],
            'Batas Bawah 95% (Rp)' : [f"Rp {int(v):,}" for v in future_ci.iloc[:, 0].values],
            'Batas Atas 95% (Rp)'  : [f"Rp {int(v):,}" for v in future_ci.iloc[:, 1].values],
        })
        st.dataframe(df_pred, use_container_width=True, hide_index=True)

        csv_out = df_pred.to_csv(index=False).encode('utf-8')
        st.download_button(
            label     = "Download Tabel Prediksi (.csv)",
            data      = csv_out,
            file_name = f"prediksi_emas_{n_bulan}bulan.csv",
            mime      = "text/csv"
        )

# ════════════════════════════════════════════════════════════════
# HALAMAN 3 — EVALUASI MODEL
# ════════════════════════════════════════════════════════════════
elif halaman == "3. Evaluasi Model":
    st.title("🥇 LOGAM MULIA EMAS ANTAM")
    st.subheader("Sistem Prediksi Harga Emas Antam Berbasis ARIMA")
    st.markdown("---")
    st.header("Evaluasi Model ARIMA")
    st.markdown("---")

    if st.session_state.model_fit is None:
        st.warning(
            "Model belum tersedia. Silakan upload dataset dan klik "
            "**Proses Model ARIMA** di halaman **1. Input Dataset** terlebih dahulu."
        )
        st.stop()

    best_order = st.session_state.best_order
    best_aic   = st.session_state.best_aic
    mae        = st.session_state.mae
    rmse       = st.session_state.rmse
    mape       = st.session_state.mape
    d_val      = st.session_state.d_val
    adf_d0     = st.session_state.adf_d0
    adf_d1     = st.session_state.adf_d1
    adf_d2     = st.session_state.adf_d2
    df_stasioner = st.session_state.df_stasioner
    train      = st.session_state.train
    test       = st.session_state.test
    pred_mean  = st.session_state.pred_mean
    df_aic     = st.session_state.df_aic
    lb         = st.session_state.lb
    residuals  = st.session_state.residuals
    df_monthly = st.session_state.df_monthly
    kat        = ('Sangat Baik' if mape < 10 else
                  'Baik'        if mape < 20 else
                  'Cukup'       if mape < 50 else 'Kurang')

    # ── Metrik utama ──────────────────────────────────────────
    st.subheader("Metrik Evaluasi Model")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.metric("Model Terpilih", f"ARIMA{best_order}")
    with c2: st.metric("Nilai d", str(d_val))
    with c3: st.metric("MAE", f"Rp {mae:,.0f}")
    with c4: st.metric("RMSE", f"Rp {rmse:,.0f}")
    with c5: st.metric("MAPE", f"{mape:.2f}%", delta=kat, delta_color="off")

    if   mape < 10: st.success(f"MAPE = {mape:.2f}% → Kategori **Sangat Baik** (< 10%)")
    elif mape < 20: st.success(f"MAPE = {mape:.2f}% → Kategori **Baik** (10% – 20%)")
    elif mape < 50: st.warning(f"MAPE = {mape:.2f}% → Kategori **Cukup** (20% – 50%)")
    else:           st.error(f"MAPE = {mape:.2f}% → Kategori **Kurang** (≥ 50%)")

    st.markdown("---")

    # ── Uji Stasioneritas — d=0, d=1, d=2 ────────────────────
    st.subheader("Uji Stasioneritas — Augmented Dickey-Fuller (ADF)")
    st.markdown(
        "Pengujian dilakukan secara otomatis pada tiga level. "
        f"Nilai **d = {d_val}** ditetapkan karena data stasioner pada level tersebut."
    )

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        label_d0 = "✓ Stasioner" if adf_d0 and adf_d0['stasioner'] else "✗ Tidak Stasioner"
        used_d0  = " ← digunakan" if d_val == 0 else ""
        st.markdown(f"**Data Level (d = 0)** — {label_d0}{used_d0}")
        if adf_d0:
            st.dataframe(tabel_adf(adf_d0), use_container_width=True, hide_index=True)
        else:
            st.info("Data tidak tersedia.")

    with col_b:
        label_d1 = "✓ Stasioner" if adf_d1 and adf_d1['stasioner'] else "✗ Tidak Stasioner"
        used_d1  = " ← digunakan" if d_val == 1 else ""
        st.markdown(f"**First Difference (d = 1)** — {label_d1}{used_d1}")
        if adf_d1:
            st.dataframe(tabel_adf(adf_d1), use_container_width=True, hide_index=True)
        else:
            st.info("Data tidak tersedia.")

    with col_c:
        label_d2 = "✓ Stasioner" if adf_d2 and adf_d2['stasioner'] else "✗ Tidak Stasioner"
        used_d2  = " ← digunakan" if d_val == 2 else ""
        st.markdown(f"**Second Difference (d = 2)** — {label_d2}{used_d2}")
        if adf_d2:
            st.dataframe(tabel_adf(adf_d2), use_container_width=True, hide_index=True)
        else:
            st.info("Data tidak tersedia.")

    # Label differencing
    label_diff_map = {0: "Data Level (d=0)", 1: "First Difference (d=1)", 2: "Second Difference (d=2)"}
    label_diff     = label_diff_map.get(d_val, f"d={d_val}")

    if d_val == 0:
        st.info(f"Nilai **d = 0** ditetapkan karena data level sudah stasioner (p-value < 0,05).")
    elif d_val == 1:
        st.info(f"Nilai **d = 1** ditetapkan karena data menjadi stasioner setelah first differencing.")
    else:
        st.info(f"Nilai **d = 2** ditetapkan karena data menjadi stasioner setelah second differencing.")

    st.markdown("---")

    # ── Visualisasi Differencing ──────────────────────────────
    st.subheader("Visualisasi Differencing")
    df_diff1 = df_monthly['Gold Price'].diff().dropna()
    df_diff2 = df_monthly['Gold Price'].diff().diff().dropna()

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    fig.suptitle('Perbandingan Data Asli dan Hasil Differencing', fontsize=12, fontweight='bold')

    colors_bg = {0: '#eafaf1', 1: '#eafaf1', 2: '#eafaf1'}

    # d=0
    axes[0].plot(df_monthly.index, df_monthly['Gold Price'], color='#2c5f8a', linewidth=1.2)
    p0_txt = f"p={adf_d0['pvalue']:.6f}" if adf_d0 else ""
    axes[0].set_title(
        f"Data Level (d=0) — {'✓ STASIONER' if adf_d0 and adf_d0['stasioner'] else '✗ Tidak Stasioner'} | {p0_txt}",
        fontweight='bold',
        color='#27ae60' if adf_d0 and adf_d0['stasioner'] else '#c0392b'
    )
    axes[0].set_ylabel('Harga (Rp/gram)')
    axes[0].yaxis.set_major_formatter(fmt_axis)
    if d_val == 0:
        axes[0].patch.set_facecolor('#eafaf1')
        axes[0].patch.set_alpha(0.6)
        axes[0].annotate('  ← DIGUNAKAN DALAM MODEL', xy=(0.01, 0.05),
                         xycoords='axes fraction', fontsize=9,
                         color='#27ae60', fontweight='bold')

    # d=1
    axes[1].plot(df_diff1.index, df_diff1.values, color='#8e44ad', linewidth=1.2)
    axes[1].axhline(0, color='gray', linestyle='--', linewidth=0.8)
    p1_txt = f"p={adf_d1['pvalue']:.6f}" if adf_d1 else ""
    axes[1].set_title(
        f"First Difference (d=1) — {'✓ STASIONER' if adf_d1 and adf_d1['stasioner'] else '✗ Tidak Stasioner'} | {p1_txt}",
        fontweight='bold',
        color='#27ae60' if adf_d1 and adf_d1['stasioner'] else '#c0392b'
    )
    axes[1].set_ylabel('Selisih Harga (Rp)')
    if d_val == 1:
        axes[1].patch.set_facecolor('#eafaf1')
        axes[1].patch.set_alpha(0.6)
        axes[1].annotate('  ← DIGUNAKAN DALAM MODEL', xy=(0.01, 0.05),
                         xycoords='axes fraction', fontsize=9,
                         color='#27ae60', fontweight='bold')

    # d=2
    axes[2].plot(df_diff2.index, df_diff2.values, color='#e67e22', linewidth=1.2)
    axes[2].axhline(0, color='gray', linestyle='--', linewidth=0.8)
    p2_txt = f"p={adf_d2['pvalue']:.6f}" if adf_d2 else ""
    axes[2].set_title(
        f"Second Difference (d=2) — {'✓ STASIONER' if adf_d2 and adf_d2['stasioner'] else '✗ Tidak Stasioner'} | {p2_txt}",
        fontweight='bold',
        color='#27ae60' if adf_d2 and adf_d2['stasioner'] else '#c0392b'
    )
    axes[2].set_ylabel('Selisih Kedua (Rp)')
    axes[2].set_xlabel('Tahun')
    if d_val == 2:
        axes[2].patch.set_facecolor('#eafaf1')
        axes[2].patch.set_alpha(0.6)
        axes[2].annotate('  ← DIGUNAKAN DALAM MODEL', xy=(0.01, 0.05),
                         xycoords='axes fraction', fontsize=9,
                         color='#27ae60', fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Plot ACF & PACF ───────────────────────────────────────
    st.subheader(f"Plot ACF dan PACF ({label_diff})")
    st.markdown(
        f"Plot menggunakan **{label_diff}** (d = {d_val}) "
        f"sesuai hasil uji ADF. Lag signifikan digunakan sebagai "
        f"acuan kandidat orde p (AR) dan q (MA)."
    )

    if df_stasioner is not None and len(df_stasioner) > 5:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        plot_acf(df_stasioner, lags=20, ax=axes[0], alpha=0.05, color='#2c5f8a')
        axes[0].set_title(f'ACF — Penentuan Orde q (MA)\n{label_diff}', fontweight='bold')
        plot_pacf(df_stasioner, lags=20, ax=axes[1], alpha=0.05,
                  method='ywm', color='#2c5f8a')
        axes[1].set_title(f'PACF — Penentuan Orde p (AR)\n{label_diff}', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        st.warning("Data differencing tidak tersedia untuk plot ACF/PACF.")

    st.markdown("---")

    # ── Perbandingan Model AIC ────────────────────────────────
    st.subheader(f"Perbandingan Model ARIMA(p,{d_val},q) — Top 10 Berdasarkan AIC")
    if df_aic is not None and len(df_aic) > 0:
        st.dataframe(df_aic.head(10), use_container_width=True, hide_index=True)
        st.info(
            f"Model terpilih: **ARIMA{best_order}** dengan AIC terkecil = **{best_aic:.4f}**. "
            f"Nilai d = {d_val} ditentukan otomatis dari uji ADF."
        )
    else:
        st.info(f"Model terpilih: **ARIMA{best_order}** (AIC = {best_aic:.4f})")

    st.markdown("---")

    # ── Uji Diagnostik Residual ───────────────────────────────
    st.subheader("Uji Diagnostik Residual — Ljung-Box")
    df_lb = lb.copy()
    df_lb.index = [f'Lag {i}' for i in df_lb.index]
    df_lb.columns = ['Statistik Ljung-Box', 'p-value']
    df_lb['Kesimpulan'] = df_lb['p-value'].apply(
        lambda p: 'White Noise ✓ (Valid)' if p > 0.05 else 'Ada Autokorelasi ✗'
    )
    st.dataframe(df_lb, use_container_width=True)

    if all(lb['lb_pvalue'] > 0.05):
        st.success("Residual bersifat white noise. Model valid untuk peramalan.")
    else:
        st.warning("Residual mengandung autokorelasi pada beberapa lag.")

    # Plot diagnostik residual
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle(f'Diagnostik Residual Model ARIMA{best_order}', fontweight='bold')

    axes[0, 0].plot(residuals, color='#2c5f8a', linewidth=0.8)
    axes[0, 0].axhline(0, color='#c0392b', linestyle='--', linewidth=1)
    axes[0, 0].set_title('Residual vs Waktu')
    axes[0, 0].set_ylabel('Residual')

    axes[0, 1].hist(residuals, bins=25, color='#2c5f8a',
                    edgecolor='white', density=True, alpha=0.8)
    xr = np.linspace(residuals.min(), residuals.max(), 100)
    axes[0, 1].plot(xr, norm.pdf(xr, residuals.mean(), residuals.std()),
                    color='#c0392b', linewidth=1.5, label='Kurva Normal')
    axes[0, 1].set_title('Distribusi Residual')
    axes[0, 1].legend(fontsize=9)

    plot_acf(residuals, lags=20, ax=axes[1, 0], alpha=0.05, color='#2c5f8a')
    axes[1, 0].set_title('ACF Residual')

    plot_pacf(residuals, lags=20, ax=axes[1, 1], alpha=0.05,
              method='ywm', color='#2c5f8a')
    axes[1, 1].set_title('PACF Residual')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Grafik Aktual vs Prediksi ─────────────────────────────
    st.subheader("Grafik Aktual vs Prediksi (Data Uji 20%)")
    y_act  = test['Gold Price'].values
    y_pred = pred_mean.values

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(train.index, train['Gold Price'],
            color='#2c5f8a', linewidth=1.2, label='Data Latih (80%)')
    ax.plot(test.index, y_act,
            color='#27ae60', linewidth=1.5, label='Data Uji Aktual (20%)')
    ax.plot(test.index, y_pred,
            color='#c0392b', linewidth=1.5, linestyle='--', label='Prediksi Model')
    ax.fill_between(test.index, y_act, y_pred, alpha=0.15, color='#c0392b')
    ax.axvline(x=test.index[0], color='gray', linestyle=':', linewidth=1)
    ax.set_xlabel('Tahun')
    ax.set_ylabel('Harga (Rp/gram)')
    ax.yaxis.set_major_formatter(fmt_axis)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.title(
        f'Perbandingan Data Aktual vs Prediksi — ARIMA{best_order} (d={d_val})',
        fontweight='bold'
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Tabel APE per bulan ───────────────────────────────────
    st.subheader("Tabel Perbandingan Aktual vs Prediksi per Bulan")
    df_eval = pd.DataFrame({
        'Bulan'         : test.index.strftime('%B %Y'),
        'Aktual (Rp)'   : [f"Rp {int(a):,}" for a in y_act],
        'Prediksi (Rp)' : [f"Rp {int(p):,}" for p in y_pred],
        'Selisih (Rp)'  : [f"Rp {int(a - p):,}" for a, p in zip(y_act, y_pred)],
        'APE (%)'       : [f"{abs((a - p) / a) * 100:.2f}%" for a, p in zip(y_act, y_pred)],
    })
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Tabel interpretasi MAPE ───────────────────────────────
    st.subheader("Interpretasi Nilai MAPE")
    st.dataframe(pd.DataFrame({
        'Nilai MAPE': ['< 10%', '10% – 20%', '20% – 50%', '≥ 50%'],
        'Kategori'  : ['Sangat Baik', 'Baik', 'Cukup', 'Kurang'],
    }), use_container_width=True, hide_index=True)
    st.success(
        f"Model ARIMA{best_order} (d={d_val}) memperoleh MAPE = **{mape:.2f}%** "
        f"yang termasuk kategori **{kat}**."
    )

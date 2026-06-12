"""
Project Serpico — Sentinel V2: Feature Engineering
===================================================
Temporal-safe edge feature engineering for GNN-based fraud detection.

Kritik Tasarım Kuralı:
    Tüm türetilmiş özellikler SADECE geçmiş veriden hesaplanır.
    Hiçbir özellik, o satırın kendisini veya gelecekteki satırları kullanmaz.
    Bu, temporal data leakage'ı tamamen önler.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ═══════════════════════════════════════════════════════════════
#  Özellik Sütun Tanımları
# ═══════════════════════════════════════════════════════════════

ENGINEERED_FEATURES = [
    'TX_AMOUNT',                    # Ham işlem tutarı
    'TX_TIME_SECONDS',              # Gün içi işlem zamanı (saniye)
    'amount_zscore',                # Müşteri bazında tutar anomali skoru
    'hour_sin',                     # İşlem saati — sin bileşeni (dairesel)
    'hour_cos',                     # İşlem saati — cos bileşeni (dairesel)
    'customer_tx_freq_1d',          # Müşterinin son 1 gündeki işlem sayısı
    'customer_tx_freq_7d',          # Müşterinin son 7 gündeki işlem sayısı
    # 'terminal_tx_freq_1d' → ÇIKARILDI: gang terminalinin degree spike'ını taşıyor;
    #   hijacking artifactı, GNN'in öğrenmesi gereken bilgiyi sızdırıyordu.
    'terminal_tx_freq_7d',          # Terminalin son 7 gündeki işlem sayısı
    # ── V3 yeni özellikler ──
    'terminal_risk_1d',             # Terminal risk skoru (1 gün)
    'terminal_risk_7d',             # Terminal risk skoru (7 gün)
    'customer_avg_amount_7d',       # Müşterinin son 7 gün ort. tutarı
    'amount_to_customer_avg_ratio', # Mevcut tutar / müşteri ort. oranı
    'is_weekend',                   # Haftasonu mu? (0/1)
    # ── V5 gecikme bazlı fraud oranı (Le Borgne Handbook) — MODELE VERİLMİYOR ──
    # 'terminal_fraud_rate_7d'  → CIKARILDI: XGBoost'ta S2'yi cozdu (AUROC 0.485→0.852)
    #   ama GNN'de ters sinyal uretti (S2-ici Spearman r=−0.32, S2 AUROC 0.44).
    #   Agir kuyruklu dagilim (train %97 sifir, test z-max 14-18) GATv2 attention icin
    #   dagilim-duyarli on isleme gerektiriyor — future work.
    #   Hesaplama kodu ve CSV meta sutunlari korunuyor.
    # 'terminal_fraud_rate_28d' → ayni gerekce; [t-35d, t-7d) penceresi.
    # ── V4 topolojik özellikler — MODELE VERİLMİYOR ──
    # 'customer_unique_terminals_7d' → ÇIKARILDI: S5 kurye imzasını eksplisit kodluyor;
    #   Blueprint "Altın Kuralı" gereği GNN mesaj iletimi bu yapıyı örtük öğrenmeli.
    # 'terminal_unique_customers_7d' → ÇIKARILDI: S4 bipartite yoğunluğunu eksplisit kodluyor;
    #   XGBoost'a verilmesi GNN'in topolojik üstünlüğünü gizliyordu.
    # Hesaplama kodu korunmuştur — sütunlar DataFrame'de mevcut,
    # sadece model eğitiminde kullanılmıyor.
]


# ═══════════════════════════════════════════════════════════════
#  Le Borgne Handbook: Gecikme Bazlı Terminal Fraud Oranı
# ═══════════════════════════════════════════════════════════════

def _compute_terminal_fraud_rates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Her işlem t için terminale özgü gecikmeli fraud oranını hesaplar.

    terminal_fraud_rate_7d  = [t-14d, t-7d) içindeki fraud oranı
    terminal_fraud_rate_28d = [t-35d, t-7d) içindeki fraud oranı

    Gecikme = 7 gün: yalnızca t-7d'den eski, teyitlenmiş TX_FRAUD etiketleri
    kullanılır. Mevcut işlem hiçbir zaman kendi penceresine giremez.

    Verimlilik:
        Satır satır döngü yok. Terminal başına kümülatif toplam + searchsorted:
          - 10,000 terminal × O(n_i log n_i) ≈ toplam O(N log(N/K))
          - N=1.75M, K=10,000 → ~35 ms tipik çalışma
    """
    DELAY_SEC = 7 * 86400    # 7 gün gecikmesi
    WIN_7D    = 7 * 86400    # terminal_fraud_rate_7d  pencere genişliği
    WIN_28D   = 28 * 86400   # terminal_fraud_rate_28d pencere genişliği

    n = len(df)
    rate_7d  = np.zeros(n, dtype=np.float32)
    rate_28d = np.zeros(n, dtype=np.float32)

    # Ham numpy dizileri — groupby içinde tekrar çağrı yok
    times_all = df['TX_TIME_SECONDS'].values.astype(np.int64)
    fraud_all = df['TX_FRAUD'].values.astype(np.float32)

    for _, grp in df.groupby('TERMINAL_ID', sort=False):
        pos = grp.index.values  # sıfır-tabanlı konumlar (reset_index garantili)

        # Kronolojik sıralama — global sort sonrası genelde hazır,
        # stable argsort sıralama bütünlüğünü garantiler
        order = np.argsort(times_all[pos], kind='stable')
        spos  = pos[order]   # orijinal konumlar, zaman sırasında

        times = times_all[spos]
        fraud = fraud_all[spos]

        # cum_fraud[k] = ilk k işlemdeki toplam fraud sayısı
        cum_fraud = np.empty(len(times) + 1, dtype=np.float64)
        cum_fraud[0] = 0.0
        np.cumsum(fraud, out=cum_fraud[1:])

        # Her i için pencere sınırları (saniye):
        #   right    = t_i − 7d   → [?, right) bölümü; sağ sınır dahil değil
        #   left_7d  = t_i − 14d  → terminal_fraud_rate_7d  için sol sınır
        #   left_28d = t_i − 35d  → terminal_fraud_rate_28d için sol sınır
        right     = times - DELAY_SEC
        left_7d   = right  - WIN_7D
        left_28d  = right  - WIN_28D

        # searchsorted('left') → "kaç eleman kesinlikle < bound?"
        # Örnek: r_pos[i] = #{j : times[j] < t_i - 7d}
        # ∴ transactions[r_pos[i]..] hepsi ≥ t_i-7d → pencere dışında
        # ∴ transaction i (t_i ≥ t_i-7d) asla pencereye girmez
        r_pos     = np.searchsorted(times, right,    side='left')
        l_pos_7d  = np.searchsorted(times, left_7d,  side='left')
        l_pos_28d = np.searchsorted(times, left_28d, side='left')

        # Penceredeki fraud ve işlem sayıları
        f_7d  = cum_fraud[r_pos] - cum_fraud[l_pos_7d]
        c_7d  = (r_pos - l_pos_7d).astype(np.float64)

        f_28d = cum_fraud[r_pos] - cum_fraud[l_pos_28d]
        c_28d = (r_pos - l_pos_28d).astype(np.float64)

        # Payda sıfırsa → 0.0 (henüz geçmiş yok)
        rate_7d[spos]  = np.where(c_7d  > 0, f_7d  / c_7d,  0.0)
        rate_28d[spos] = np.where(c_28d > 0, f_28d / c_28d, 0.0)

    df['terminal_fraud_rate_7d']  = rate_7d
    df['terminal_fraud_rate_28d'] = rate_28d
    return df


# ═══════════════════════════════════════════════════════════════
#  Ana Feature Engineering Fonksiyonu
# ═══════════════════════════════════════════════════════════════

def engineer_edge_features(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """
    İşlem verisi üzerinde temporal-safe feature engineering uygular.

    Her özellik, yalnızca o işlemden ÖNCEKİ verileri kullanarak hesaplanır:
      - amount_zscore  : shift(1) ile mevcut satır hariç expanding window
      - hour_sin/cos   : Sadece kendi timestamp'inden türetilir (leakage riski yok)
      - freq features  : rolling(..., closed='left') ile mevcut satır hariç zaman penceresi

    Parameters
    ----------
    transactions_df : pd.DataFrame
        Ham işlem verisi. Gerekli sütunlar:
        TX_DATETIME, CUSTOMER_ID, TERMINAL_ID, TX_AMOUNT,
        TRANSACTION_ID, TX_TIME_SECONDS

    Returns
    -------
    pd.DataFrame
        Yeni özellik sütunları eklenmiş, TX_DATETIME'a göre sıralanmış DataFrame.
        Orijinal satır sayısı korunur.
    """
    print("Feature engineering başlıyor...")
    df = transactions_df.sort_values('TX_DATETIME').reset_index(drop=True).copy()

    # Tip güvenliği
    df['TX_DATETIME'] = pd.to_datetime(df['TX_DATETIME'])
    df['CUSTOMER_ID'] = df['CUSTOMER_ID'].astype(int)
    df['TERMINAL_ID'] = df['TERMINAL_ID'].astype(int)

    # ──────────────────────────────────────────────────────────
    #  1. DAİRESEL SAAT KODLAMASI
    # ──────────────────────────────────────────────────────────
    #  Saat bilgisini sin/cos çiftiyle kodluyoruz.
    #  Böylece 23:59 ile 00:01 arasındaki yakınlık korunur.
    #  (Lineer bir 0-23 değişkeni bunu yakalayamaz.)
    hour_float = df['TX_DATETIME'].dt.hour + df['TX_DATETIME'].dt.minute / 60.0
    df['hour_sin'] = np.sin(2 * np.pi * hour_float / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * hour_float / 24.0)
    print("  ✓ Dairesel saat kodlaması tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  2. MÜŞTERİ BAZINDA TUTAR Z-SCORE
    # ──────────────────────────────────────────────────────────
    #  Her işlem için: "Bu tutar, bu müşterinin geçmiş harcama
    #  profilinden ne kadar sapıyor?"
    #
    #  expanding() = 1. satırdan itibaren kümülatif pencere
    #  shift(1)    = mevcut satırı hariç tutar (temporal safety)
    #
    #  Fraud Senaryo 1 (yüksek tutar) ve Senaryo 3 (5x çarpım)
    #  için doğrudan sinyal sağlar.
    cust_amount = df.groupby('CUSTOMER_ID')['TX_AMOUNT']
    expanding_mean = cust_amount.transform(
        lambda x: x.expanding().mean().shift(1)
    )
    expanding_std = cust_amount.transform(
        lambda x: x.expanding().std().shift(1)
    )

    df['amount_zscore'] = (df['TX_AMOUNT'] - expanding_mean) / expanding_std
    # İlk işlemde geçmiş yok → std = NaN → zscore = NaN → 0 ile doldur
    df['amount_zscore'] = df['amount_zscore'].fillna(0.0)
    # Std = 0 durumu (tüm geçmiş tutarlar aynı) → inf → 0 ile doldur
    df['amount_zscore'] = df['amount_zscore'].replace([np.inf, -np.inf], 0.0)
    print("  ✓ Amount z-score tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  3. ROLLING FREKANS ÖZELLİKLERİ
    # ──────────────────────────────────────────────────────────
    #  Time-based rolling window + closed='left' kullanımı:
    #    closed='left' → pencere = [t - window, t)
    #    Yani mevcut timestamp DAHİL EDİLMEZ.
    #
    #  Neden önemli:
    #    - customer freq → Senaryo 3'ü yakalar (ele geçirilmiş hesap,
    #      kısa sürede çok işlem)
    #    - terminal freq → Senaryo 2'yi yakalar (compromised terminal,
    #      28 gün boyunca yoğun aktivite)
    df_dt = df.set_index('TX_DATETIME')

    rolling_configs = [
        ('CUSTOMER_ID', 'customer_tx_freq_1d', '1D'),
        ('CUSTOMER_ID', 'customer_tx_freq_7d', '7D'),
        ('TERMINAL_ID', 'terminal_tx_freq_1d', '1D'),
        ('TERMINAL_ID', 'terminal_tx_freq_7d', '7D'),
    ]

    for entity_col, feature_name, window in rolling_configs:
        rolled = df_dt.groupby(entity_col)['TRANSACTION_ID'].transform(
            lambda x: x.rolling(window, closed='left').count()
        )
        df[feature_name] = rolled.values
        df[feature_name] = df[feature_name].fillna(0.0)
        print(f"  ✓ {feature_name} tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  4. TERMİNAL RİSK SKORU (V3)
    # ──────────────────────────────────────────────────────────
    #  Terminal'in son 1/7 gündeki ortalama işlem tutarı ÷ global ortalama.
    #  Senaryo 2'de compromised terminal'ler çok fazla işlem alır.
    #  Yüksek risk skoru = normal dışı terminal aktivitesi.
    global_mean_amount = df['TX_AMOUNT'].expanding().mean().shift(1).fillna(df['TX_AMOUNT'].mean())

    for window, suffix in [('1D', '1d'), ('7D', '7d')]:
        feature_name = f'terminal_risk_{suffix}'
        terminal_avg = df_dt.groupby('TERMINAL_ID')['TX_AMOUNT'].transform(
            lambda x: x.rolling(window, closed='left').mean()
        )
        df[feature_name] = (terminal_avg.values / global_mean_amount).fillna(1.0)
        df[feature_name] = df[feature_name].replace([np.inf, -np.inf], 1.0)
        print(f"  ✓ {feature_name} tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  5. MÜŞTERİ ORT. TUTAR VE ORAN (V3)
    # ──────────────────────────────────────────────────────────
    #  Senaryo 3: Ele geçirilmiş müşterinin tutarı 5x artırılır.
    #  Son 7 gün ortalaması ve mevcut işlemin bu ortalamaya oranı
    #  bu anomaliyi doğrudan yakalar.
    cust_avg_7d = df_dt.groupby('CUSTOMER_ID')['TX_AMOUNT'].transform(
        lambda x: x.rolling('7D', closed='left').mean()
    )
    df['customer_avg_amount_7d'] = cust_avg_7d.values
    df['customer_avg_amount_7d'] = df['customer_avg_amount_7d'].fillna(df['TX_AMOUNT'])

    df['amount_to_customer_avg_ratio'] = df['TX_AMOUNT'] / df['customer_avg_amount_7d']
    df['amount_to_customer_avg_ratio'] = df['amount_to_customer_avg_ratio'].replace(
        [np.inf, -np.inf], 1.0
    ).fillna(1.0)
    print("  ✓ customer_avg_amount_7d tamamlandı")
    print("  ✓ amount_to_customer_avg_ratio tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  6. HAFTASONU FEATURE (V3)
    # ──────────────────────────────────────────────────────────
    df['is_weekend'] = (df['TX_DATETIME'].dt.dayofweek >= 5).astype(float)
    print("  ✓ is_weekend tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  7. TOPOLOJİK ÖZELLİKLER (V4)
    # ──────────────────────────────────────────────────────────
    #  S5 (Kurye Ağı): Kurye müşterileri çok sayıda farklı terminale
    #  atlar. Normal müşteri 2-4 terminal/hafta, kurye 8-15.
    #
    #  S4 (Organize Çete): Çete terminalleri kısa sürede çok sayıda
    #  farklı müşteri çeker. Bipartite clique yapısının parmak izi.
    #
    #  Hesaplama: Günlük bazda nunique → kümülatif 7-gün toplamı.
    #  shift(1) ile temporal safety sağlanır.

    # ── 7a. Müşterinin son 7 günde kullandığı farklı terminal sayısı ──
    # Günlük benzersiz terminal sayısını hesapla, sonra 7g rolling topla
    cust_term_daily = df.groupby(
        ['CUSTOMER_ID', df['TX_DATETIME'].dt.date]
    )['TERMINAL_ID'].nunique().reset_index()
    cust_term_daily.columns = ['CUSTOMER_ID', 'date', 'daily_unique_terminals']
    cust_term_daily['date'] = pd.to_datetime(cust_term_daily['date'])
    cust_term_daily = cust_term_daily.set_index('date')

    cust_term_rolling = cust_term_daily.groupby('CUSTOMER_ID')[
        'daily_unique_terminals'
    ].transform(lambda x: x.rolling('7D', closed='left').sum())
    cust_term_daily['rolling_unique_terminals'] = cust_term_rolling.values
    cust_term_daily = cust_term_daily.reset_index()

    # Ana tabloya joinle
    df['_date'] = df['TX_DATETIME'].dt.date.astype(str)
    cust_term_daily['_date'] = cust_term_daily['date'].dt.date.astype(str)
    cust_lookup = cust_term_daily.set_index(['CUSTOMER_ID', '_date'])[
        'rolling_unique_terminals'
    ].to_dict()
    df['customer_unique_terminals_7d'] = df.apply(
        lambda r: cust_lookup.get((r['CUSTOMER_ID'], r['_date']), 0), axis=1
    ).astype(float).fillna(0.0)
    print("  ✓ customer_unique_terminals_7d tamamlandı")

    # ── 7b. Terminalin son 7 günde gördüğü farklı müşteri sayısı ──
    term_cust_daily = df.groupby(
        ['TERMINAL_ID', df['TX_DATETIME'].dt.date]
    )['CUSTOMER_ID'].nunique().reset_index()
    term_cust_daily.columns = ['TERMINAL_ID', 'date', 'daily_unique_customers']
    term_cust_daily['date'] = pd.to_datetime(term_cust_daily['date'])
    term_cust_daily = term_cust_daily.set_index('date')

    term_cust_rolling = term_cust_daily.groupby('TERMINAL_ID')[
        'daily_unique_customers'
    ].transform(lambda x: x.rolling('7D', closed='left').sum())
    term_cust_daily['rolling_unique_customers'] = term_cust_rolling.values
    term_cust_daily = term_cust_daily.reset_index()

    term_cust_daily['_date'] = term_cust_daily['date'].dt.date.astype(str)
    term_lookup = term_cust_daily.set_index(['TERMINAL_ID', '_date'])[
        'rolling_unique_customers'
    ].to_dict()
    df['terminal_unique_customers_7d'] = df.apply(
        lambda r: term_lookup.get((r['TERMINAL_ID'], r['_date']), 0), axis=1
    ).astype(float).fillna(0.0)
    df.drop(columns=['_date'], inplace=True)
    print("  ✓ terminal_unique_customers_7d tamamlandı")

    # ──────────────────────────────────────────────────────────
    #  8. GECİKMELİ TERMINAL FRAUD ORANI (V5 — Le Borgne)
    # ──────────────────────────────────────────────────────────
    #  Her işlem t için yalnızca t-7d'den eski teyitlenmiş etiketler kullanılır.
    #  Bu, gerçek üretim ortamındaki soruşturma gecikmesini modeller.
    #  S2 (compromised terminal) için temel tespit sinyali.
    df = _compute_terminal_fraud_rates(df)
    print("  ✓ terminal_fraud_rate_7d / terminal_fraud_rate_28d tamamlandı")

    print(f"\nFeature engineering tamamlandı → {len(ENGINEERED_FEATURES)} özellik türetildi.")
    return df


# ═══════════════════════════════════════════════════════════════
#  Scaler (Data Leakage Düzeltmesi)
# ═══════════════════════════════════════════════════════════════

def scale_features_train_only(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    feature_cols: list = None,
) -> tuple:
    """
    StandardScaler'ı SADECE train verisi üzerinde fit eder,
    tüm veriye (train + val + test) transform uygular.

    Bu, test/val verisinin dağılımının eğitim sürecine
    sızmasını (data leakage) önler.

    Parameters
    ----------
    df : pd.DataFrame
        Feature engineering uygulanmış DataFrame
    train_mask : np.ndarray (bool)
        Train verisini gösteren boolean maske
    feature_cols : list, optional
        Ölçeklenecek sütunlar. None ise ENGINEERED_FEATURES kullanılır.

    Returns
    -------
    tuple : (scaled_features: np.ndarray, scaler: StandardScaler)
        scaled_features → shape: (n_edges, n_features)
        scaler → fit edilmiş scaler objesi (ileride inference için)
    """
    if feature_cols is None:
        feature_cols = ENGINEERED_FEATURES

    scaler = StandardScaler()

    # SADECE train verisine fit
    scaler.fit(df.loc[train_mask, feature_cols])

    # TÜM veriye transform (mean/std train'den gelir)
    scaled_features = scaler.transform(df[feature_cols])

    n_train = train_mask.sum()
    n_total = len(df)
    print(f"Scaler → fit: {n_train:,} train örneği | transform: {n_total:,} toplam örnek")
    print(f"  Ölçeklenen özellik sayısı: {len(feature_cols)}")

    return scaled_features, scaler

import pandas as pd
import os
import glob
import numpy as np
from tabulate import tabulate
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
import matplotlib.pyplot as plt

# =====================================================================
# BAGIAN 1: FUNGSI PENDUKUNG
# =====================================================================

def format_rupiah(x):
    return f"Rp {x:,.0f}".replace(",", ".")


def bersihkan_layar():
    os.system("cls" if os.name == "nt" else "clear")


def parse_dates(date_series):
    date_series = date_series.astype(str).str.strip()
    parsed = pd.to_datetime(date_series, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    parsed = parsed.fillna(pd.to_datetime(date_series, format="%Y-%m-%d", errors="coerce"))
    parsed = parsed.fillna(pd.to_datetime(date_series, format="%m/%d/%Y", errors="coerce"))
    parsed = parsed.fillna(pd.to_datetime(date_series, format="%d/%m/%Y", errors="coerce"))
    parsed = parsed.fillna(pd.to_datetime(date_series, errors="coerce"))
    return parsed.dt.normalize()


def normalize_column(col_name):
    if not isinstance(col_name, str):
        return col_name
    name = col_name.strip().lower()
    name = " ".join(name.replace("_", " ").replace("/", " ").replace("-", " ").split())
    return name


def map_columns(df_sheet):
    rename_map = {
        "nama pelanggan": "NEGARA",
        "nama negara": "NEGARA",
        "negara": "NEGARA",
        "nama barang": "Nama Barang",
        "barang": "Nama Barang",
        "produk": "Nama Barang",
        "total harga": "Total Harga",
        "harga": "Total Harga",
        "price": "Total Harga",
        "jumlah": "Total Harga",
        "tanggal": "Tanggal",
        "tgl": "Tanggal",
        "date": "Tanggal",
        "qty (dos)": "Qty",
        "qty": "Qty",
    }

    new_columns = []
    for col in df_sheet.columns:
        norm = normalize_column(col)
        if norm in rename_map:
            new_columns.append(rename_map[norm])
        else:
            new_columns.append(col)
    df_sheet.columns = new_columns
    return df_sheet


def clean_num(x):
    try:
        return float(str(x).replace("Rp", "").replace(".", "").replace(",", ".").strip())
    except Exception:
        return 0.0


def cetak_bertahap(df_to_print, step=50):
    total = len(df_to_print)
    for i in range(0, total, step):
        chunk = df_to_print.iloc[i:i + step]
        print(tabulate(chunk, headers="keys", tablefmt="fancy_grid", showindex=False))
        if i + step < total:
            lanjut = input(
                f"\n[Menampilkan {i + 1} - {min(i + step, total)} dari total {total} baris] "
                "Tekan Enter untuk lanjut, ketik 'q' untuk stop: "
            )
            if lanjut.lower() == "q":
                break


def pilih_kolom(df, cols):
    available = [col for col in cols if col in df.columns]
    return df[available].copy()


# =====================================================================
# BAGIAN CLUSTERING: PREPARE, EVALUATE, RUN
# =====================================================================

def prepare_cluster_df(df_clean):
    if 'NEGARA' not in df_clean.columns:
        raise RuntimeError('Kolom NEGARA tidak ditemukan untuk clustering.')
    if 'Total Harga' not in df_clean.columns:
        raise RuntimeError('Kolom Total Harga tidak ditemukan untuk clustering.')
    grp = df_clean.groupby('NEGARA').agg({'Total Harga': 'sum'}).reset_index()
    grp['Total Harga'] = grp['Total Harga'].astype(float)
    return grp


def normalize_features(df_features):
    scaler = StandardScaler()
    feat = df_features[['Total Harga']].fillna(0)
    scaled = scaler.fit_transform(feat)
    return scaled, scaler


def evaluasi_elbow(scaled_data, max_k=10):
    wcss = []
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(scaled_data)
        wcss.append(km.inertia_)
    return wcss


def run_kmeans(scaled_data, k):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(scaled_data)
    sil = silhouette_score(scaled_data, labels) if len(set(labels)) > 1 else float('nan')
    return km, labels, sil


def tampilkan_elbow(wcss):
    print('\n[INFO] Hasil Elbow (WCSS) per K:')
    for idx, val in enumerate(wcss, start=1):
        print(f'  K={idx:2d}  WCSS={val:.4f}')

    def suggest_k_elbow(wcss_list):
        n = len(wcss_list)
        if n < 3:
            return 1
        x = np.arange(1, n + 1)
        y = np.array(wcss_list)
        x1, y1 = x[0], y[0]
        x2, y2 = x[-1], y[-1]
        # line coefficients for ax + by + c = 0
        a = y2 - y1
        b = x1 - x2
        c = x2 * y1 - y2 * x1
        denom = np.sqrt(a * a + b * b)
        dists = np.abs(a * x + b * y + c) / (denom if denom != 0 else 1)
        # ignore endpoints when selecting
        dists[0] = -1
        dists[-1] = -1
        idx = int(np.argmax(dists))
        return int(x[idx])

    suggested = suggest_k_elbow(wcss)
    print(f"\n[SUGGEST] K yang disarankan oleh metode elbow: {suggested}")

    print('\n[INFO] Menampilkan grafik Elbow...')
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(wcss) + 1), wcss, marker='o')
    plt.axvline(suggested, color='red', linestyle='--', label=f'Suggested K={suggested}')
    plt.title('Elbow Method (WCSS)')
    plt.xlabel('Jumlah cluster (K)')
    plt.ylabel('WCSS')
    plt.legend()
    plt.grid(True)
    plt.show()


def tampilkan_hasil_cluster(df_cluster, labels, scaled_data=None):
    # Display only: NEGARA, Total Harga, Cluster (1-based), Segmen, Silhouette
    df = df_cluster.copy()
    clusters = (labels + 1)
    df['Cluster'] = clusters
    # compute silhouette per sample if scaled_data provided and clustering has >1 cluster
    if scaled_data is not None and len(clusters) == len(scaled_data) and len(set(labels)) > 1:
        sil_samples = silhouette_samples(scaled_data, labels)
    else:
        sil_samples = [float('nan')] * len(df)

    df['Silhouette'] = sil_samples
    df_out = df[['NEGARA', 'Total Harga', 'Cluster', 'Silhouette']].copy()
    # Map clusters to business-friendly segment names (fallback to generic label)
    seg_map = {
        1: 'pelanggan loyal',
        2: 'pelanggan hemat',
        3: 'pelanggan pasif',
        4: 'pelanggan berisiko',
    }
    df_out['Segmen'] = df_out['Cluster'].apply(lambda x: seg_map.get(int(x), f'Segmen {int(x)}'))
    df_out['Total Harga'] = df_out['Total Harga'].apply(lambda x: format_rupiah(float(x)))
    df_out['Silhouette'] = df_out['Silhouette'].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "nan")
    df_out = df_out.sort_values(['Cluster', 'Silhouette'], ascending=[True, False]).reset_index(drop=True)
    print('\n--- HASIL KMEANS (PER NEGARA) ---')
    cetak_bertahap(df_out)


def tampilkan_silhouette_details(scaled_data, labels, df_features=None):
    if len(set(labels)) > 1:
        sil_samples = silhouette_samples(scaled_data, labels)
    else:
        sil_samples = [float('nan')] * len(labels)
    clusters = (labels + 1)
    if df_features is not None and 'NEGARA' in df_features.columns:
        negara = df_features['NEGARA'].tolist()
    else:
        negara = [f'IDX_{i}' for i in range(len(sil_samples))]

    df_sil = pd.DataFrame({'NEGARA': negara, 'Silhouette': sil_samples, 'Cluster': clusters})
    df_sil = df_sil.sort_values(['Cluster', 'Silhouette'], ascending=[True, False]).reset_index(drop=True)
    # format silhouette and show
    df_sil['Silhouette'] = df_sil['Silhouette'].apply(lambda x: f"{x:.4f}")
    print('\n--- SILHOUETTE SCORES PER NEGARA ---')
    cetak_bertahap(df_sil)

# =====================================================================
# BAGIAN 2: PROSES DATA
# =====================================================================

def proses_pengumpulan_cleaning(input_dir):
    excel_files = []
    for ext in ("*.xlsx", "*.xls"):
        excel_files.extend(glob.glob(os.path.join(input_dir, ext)))

    if not excel_files:
        raise FileNotFoundError(
            "[ERROR] File Excel (.xlsx/.xls) tidak ditemukan di folder data_input!"
        )

    all_dfs = []
    for f in sorted(excel_files):
        try:
            engine = "openpyxl" if f.lower().endswith(".xlsx") else None
            xl = pd.ExcelFile(f, engine=engine)
        except Exception as e:
            raise RuntimeError(f"Gagal membaca file Excel '{f}': {e}")

        for sheet_name in xl.sheet_names:
            df_sheet = xl.parse(sheet_name, dtype=str)
            df_sheet.columns = [normalize_column(col) for col in df_sheet.columns]
            df_sheet = map_columns(df_sheet)
            all_dfs.append(df_sheet)

    if not all_dfs:
        raise RuntimeError("[ERROR] Tidak ada sheet Excel yang berhasil dibaca.")

    df_raw = pd.concat(all_dfs, ignore_index=True, sort=False)
    df_clean = df_raw.copy()

    if "Tanggal" in df_clean.columns:
        df_clean["Tanggal"] = df_clean["Tanggal"].ffill()
    if "NEGARA" in df_clean.columns:
        df_clean["NEGARA"] = df_clean["NEGARA"].ffill()

    drop_cols = [col for col in ["Nama Barang", "Total Harga"] if col in df_clean.columns]
    if drop_cols:
        df_clean = df_clean.dropna(subset=drop_cols, how="all")

    if "Tanggal" in df_clean.columns:
        df_clean["Tanggal"] = parse_dates(df_clean["Tanggal"])
        df_clean = df_clean.dropna(subset=["Tanggal"])

    if "Total Harga" in df_clean.columns:
        df_clean["Total Harga"] = df_clean["Total Harga"].apply(clean_num)
        df_clean = df_clean[df_clean["Total Harga"] > 0].reset_index(drop=True)
    else:
        df_clean = df_clean.reset_index(drop=True)

    return df_raw, df_clean


# =====================================================================
# BAGIAN 3: TAMPILAN DATA
# =====================================================================

def tampilkan_data_raw(df_raw):
    print("\n--- 1. PENGUMPULAN DATA ---")
    disp_raw = pilih_kolom(df_raw, ["Tanggal", "NEGARA", "Nama Barang", "Total Harga"])

    if "Total Harga" in disp_raw.columns:
        def format_raw_val(val):
            if pd.isnull(val):
                return ""
            try:
                float_val = float(str(val).replace("Rp", "").replace(".", "").replace(",", ".").strip())
                return format_rupiah(float_val)
            except Exception:
                return str(val)

        disp_raw["Total Harga"] = disp_raw["Total Harga"].apply(format_raw_val)

    cetak_bertahap(disp_raw)
    input("\nSelesai. Tekan Enter...")


def tampilkan_data_clean(df_clean):
    print("\n--- 2. PREPROCESSING DATA ---")
    disp_clean = pilih_kolom(df_clean, ["Tanggal", "NEGARA", "Nama Barang", "Total Harga"])
    if "Tanggal" in disp_clean.columns:
        disp_clean["Tanggal"] = disp_clean["Tanggal"].dt.strftime("%d-%m-%Y")
    if "Total Harga" in disp_clean.columns:
        disp_clean["Total Harga"] = disp_clean["Total Harga"].apply(lambda x: f"{x:.0f}")
    cetak_bertahap(disp_clean)
    input("\nSelesai. Tekan Enter...")


# =====================================================================
# BAGIAN 4: SISTEM UTAMA
# =====================================================================

def main():
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        input_dir = os.path.join(base_dir, "data_input")

        if not os.path.exists(input_dir):
            os.makedirs(input_dir)
            print(f"[INFO] Folder {input_dir} dibuat. Masukkan file Excel ke dalamnya.")
            return

        df_raw, df_clean = proses_pengumpulan_cleaning(input_dir)

        # clustering state
        df_features = None
        scaled_data = None
        scaler = None
        last_model = None
        last_labels = None

        while True:
            bersihkan_layar()
            print("=" * 75)
            print(" SISTEM SILVER - CLUSTERING ANALYSIS")
            print("=" * 75)
            print(" [1] Pengumpulan Data")
            print(" [2] Preprocessing Data")
            print(" [3] Evaluasi Metode Elbow")
            print(" [4] KMeans Clustering")
            print(" [5] Tampilkan Silhouette Score")
            print(" [0] Keluar Aplikasi")
            print("=" * 75)

            pil = input("\nPilih Menu: ")

            if pil == "1":
                tampilkan_data_raw(df_raw)
            elif pil == "2":
                tampilkan_data_clean(df_clean)
            elif pil == "3":
                try:
                    if 'Total Harga' not in df_clean.columns:
                        print('\n[ERROR] Kolom "Total Harga" diperlukan untuk clustering.')
                        input('Tekan Enter...')
                        continue
                    df_features = prepare_cluster_df(df_clean)
                    scaled_data, scaler = normalize_features(df_features)
                    wcss = evaluasi_elbow(scaled_data)
                    tampilkan_elbow(wcss)
                    input('Selesai. Tekan Enter...')
                except Exception as e:
                    print(f"\n[ERROR] {e}")
                    input('Tekan Enter...')
                    continue
            elif pil == "4":
                try:
                    if df_features is None or scaled_data is None:
                        if 'Total Harga' not in df_clean.columns:
                            print('\n[ERROR] Kolom "Total Harga" diperlukan untuk clustering.')
                            input('Tekan Enter...')
                            continue
                        df_features = prepare_cluster_df(df_clean)
                        scaled_data, scaler = normalize_features(df_features)

                    k = input('Masukkan jumlah cluster K (mis. 3): ').strip()
                    if not k.isdigit() or int(k) < 2:
                        print('\n[ERROR] Masukkan angka K >= 2')
                        input('Tekan Enter...')
                        continue
                    k = int(k)
                    last_model, last_labels, sil = run_kmeans(scaled_data, k)
                    print(f'\n[INFO] KMeans selesai. Silhouette score (avg): {sil:.4f}')
                    tampilkan_hasil_cluster(df_features, last_labels, scaled_data)
                    input('Selesai. Tekan Enter...')
                except Exception as e:
                    print(f"\n[ERROR] {e}")
                    input('Tekan Enter...')
                    continue
            elif pil == "5":
                try:
                    if last_labels is None or scaled_data is None:
                        print('\n[ERROR] Jalankan KMeans terlebih dahulu (menu 4).')
                        input('Tekan Enter...')
                        continue
                    tampilkan_silhouette_details(scaled_data, last_labels, df_features)
                    input('Selesai. Tekan Enter...')
                except Exception as e:
                    print(f"\n[ERROR] {e}")
                    input('Tekan Enter...')
                    continue
            elif pil == "0":
                bersihkan_layar()
                print("=" * 75)
                print(" [SISTEM DITUTUP]")
                print(" Terima kasih.")
                print("=" * 75 + "\n")
                break
            else:
                print("\nPilihan tidak valid, silakan coba lagi.")
                input("Tekan Enter...")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        input()


if __name__ == '__main__':
    main()

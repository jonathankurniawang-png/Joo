import os
import argparse
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(path=None):
    """Load data from Excel or CSV. If path is None, use default file in data_input."""
    if path is None:
        default = os.path.join("data_input", "Data Penjualan Toko Silver Jewelry.xlsx - Data Penjualan.csv")
        path = default

    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    lower = path.lower()
    if lower.endswith('.xlsx') or lower.endswith('.xls'):
        df = pd.read_excel(path, engine='openpyxl')
    else:
        df = pd.read_csv(path)

    print(f"Loaded data: {path} -> {df.shape[0]} rows, {df.shape[1]} cols")
    return df


def _clean_numeric_series(s):
    if s.dtype == object:
        # remove currency symbols, thousand separators
        s = s.str.replace(r'[^0-9\.-]', '', regex=True)
    return pd.to_numeric(s, errors='coerce')


def normalize_column_name(name):
    if not isinstance(name, str):
        return name
    name = name.strip().lower()
    if name in ('nama pelanggan', 'nama negara', 'negara'):
        return 'NEGARA'
    if name in ('nama barang', 'barang', 'produk'):
        return 'Nama Barang'
    if name in ('total harga', 'harga', 'price', 'jumlah', 'total', 'harga barang', 'harga_barang'):
        return 'Total Harga'
    if name in ('tanggal', 'tgl', 'date'):
        return 'Tanggal'
    if name in ('qty (dos)', 'qty', 'quantity', 'pcs'):
        return 'Qty'
    return name


def preprocess(df, scale=False):
    """Preprocess DataFrame:
    - normalize column names to lowercase, strip
    - parse date columns
    - clean numeric columns
    - drop rows with all-NaN
    - fill missing numeric with median, object with 'Unknown'
    - remove duplicates
    - create `total` if `price` and `quantity` (or similar) exist
    - optionally scale numeric features
    Returns processed DataFrame.
    """
    df = df.copy()
    # normalize column names
    df.columns = [normalize_column_name(c) for c in df.columns]

    # drop completely empty rows
    df = df.dropna(how='all')

    # identify date columns by name or dtype
    date_cols = [c for c in df.columns if any(k in c for k in ('date', 'tanggal', 'tgl'))]
    for c in date_cols:
        try:
            df[c] = pd.to_datetime(df[c], errors='coerce')
        except Exception:
            df[c] = pd.to_datetime(df[c].astype(str), errors='coerce')

    # clean numeric-like columns
    numeric_candidates = []
    for c in df.columns:
        if df[c].dtype.kind in 'iufc':
            numeric_candidates.append(c)
        elif df[c].dtype == object:
            # heuristic: columns with >50% values parseable as numbers
            sample = df[c].dropna().astype(str).head(100)
            if len(sample) > 0:
                parsed = sample.str.replace(r'[^0-9\.-]', '', regex=True).replace({'': pd.NA}).dropna()
                if len(parsed) / len(sample) > 0.5:
                    numeric_candidates.append(c)

    for c in numeric_candidates:
        df[c] = _clean_numeric_series(df[c])

    # remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"Dropped {before-after} duplicate rows")

    # fill missing values
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            med = df[c].median()
            if pd.isna(med):
                med = 0
            df[c] = df[c].fillna(med)
        else:
            df[c] = df[c].fillna('Unknown')

    # try to create total: look for price and quantity columns
    price_cols = [c for c in df.columns if 'price' in c or 'harga' in c or 'price' in c]
    qty_cols = [c for c in df.columns if 'qty' in c or 'quantity' in c or 'jumlah' in c or 'pcs' in c]
    if price_cols and qty_cols:
        p = price_cols[0]
        q = qty_cols[0]
        try:
            df['total'] = df[p].astype(float) * df[q].astype(float)
            print(f"Created 'total' from '{p}' * '{q}'")
        except Exception:
            pass

    # align generated or alternative total column to clustering schema
    if 'total' in df.columns and 'Total Harga' not in df.columns:
        df = df.rename(columns={'total': 'Total Harga'})

    # optional scaling
    if scale:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            scaler = StandardScaler()
            df[num_cols] = scaler.fit_transform(df[num_cols])
            print(f"Scaled numeric columns: {len(num_cols)}")

    return df


def show_summary(df, title='Data', n=5):
    print('\n' + '=' * 40)
    print(f"{title}")
    print('=' * 40)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} cols")
    print('\nColumn dtypes:')
    print(df.dtypes)
    print('\nMissing values (per column):')
    print(df.isna().sum())
    print(f"\nFirst {n} rows:")
    try:
        print(df.head(n).to_string(index=False))
    except Exception:
        print(df.head(n))


def save_processed(df, out_path=None):
    if out_path is None:
        out_path = os.path.join('hasil_output', 'processed_data.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved processed data to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Load and preprocess sales data.')
    parser.add_argument('--input', '-i', help='Input file path (xlsx or csv)')
    parser.add_argument('--output', '-o', help='Output CSV path', default=os.path.join('hasil_output', 'processed_data.csv'))
    parser.add_argument('--scale', action='store_true', help='Scale numeric features')
    args = parser.parse_args()

    df = load_data(args.input)
    # show before preprocessing
    show_summary(df, title='Before preprocessing')
    df2 = preprocess(df, scale=args.scale)
    # show after preprocessing
    show_summary(df2, title='After preprocessing')
    save_processed(df2, args.output)


if __name__ == '__main__':
    main()

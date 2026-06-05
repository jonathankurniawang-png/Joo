import glob
import os
import pandas as pd

base = r'c:\Users\Joseph Gideon\Documents\Sistem-Silver\data_input'
files = []
files.extend(sorted(glob.glob(os.path.join(base, '*.xlsx'))))
files.extend(sorted(glob.glob(os.path.join(base, '*.xls'))))
print('FILES:', files)
for f in files:
    print('FILE:', os.path.basename(f))
    try:
        engine = 'openpyxl' if f.lower().endswith('.xlsx') else None
        xl = pd.ExcelFile(f, engine=engine)
        for s in xl.sheet_names:
            df = xl.parse(s, nrows=0)
            print('  sheet', s, 'cols=', list(df.columns))
    except Exception as e:
        print('  ERR', e)

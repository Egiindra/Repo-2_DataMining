import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# --- PRAKTEK REGRESI MULTIPLE ---
# Kasus: Menebak harga rumah dengan BANYAK faktor.

# 1. BACA DATA
df = pd.read_csv("house_price_regression_dataset.csv")

print("Data Rumah:")
print(df.head())

# 2. PILIH FITUR
# Kita mau tebak 'House_Price' (Target)
# Faktor penentunya (X) adalah semua kolom SELAIN harga.
# Jadi kita drop kolom harga buat jadi X.
X = df.drop(columns=['House_Price'])
y = df['House_Price']

# 3. BAGI DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. LATIH MODEL
# Kodingannya sama persis kayak yang sederhana, tapi di belakang layar
# matematika komputer ngitung rumus yang lebih rumit karena variabelnya banyak.
model_rumah = LinearRegression()
model_rumah.fit(X_train, y_train)

# 5. LIHAT HASIL
print("\nModel sudah belajar dari ribuan data rumah!")
skor = model_rumah.score(X_test, y_test)
print(f"Skor akurasi (R2) di data test: {skor}")

# 6. COBA TEBAK SATU RUMAH
# Kita ambil contoh satu rumah dari data test
contoh = X_test.iloc[[0]]
harga_asli = y_test.iloc[0]
harga_tebakan = model_rumah.predict(contoh)[0]

print(f"\nContoh Tebakan:")
print(f"Harga Asli: {harga_asli}")
print(f"Harga AI  : {harga_tebakan}")
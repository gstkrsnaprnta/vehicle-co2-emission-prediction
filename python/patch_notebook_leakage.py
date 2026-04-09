"""
Script Tugas Perbaikan Data Leakage.
Jalankan: python python/eksperimen_fix_leakage.py
"""

import json
import sys
import os

NOTEBOOK_SRC = (
    "/Users/gustikrisnapranata/ILMU KOMPUTER/SEMESTER 6/Machine Learning/"
    "notebooks/Prediksi_Emisi_CO\u2082_Kendaraan_Bermotor.ipynb"
)
NOTEBOOK_DST = (
    "/Users/gustikrisnapranata/ILMU KOMPUTER/SEMESTER 6/Machine Learning/"
    "notebooks/Prediksi_Emisi_CO\u2082_Kendaraan_Bermotor.ipynb"
)

with open(NOTEBOOK_SRC, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells = nb["cells"]
changes = []

def src(cell):
    return "".join(cell.get("source", []))

def lines_to_source(code_str):
    lns = code_str.split("\n")
    out = []
    for i, l in enumerate(lns):
        out.append(l + "\n" if i < len(lns) - 1 else l)
    return out

def set_cell(cell, code_str):
    cell["source"] = lines_to_source(code_str)
    cell["outputs"] = []
    cell["execution_count"] = None

# ─── Find cells by characteristic patterns ───────────────────────────────────

for i, cell in enumerate(cells):
    if cell["cell_type"] != "code":
        continue
    s = src(cell)

    # ══════════════════════════════════════════════════════════════════════════
    # FIX 1 — Feature Engineering: hapus pembuatan Fuel_CO2_Ratio
    # Penanda: membuat Fuel_CO2_Ratio dari TARGET_COL / Fuel Consumption
    # ══════════════════════════════════════════════════════════════════════════
    if ("Fuel_CO2_Ratio" in s
            and "TARGET_COL" in s
            and "Fuel Consumption" in s
            and "df_clean[TARGET_COL]" in s):

        new_code = (
            "# 2.6.1 Pembuatan Fitur Baru\n"
            "print(\"\\n2.6.1 Pembuatan Fitur Baru:\")\n"
            "\n"
            "# Fitur 1: Engine Power Proxy = Engine Size × Cylinders\n"
            "df_clean['Engine_Power_Proxy'] = (\n"
            "    df_clean['Engine Size(L)'] * df_clean['Cylinders'])\n"
            "print(\"  ✅ Engine_Power_Proxy = Engine Size × Cylinders\")\n"
            "print(\"     Rasional: Kapasitas mesin total → konsumsi energi\")\n"
            "\n"
            "# [DATA LEAKAGE DIHAPUS] Fuel_CO2_Ratio = CO2 / Fuel Consumption\n"
            "# Fitur itu mengandung TARGET secara matematis → leakage parah.\n"
            "\n"
            "# 2.6.2 Evaluasi Fitur Baru\n"
            "print(\"\\n2.6.2 Korelasi Fitur Baru dengan Target:\")\n"
            "corr_val = df_clean['Engine_Power_Proxy'].corr(df_clean[TARGET_COL])\n"
            "print(f\"  Engine_Power_Proxy : r = {corr_val:.4f}\")\n"
            "print(f\"  (Pembanding — Fuel Consumption Comb : r = \"\n"
            "      f\"{df_clean['Fuel Consumption Comb (L/100 km)'].corr(df_clean[TARGET_COL]):.4f})\")\n"
            "print(\"\\n  ✅ Hanya 1 fitur baru ditambahkan (tanpa leakage)\")"
        )
        set_cell(cell, new_code)
        changes.append(f"Cell {i}: [FIX 1] Hapus Fuel_CO2_Ratio (data leakage parah)")
        print(f"✅ FIX 1 — Cell {i}: Fuel_CO2_Ratio dihapus dari feature engineering")
        continue

    # ══════════════════════════════════════════════════════════════════════════
    # FIX 2 — StandardScaler: ubah agar fit hanya pada X_train (di sini
    #          sekaligus lakukan split dulu, baru scale).
    # Penanda: "scaler.fit_transform(X)" + "X_scaled"
    # ══════════════════════════════════════════════════════════════════════════
    if ("fit_transform(X)" in s and "X_scaled" in s
            and "StandardScaler" in s and "X_train" not in s):

        new_code = (
            "# ── 2.8.2 Scaling: fit HANYA pada training data ──────────────\n"
            "# ⚠️ PERBAIKAN LEAKAGE: split dulu, baru scale.\n"
            "# scaler.fit_transform(X) sebelum split = leakage (stat test bocor ke train)\n"
            "\n"
            "# Simpan X_full (belum dibuang apapun) untuk referensi EDA setelah ini\n"
            "X_full = X.copy()\n"
            "\n"
            "# Verifikasi nama kolom (tidak ada Fuel_CO2_Ratio)\n"
            "print(\"\\n2.8.2 Fitur yang digunakan (aman, tanpa leakage):\")\n"
            "for c in X.columns:\n"
            "    print(f\"  ✅ {c}\")\n"
            "assert 'Fuel_CO2_Ratio' not in X.columns, \\\n"
            "    \"ERROR: Fuel_CO2_Ratio masih ada! Periksa Feature Engineering.\"\n"
            "print(\"\\n  ✅ Tidak ada fitur leakage. Dataset bersih.\")"
        )
        set_cell(cell, new_code)
        changes.append(f"Cell {i}: [FIX 2] Ganti scaler cell menjadi verifikasi fitur")
        print(f"✅ FIX 2 — Cell {i}: Scaler cell dirombak, split akan di-handle di Tahap 4")
        continue

    # ══════════════════════════════════════════════════════════════════════════
    # FIX 3 — Split cells: ganti "split dari X_scaled" → split dari X,
    #          lalu fit scaler per-fold.
    # ══════════════════════════════════════════════════════════════════════════

    # Split 70:30
    if ("X_train_70" in s and "X_scaled" in s and "0.30" in s):
        new_code = (
            "# Split 70:30 — fit scaler HANYA pada X_train\n"
            "X_tr70_raw, X_te70_raw, y_train_70, y_test_70 = train_test_split(\n"
            "    X, y, test_size=0.30, random_state=RANDOM_STATE)\n"
            "sc70 = StandardScaler()\n"
            "X_train_70 = pd.DataFrame(\n"
            "    sc70.fit_transform(X_tr70_raw), columns=X_tr70_raw.columns)\n"
            "X_test_70  = pd.DataFrame(\n"
            "    sc70.transform(X_te70_raw), columns=X_te70_raw.columns)\n"
            "print(f'Split 70:30 — Train: {len(X_train_70):,} | Test: {len(X_test_70):,}')\n"
            "print('  ✅ Scaler di-fit hanya pada X_train_70')"
        )
        set_cell(cell, new_code)
        changes.append(f"Cell {i}: [FIX 3a] Split 70:30 tanpa leakage")
        print(f"✅ FIX 3a — Cell {i}: Split 70:30 diperbaiki")
        continue

    # Split 80:20
    if ("X_train_80" in s and "X_scaled" in s and "0.20" in s):
        new_code = (
            "# Split 80:20 — fit scaler HANYA pada X_train\n"
            "X_tr80_raw, X_te80_raw, y_train_80, y_test_80 = train_test_split(\n"
            "    X, y, test_size=0.20, random_state=RANDOM_STATE)\n"
            "sc80 = StandardScaler()\n"
            "X_train_80 = pd.DataFrame(\n"
            "    sc80.fit_transform(X_tr80_raw), columns=X_tr80_raw.columns)\n"
            "X_test_80  = pd.DataFrame(\n"
            "    sc80.transform(X_te80_raw), columns=X_te80_raw.columns)\n"
            "print(f'Split 80:20 — Train: {len(X_train_80):,} | Test: {len(X_test_80):,}')\n"
            "print('  ✅ Scaler di-fit hanya pada X_train_80')"
        )
        set_cell(cell, new_code)
        changes.append(f"Cell {i}: [FIX 3b] Split 80:20 tanpa leakage")
        print(f"✅ FIX 3b — Cell {i}: Split 80:20 diperbaiki")
        continue

    # Split 90:10
    if ("X_train_90" in s and "X_scaled" in s and "0.10" in s):
        new_code = (
            "# Split 90:10 — fit scaler HANYA pada X_train\n"
            "X_tr90_raw, X_te90_raw, y_train_90, y_test_90 = train_test_split(\n"
            "    X, y, test_size=0.10, random_state=RANDOM_STATE)\n"
            "sc90 = StandardScaler()\n"
            "X_train_90 = pd.DataFrame(\n"
            "    sc90.fit_transform(X_tr90_raw), columns=X_tr90_raw.columns)\n"
            "X_test_90  = pd.DataFrame(\n"
            "    sc90.transform(X_te90_raw), columns=X_te90_raw.columns)\n"
            "print(f'Split 90:10 — Train: {len(X_train_90):,} | Test: {len(X_test_90):,}')\n"
            "print('  ✅ Scaler di-fit hanya pada X_train_90')"
        )
        set_cell(cell, new_code)
        changes.append(f"Cell {i}: [FIX 3c] Split 90:10 tanpa leakage")
        print(f"✅ FIX 3c — Cell {i}: Split 90:10 diperbaiki")
        continue

    # ══════════════════════════════════════════════════════════════════════════
    # FIX 4 — cross_val_score: ganti X_scaled → X (model tree tidak butuh
    #          scaling; untuk ridge pakai Pipeline agar adil, tapi agar
    #          sederhana dan konsisten dengan notebook asli, cukup gunakan X).
    # ══════════════════════════════════════════════════════════════════════════
    if "cross_val_score" in s and "X_scaled" in s:
        new_s = s.replace(
            "cross_val_score(model, X_scaled, y",
            "cross_val_score(model, X, y"
        )
        set_cell(cell, new_s)
        changes.append(f"Cell {i}: [FIX 4] cross_val_score pakai X bukan X_scaled")
        print(f"✅ FIX 4 — Cell {i}: cross_val_score diperbaiki (X, bukan X_scaled)")
        continue

print("\n" + "=" * 60)
print(f"Total perubahan : {len(changes)}")
for c in changes:
    print(f"  {c}")

with open(NOTEBOOK_DST, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\n✅ Notebook tersimpan: {NOTEBOOK_DST}")

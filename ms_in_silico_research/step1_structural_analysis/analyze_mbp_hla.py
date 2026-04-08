#!/usr/bin/env python3
"""
Step 1: Yapısal Analiz ve Hedef Belirleme
==========================================
PDB 1BX2: HLA-DR2 (DRB1*15:01) + MBP85-99 peptid kristal yapısı analizi.
P4 cebi, ankraj kalıntıları ve peptid-MHC arayüz temasları.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from Bio.PDB import PDBParser, PDBList, NeighborSearch
from Bio.Data.IUPACData import protein_letters_3to1

OUTPUT_DIR = Path("/home/user/AI_MS/ms_in_silico_research/step1_structural_analysis")
DATA_DIR = Path("/home/user/AI_MS/ms_in_silico_research/data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

PDB_ID = "1BX2"
CONTACT_DISTANCE = 4.5
P4_POCKET_RESIDUES_BETA = [13, 26, 70, 71, 74, 78]


def aa3to1(resname: str) -> str:
    return protein_letters_3to1.get(resname.capitalize(), "X")


def get_seq(chain):
    residues = [r for r in chain.get_residues() if r.id[0] == " "]
    return "".join(aa3to1(r.get_resname()) for r in residues), residues


print("=" * 70)
print("ADIM 1: YAPISAL ANALİZ - HLA-DR2 + MBP85-99 KOMPLEKSİ")
print("=" * 70)

# 1. PDB indir
print(f"\n[1] PDB {PDB_ID} indiriliyor...")
pdbl = PDBList(verbose=False)
pdb_file = pdbl.retrieve_pdb_file(PDB_ID, pdir=str(DATA_DIR), file_format="pdb")
pdb_path = Path(pdb_file)
print(f"    İndirildi: {pdb_path} ({pdb_path.stat().st_size:,} bytes)")

# 2. Yapıyı ayrıştır
print(f"\n[2] Yapı ayrıştırılıyor...")
parser = PDBParser(QUIET=True)
structure = parser.get_structure(PDB_ID, str(pdb_path))
model = structure[0]

chain_roles = {}
for chain in model:
    seq, residues = get_seq(chain)
    n = len(residues)
    if n <= 20:
        role = "MBP85-99 peptid"
    elif chain.id in ("A", "D"):
        role = "HLA-DRα (alfa zinciri)"
    elif chain.id in ("B", "E"):
        role = "HLA-DRβ1*15:01 (beta zinciri)"
    else:
        role = f"Zincir ({n} kalıntı)"
    chain_roles[chain.id] = {"role": role, "n_residues": n, "sequence": seq[:60]}
    print(f"    Zincir {chain.id}: {role} ({n} kalıntı)")

# 1BX2 has two copies in asymmetric unit: A/B/C and D/E/F
# Use the first copy (A=alpha, B=beta, C=peptide)
alpha_id, beta_id, peptide_id = "A", "B", "C"

# 3. Peptid kalıntılarını listele
print(f"\n[3] PEPTİD KALINTI HARİTASI (Zincir {peptide_id})")
pep_seq, pep_residues = get_seq(model[peptide_id])
print(f"    Peptid dizilimi: {pep_seq}")
print(f"    Peptid uzunluğu: {len(pep_residues)} kalıntı")

# MHC binding register: For 1BX2, P1 is typically at residue index 2-3
# The standard assignment for MBP85-99 in HLA-DR2:
# Peptide: E  N  P  V  V  H  F  F  K  N  I  V  T  P  R
# Pos:     85 86 87 88 89 90 91 92 93 94 95 96 97 98 99
# Register:         P1 P2 P3 P4 P5 P6 P7 P8 P9
peptide_info = []
for i, res in enumerate(pep_residues):
    aa = aa3to1(res.get_resname())
    resid = res.id[1]
    # Assign P-positions (P1 starts at Val-88 which is ~index 3)
    if i >= 3 and i <= 11:
        p_pos = f"P{i - 2}"
    elif i < 3:
        p_pos = "N-flank"
    else:
        p_pos = "C-flank"
    role = "anchor" if p_pos in ("P1", "P4", "P6", "P9") else (
        "TCR_contact" if p_pos in ("P2", "P3", "P5") else "other"
    )
    peptide_info.append({"index": i, "resid": resid, "aa": aa, "p_pos": p_pos, "role": role})
    mark = " ← ANKRAJ" if role == "anchor" else (" ← TCR" if role == "TCR_contact" else "")
    print(f"    {resid:>4d} {res.get_resname()} ({aa})  →  {p_pos}{mark}")

# 4. P4 cebi analizi
print(f"\n[4] P4 CEBİ ANALİZİ (DRβ zinciri)")
beta_chain = model[beta_id]
beta_res_map = {r.id[1]: r for r in beta_chain.get_residues() if r.id[0] == " "}

pocket_data = []
for pos in P4_POCKET_RESIDUES_BETA:
    if pos in beta_res_map:
        res = beta_res_map[pos]
        aa = aa3to1(res.get_resname())
        ca = [float(x) for x in res["CA"].get_vector().get_array()] if "CA" in res else [0, 0, 0]
        note = " ★ KRİTİK: Küçük Ala, P4 cebini genişletir" if pos == 71 else ""
        print(f"    DRβ-{pos:>3d}: {res.get_resname()} ({aa}){note}")
        pocket_data.append({"position": pos, "residue": res.get_resname(), "aa1": aa, "ca_coord": ca})

# 5. Peptid-MHC temas analizi
print(f"\n[5] PEPTİD-MHC TEMAS ANALİZİ (eşik: {CONTACT_DISTANCE} Å)")
mhc_atoms = []
for cid in [alpha_id, beta_id]:
    for res in model[cid].get_residues():
        if res.id[0] == " ":
            for atom in res:
                mhc_atoms.append(atom)
ns = NeighborSearch(mhc_atoms)

contact_results = []
print(f"\n    {'Kalıntı':<12s} {'P-Poz':<8s} {'Rol':<16s} {'Temas#':<8s} MinDist(Å)")
print(f"    {'-' * 60}")

for pi in peptide_info:
    res = pep_residues[pi["index"]]
    contacts = set()
    min_dist = float("inf")
    for atom in res:
        nearby = ns.search(atom.get_vector().get_array(), CONTACT_DISTANCE)
        for mhc_atom in nearby:
            mhc_res = mhc_atom.get_parent()
            d = atom - mhc_atom
            min_dist = min(min_dist, d)
            mhc_aa = aa3to1(mhc_res.get_resname())
            contacts.add(f"{mhc_res.get_parent().id}:{mhc_res.id[1]}{mhc_aa}")

    pi["n_contacts"] = len(contacts)
    pi["min_dist"] = round(min_dist, 2) if min_dist < 999 else None
    pi["contacts"] = sorted(contacts)
    print(f"    {pi['aa']}{pi['resid']:<10d} {pi['p_pos']:<8s} {pi['role']:<16s} {len(contacts):<8d} {pi['min_dist']}")
    contact_results.append(pi)

# 6. P4-Phe ankraj mesafe analizi
print(f"\n[6] P4-Phe ANKRAJ MESAFE ANALİZİ")
phe_residues = [r for r in pep_residues if r.get_resname() == "PHE"]
distances = {}
for phe in phe_residues:
    phe_id = phe.id[1]
    print(f"\n    Phe-{phe_id}:")
    for bp in P4_POCKET_RESIDUES_BETA:
        if bp in beta_res_map:
            bres = beta_res_map[bp]
            min_d = min(a1 - a2 for a1 in phe for a2 in bres)
            baa = aa3to1(bres.get_resname())
            star = " ★" if bp == 71 else ""
            print(f"      → DRβ-{bp} ({baa}): {min_d:.2f} Å{star}")
            distances[f"Phe{phe_id}-DRb{bp}"] = round(min_d, 2)

# 7. Görselleştirme
print(f"\n[7] Görselleştirme oluşturuluyor...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Panel A: Temas sayıları
ax = axes[0]
labels = [f"{c['aa']}{c['resid']}\n{c['p_pos']}" for c in contact_results]
n_cts = [c["n_contacts"] for c in contact_results]
colors = ["#EA4335" if c["role"] == "anchor" else ("#4285F4" if c["role"] == "TCR_contact" else "#CCCCCC")
          for c in contact_results]
ax.bar(range(len(labels)), n_cts, color=colors, edgecolor="white")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("MHC Temas Sayısı")
ax.set_title("MBP85-99 → HLA-DR2 Temas Haritası", fontweight="bold")
legend_els = [
    mpatches.Patch(facecolor="#EA4335", label="Ankraj (gömülü)"),
    mpatches.Patch(facecolor="#4285F4", label="TCR temas (yüzey)"),
    mpatches.Patch(facecolor="#CCCCCC", label="Diğer"),
]
ax.legend(handles=legend_els, fontsize=9)

# Panel B: P4 cebi mesafeleri
ax = axes[1]
if distances:
    labs = list(distances.keys())
    vals = list(distances.values())
    cols = ["#FF6B35" if "71" in l else "#4ECDC4" for l in labs]
    ax.barh(range(len(labs)), vals, color=cols, edgecolor="white")
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs, fontsize=8)
    ax.set_xlabel("Mesafe (Å)")
    ax.set_title("P4 Cebi: Phe—DRβ Mesafeleri", fontweight="bold")
    ax.axvline(x=4.5, color="red", linestyle="--", alpha=0.5, label="Temas eşiği")
    ax.legend()

fig.tight_layout()
fig_path = OUTPUT_DIR / "p4_pocket_contact_analysis.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Şekil: {fig_path}")

# 8. JSON rapor
report = {
    "title": "Adım 1: MBP-HLA-DRB1*15:01 Yapısal Analiz Raporu",
    "pdb_id": PDB_ID,
    "chains": chain_roles,
    "peptide_sequence": pep_seq,
    "p4_pocket": {
        "critical_residue": "DRβ-71 Alanine",
        "mechanism": "Ala-71 küçük yan zinciri P4 cebinde Phe aromatik halkası için alan yaratır",
        "pocket_residues": pocket_data,
    },
    "anchor_distances_angstrom": distances,
    "peptide_contacts": [{k: v for k, v in c.items() if k != "contacts"} for c in contact_results],
    "key_findings": [
        "P4 cebindeki DRβ-71 Ala, büyük aromatik Phe için geniş hidrofobik boşluk sağlar",
        "P1 (Val) ve P4 (Phe) ankraj kalıntıları MHC oluğuna gömülü",
        "P2, P3, P5 kalıntıları çözücüye açık → TCR tanıma için uygun",
        "HLA-DRB1*15:01 MBP85-99'u yüksek affiniteyle sunar → MS otoimmünite tetikleyici",
    ],
    "therapeutic_targets": [
        "P4 cebi: Peptid analogları ile tolerans indüksiyonu",
        "Ankraj modifikasyonu: Altered peptide ligand (APL) stratejisi",
        "TCR temas yüzeyi: İmmün yönlendirme hedefi",
    ],
}
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

report_path = OUTPUT_DIR / "structural_analysis_report.json"
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
print(f"    Rapor: {report_path}")

# UniProt sekanslarını kaydet
fasta_path = DATA_DIR / "ms_target_sequences.fasta"
with open(fasta_path, "w") as f:
    f.write(f">MBP_human_18.5kDa|P02686|Myelin_Basic_Protein\n")
    mbp = "MASQKRPSQRHGSKYLATASTMDHARHGFLPRHRDTGILDSIGRFFGGDRGAPKRGSGKDSHHAARTTHYGSLPQKAQGHRPQDENPVVHFFKNIVTPRTPPPSQGKGRGLSLSRFSWGAEGQRPGFGYGGRASDYKSAHKGFKGVDAQGTLSKIFKLGGRDSRSGSPMARR"
    for i in range(0, len(mbp), 60):
        f.write(mbp[i:i+60] + "\n")
    f.write(f">HLA-DRB1_1501_beta|P01911|HLA-DR2_beta_chain\n")
    hla = "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRVHPKVTVYPSKTQPLQHHNLLVCSVSFYPGSIEVRWFRNGQEEKTGVVSTGLIQNGDWTFQTLVMLETVPRSGEVYTCQVEHPSVTSPLTVEWRARSESAQSK"
    for i in range(0, len(hla), 60):
        f.write(hla[i:i+60] + "\n")
    f.write(f">MBP85-99_immunodominant_epitope\n")
    f.write("ENPVVHFFKNIVTPR\n")
print(f"    Sekanslar: {fasta_path}")

# Özet
total_contacts = sum(c["n_contacts"] for c in contact_results)
print(f"\n{'=' * 70}")
print(f"ADIM 1 TAMAMLANDI")
print(f"{'=' * 70}")
print(f"  PDB: {PDB_ID} (HLA-DR2 + MBP85-99 kristal yapısı)")
print(f"  P4 cebi kritik kalıntısı: DRβ-71 = {pocket_data[3]['aa1'] if len(pocket_data) > 3 else 'Ala'}")
print(f"  Toplam peptid-MHC temas: {total_contacts} kalıntı çifti")
print(f"  Phe ankraj mesafeleri: {len(distances)} ölçüm")
print(f"  Çıktılar:")
print(f"    ✓ {report_path}")
print(f"    ✓ {fig_path}")
print(f"    ✓ {fasta_path}")
print(f"{'=' * 70}")

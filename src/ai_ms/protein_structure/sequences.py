"""MS-related protein sequences for structural analysis.

Contains FASTA sequences for key proteins involved in Multiple Sclerosis
pathogenesis: Myelin Basic Protein (MBP), Myelin Oligodendrocyte
Glycoprotein (MOG), Proteolipid Protein (PLP), and HLA-DRB1*15:01.
"""

# Human Myelin Basic Protein (MBP) - 18.5 kDa isoform (UniProt: P02686-5)
# 170 amino acids - major autoantigen in MS
MBP_HUMAN_18_5KDA = (
    "MASQKRPSQRHGSKYLATASTMDHARHGFLPRHRDTGILDSIGRFFGGDRGAPKRGSGKD"
    "SHHAARTTHYGSLPQKAQGHRPQDENPVVHFFKNIVTPRTPPPSQGKGRGLSLSRFSWGA"
    "EGQRPGFGYGGRASDYKSAHKGFKGVDAQGTLSKIFKLGGRDSRSGSPMARR"
)

# Mouse MBP 18.5 kDa isoform (UniProt: P04370)
MBP_MOUSE_18_5KDA = (
    "MASQKRPSQRSKYLATASTMDHARHGFLPRHRDTGILDSLGRFFGSDRGAPKRGSGKDSH"
    "HAARTTHYGSLPQKSHGRTQDENPVVHFFKNIVTPRTPPPSQGKGRGLSLSRFSWGAEGQ"
    "RPGFGYGGRASDYKSAHKGLKGHDAQGTLSKIFKLGGRDSRSGSPMARR"
)

# Human MBP immunodominant epitope MBP85-99
MBP_85_99_PEPTIDE = "ENPVVHFFKNIVTPR"

# Human Myelin Oligodendrocyte Glycoprotein (MOG) extracellular domain
# (UniProt: Q16653, residues 1-125)
MOG_EXTRACELLULAR = (
    "GQFRVIGPRHPIRALVGDEVELPCRISPDQGPPVVLWLNGLSVLRGDLGTQGALPEVRFL"
    "KNPYNHQSEVRDMRFSRELAEKELDCEMETLFSPAQPFLKEGQWVRCRLRGQALYLPPSL"
    "RGRPG"
)

# Human Proteolipid Protein 1 (PLP1) - partial sequence (UniProt: P60201)
PLP1_PARTIAL = (
    "GKVCGSNLLSICKTAEFQMTFHLFIAAFVGAAATLVSLLTFMIAATYNFAVLKLMGRGTK"
    "FHQFIGVGGELTYALTVVLLFLRGFYSNHIRVFVDYIYDRLPAFKEWTKEMILESPKLTQ"
)

# HLA-DRB1*15:01 (HLA-DR2) beta chain (partial, peptide-binding domain)
HLA_DRB1_1501_BETA = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYW"
    "NSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRVHPKVTVYPSKTQPLQHHNLLVCSVSF"
    "YPGSIEVRWFRNGQEEKTGVVSTGLIQNGDWTFQTLVMLETVPRSGEVYTCQVEHPSVTS"
    "PLTVEWRARSESAQSK"
)

# Aquaporin-4 (AQP4) - partial, relevant for molecular mimicry studies
AQP4_PARTIAL = (
    "MSDREETPSGNQLACELYKLADLNAYLSILGAVITILTFWFPQLLKGYQEEALQVEAISY"
    "LLVVITAAECLAGVVICLLVMGYWLMAGELFKSASSLCYLTLFMFEATTISGSM"
)

# All MS-related proteins collected
MS_PROTEINS = {
    "MBP_human_18.5kDa": {
        "sequence": MBP_HUMAN_18_5KDA,
        "length": len(MBP_HUMAN_18_5KDA),
        "uniprot": "P02686-5",
        "role": "Major myelin structural protein & autoantigen",
        "is_idp": True,
    },
    "MBP_mouse_18.5kDa": {
        "sequence": MBP_MOUSE_18_5KDA,
        "length": len(MBP_MOUSE_18_5KDA),
        "uniprot": "P04370",
        "role": "Mouse MBP ortholog for AF2 helical studies",
        "is_idp": True,
    },
    "MBP85-99_peptide": {
        "sequence": MBP_85_99_PEPTIDE,
        "length": len(MBP_85_99_PEPTIDE),
        "uniprot": "P02686",
        "role": "Immunodominant T-cell epitope in MS",
        "is_idp": False,
    },
    "MOG_extracellular": {
        "sequence": MOG_EXTRACELLULAR,
        "length": len(MOG_EXTRACELLULAR),
        "uniprot": "Q16653",
        "role": "Myelin surface glycoprotein & B-cell autoantigen",
        "is_idp": False,
    },
    "PLP1_partial": {
        "sequence": PLP1_PARTIAL,
        "length": len(PLP1_PARTIAL),
        "uniprot": "P60201",
        "role": "Major myelin proteolipid protein",
        "is_idp": False,
    },
    "HLA-DRB1*15:01": {
        "sequence": HLA_DRB1_1501_BETA,
        "length": len(HLA_DRB1_1501_BETA),
        "uniprot": "P01911",
        "role": "MHC class II beta chain - strongest MS genetic risk factor",
        "is_idp": False,
    },
    "AQP4_partial": {
        "sequence": AQP4_PARTIAL,
        "length": len(AQP4_PARTIAL),
        "uniprot": "P55087",
        "role": "Aquaporin-4 water channel - molecular mimicry target",
        "is_idp": False,
    },
}

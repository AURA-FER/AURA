SOURCES = ["rafdb", "ferplus", "affectnet", "sfew", "mma"]
HOLDOUTS = ["rafdb", "ferplus", "affectnet", "sfew"]
TARGETS_B = ["ckplus", "jaffe", "sfew", "fer2013", "expw"]
UNSEEN_A = SOURCES[1:]

COMPONENTS = [
    ("1", "erm", "baseline"),
    ("2", "row2_au", r"$+\mathcal{L}_{\mathrm{au}}$"),
    ("3", "row3_anchor", r"$+\mathcal{L}_{\mathrm{anc}}$"),
    ("4", "row4_graph", "+ graph"),
    ("5", "row5_consistency", r"$+\mathcal{L}_{\mathrm{kc}}$"),
    ("6", "row6_style", "+ style"),
    ("7", "aura", r"$+\mathcal{L}_{\mathrm{inv}}$ (full)"),
    ("8", "row8_no_anchor", r"full w/o $\mathcal{L}_{\mathrm{anc}}$"),
    ("9", "row9_no_graph", "full w/o graph"),
]

DESIGNS = [
    ("(a) AU--expression prior", [
        ("prior_none", r"No prior (learned graph, no $\mathcal{L}_{\mathrm{kc}}$)"),
        ("prior_shuffled", "Shuffled FACS prior"),
        ("prior_facs", "FACS prototypes only"),
        ("prior_data", "Data-driven statistics only"),
        ("prior_uniform", r"Uniform $\mathbf{q}$ in $\mathcal{L}_{\mathrm{kc}}$"),
        ("prior_binary", "Binary FACS prior (co-occurring AUs $=0$)"),
        ("prior_quarter", "Co-occurring AUs $=0.25$"),
        ("prior_three_quarters", "Co-occurring AUs $=0.75$"),
        ("prior_rafau", "Empirical RAF-AU prior instead of FACS"),
        ("aura", "FACS + data (full)"),
    ]),
    ("(b) Invariance term", [
        ("row6_style", "None"),
        ("align_mmd", "Global MMD on pooled features"),
        ("align_class", "Class-conditional prototypes"),
        ("aura", "AU-conditional prototypes (full)"),
    ]),
    ("(c) Pseudo AU labels", [
        ("detector_openface", "OpenFace 2.0 (15/16)"),
        ("detector_jaanet", "JAA-Net (BP4D) (11/16)"),
        ("detector_disjoint", "OpenGraphAU w/o CK+, RAF-AU (16/16)"),
        ("aura", "OpenGraphAU (16/16)"),
    ]),
]


def single_source(variant, source="rafdb"):
    return "protocol_a", variant, ["--source", source], source


def leave_one_out(variant):
    return [("protocol_c", variant, ["--holdout", target], f"to_{target}") for target in HOLDOUTS]


def jobs(table):
    if table == 1:
        return [single_source("aura", source) for source in SOURCES]
    if table == 2:
        return [("protocol_b", variant, [], "rafdb") for variant in ("erm", "aura")]
    if table == 3:
        return [job for variant in ("erm", "aura", "aura_swad") for job in leave_one_out(variant)]
    if table == 5:
        variants = [variant for _, variant, _ in COMPONENTS]
    else:
        variants = [variant for _, rows in DESIGNS for variant, _ in rows]
    return [job for variant in variants for job in [single_source(variant), *leave_one_out(variant)]]

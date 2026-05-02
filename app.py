"""Deepfake detection comparison tool — offline Streamlit UI, local heuristics, no APIs."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

# Internal cap so huge camera files stay fast (not shown in the UI).
MAX_ANALYSIS_SIDE = 1024

# Plain-language notes for “How to read the table” (keys match the `check` column).
CHECK_HELP: dict[str, str] = {
    "JPEG re-save mismatch": (
        "The app saves the picture as JPEG again and measures how much pixels "
        "shift. A bigger shift often means the file was compressed or edited "
        "more than once—but normal phone photos can still shift a lot."
    ),
    "edge / texture roughness": (
        "The app looks at edges and texture (busy vs smooth). Filters, blur, "
        "and soft lighting change this score a lot."
    ),
    "relative lightness jitter": (
        "The app checks whether brightness jumps around across the image "
        "compared with the overall brightness. Grain, noise, and uneven "
        "lighting affect this."
    ),
    "Laplacian sharpness": (
        "The app measures **sharpness** using a Laplacian filter on grayscale "
        "(common in photo forensics). Very soft or heavily smoothed images score "
        "differently than crisp ones; extra sharpening can inflate this too."
    ),
    "noise residual strength": (
        "It subtracts a slight blur from the grayscale image and measures leftover "
        "**fine grain**. Heavy denoising, AI cleanup, or sensor noise all shift "
        "this."
    ),
    "8×8 block variance spread": (
        "The image is split into 8×8 tiles; each tile’s brightness variance is "
        "computed, then the tool looks at **how much those variances differ** "
        "across tiles—often larger when compression or patching creates patchy "
        "flat vs busy regions."
    ),
    "spectral HF energy share": (
        "The app takes the **2‑D Fourier transform** of a small grayscale copy and "
        "measures how much signal sits in **high spatial frequencies** (fine "
        "detail vs smooth blobs). Oversmoothing or some generated looks can tilt "
        "this compared with typical camera noise."
    ),
    "EXIF breadcrumb (+0–0.12 if missing)": (
        "If basic camera metadata (EXIF) is present, this adds nothing. If it "
        "is missing—common after screenshots or social apps—a small constant "
        "is added. Missing EXIF is only a weak clue, not proof of editing."
    ),
}

# Short labels for the matplotlib chart (full names stay in the table).
CHART_LABEL_SHORT: dict[str, str] = {
    "JPEG re-save mismatch": "JPEG mismatch",
    "edge / texture roughness": "Edges / texture",
    "relative lightness jitter": "Light jitter",
    "Laplacian sharpness": "Sharpness",
    "noise residual strength": "Noise residual",
    "8×8 block variance spread": "Block spread",
    "spectral HF energy share": "FFT HF share",
}

COMBINED_HELP = (
    "For **deepfake-style comparison**, you care less about one magic number than "
    "about **how two images differ** on the same checks. The **combined score** "
    "(0–1) averages **seven** pixel cues below (each 0–1), then adds the small EXIF "
    "tweak. It does **not** label an image as AI or authentic—it summarizes these "
    "offline signals so you can contrast files side by side."
)


def _table_for_display(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            "check": "Check",
            "score_0_to_1": "Score (0–1)",
            "raw": "Raw value",
        },
    )


def combined_interpretation(score: float) -> str:
    """One short paragraph a student can read next to the numeric score."""
    if score < 0.38:
        return (
            f"**{score:.3f}** is on the **lower** end on this tool’s deepfake-style "
            "cues. Fewer of these pixel checks fired strongly. **That does not mean "
            "“real”**—compare with a second image when you can."
        )
    if score < 0.62:
        return (
            f"**{score:.3f}** is in the **middle**: mixed cues. For comparison-style "
            "screening, **put this next to another photo** (same scene, different "
            "version, or a reference) and look at which checks diverge."
        )
    return (
        f"**{score:.3f}** is on the **higher** end on these cues—more checks show "
        "stronger signals. Useful for **comparison** (which image looks “busier” "
        "to these tests), **not** as proof of a deepfake."
    )


def load_rgb(image_bytes: bytes, max_side: int) -> np.ndarray:
    """RGB array 0–255. Downscales so large photos stay responsive."""
    im = Image.open(BytesIO(image_bytes))
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    arr = np.asarray(im, dtype=np.float32)
    return np.clip(arr, 0, 255)


def has_exif(image_bytes: bytes) -> bool:
    im = Image.open(BytesIO(image_bytes))
    try:
        exif = im.getexif()
        return exif is not None and len(exif) > 0
    except Exception:
        return False


def jpeg_resave_diff(rgb: np.ndarray) -> float:
    buf = BytesIO()
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(
        buf, format="JPEG", quality=90,
    )
    buf.seek(0)
    again = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    return float(np.mean(np.abs(rgb - again)))


def edge_texture(rgb: np.ndarray) -> float:
    g = Image.fromarray(rgb.astype(np.uint8)).convert("L")
    edges = np.asarray(g.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    return float(np.std(edges))


def lightness_variation(rgb: np.ndarray) -> float:
    r, g_chan, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g_chan + 0.114 * blue
    mu = float(lum.mean()) + 1e-9
    return float(lum.std() / mu)


def grayscale(rgb: np.ndarray) -> np.ndarray:
    r, g_chan, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return 0.299 * r + 0.587 * g_chan + 0.114 * blue


def laplacian_variance(rgb: np.ndarray) -> float:
    """Variance of discrete Laplacian (interior pixels); classic sharpness proxy."""
    g = grayscale(rgb).astype(np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = (
        4 * g[1:-1, 1:-1]
        - g[:-2, 1:-1]
        - g[2:, 1:-1]
        - g[1:-1, :-2]
        - g[1:-1, 2:]
    )
    interior = lap[1:-1, 1:-1]
    return float(np.var(interior))


def noise_residual_std(rgb: np.ndarray) -> float:
    """Std of high-frequency residual (grayscale minus Gaussian blur)."""
    im = Image.fromarray(rgb.astype(np.uint8))
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    blur = np.asarray(
        im.convert("L").filter(ImageFilter.GaussianBlur(radius=1.5)),
        dtype=np.float32,
    )
    return float(np.std(gray - blur))


def block_variance_spread(rgb: np.ndarray, tile: int = 8) -> float:
    """Std dev of per-tile luminance variance (patchiness / inconsistent texture)."""
    g = grayscale(rgb).astype(np.float32)
    h, w = g.shape
    if h < tile or w < tile:
        return 0.0
    vars_: list[float] = []
    for i in range(0, h - tile + 1, tile):
        for j in range(0, w - tile + 1, tile):
            blk = g[i : i + tile, j : j + tile]
            vars_.append(float(np.var(blk)))
    if len(vars_) < 4:
        return 0.0
    return float(np.std(vars_))


def spectral_hf_energy_share(rgb: np.ndarray) -> float:
    """Share of FFT power outside the center (fine detail vs very smooth blobs)."""
    g = np.clip(grayscale(rgb), 0, 255).astype(np.uint8)
    pil = Image.fromarray(g, mode="L")
    pil.thumbnail((512, 512), Image.Resampling.LANCZOS)
    gs = np.asarray(pil, dtype=np.float64)
    if gs.shape[0] < 16 or gs.shape[1] < 16:
        return 0.0
    gs = gs - float(np.mean(gs))
    fh, fw = gs.shape
    F = np.fft.fftshift(np.fft.fft2(gs))
    pwr = np.abs(F) ** 2
    total = float(np.sum(pwr)) + 1e-15
    cy, cx = fh // 2, fw // 2
    Y, X = np.indices((fh, fw))
    rad = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2).astype(np.float64)
    rnorm = rad / (rad.max() + 1e-9)
    high_ring = rnorm > 0.52
    return float(np.sum(pwr[high_ring]) / total)


def ela_preview_png(rgb: np.ndarray, jpeg_quality: int = 90, gain: float = 18.0) -> bytes:
    """Amplified JPEG resave residual (classic ELA-style map for forensics demos)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buf = BytesIO()
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(
        buf, format="JPEG", quality=jpeg_quality,
    )
    buf.seek(0)
    recon = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    diff = np.mean(np.abs(rgb - recon), axis=-1)
    scaled = diff * gain
    mx = float(np.percentile(scaled, 99.5)) if scaled.size else 1.0
    mx = max(mx, 1e-6)
    hm = np.clip(scaled / mx, 0, 1)

    fh, fw = hm.shape
    fig_w = 7.0
    fig_h = max(4.0, fig_w * (fh / max(fw, 1)))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=110)
    fig.patch.set_facecolor("#0f172a")
    ax.imshow(hm, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    out = BytesIO()
    fig.savefig(out, format="png", bbox_inches="tight", pad_inches=0.02,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return out.getvalue()


def squash(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.5
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def analyze(image_bytes: bytes) -> dict:
    rgb = load_rgb(image_bytes, MAX_ANALYSIS_SIDE)

    jd = jpeg_resave_diff(rgb)
    es = edge_texture(rgb)
    lv = lightness_variation(rgb)
    lap = laplacian_variance(rgb)
    nr = noise_residual_std(rgb)
    bvs = block_variance_spread(rgb)
    hf = spectral_hf_energy_share(rgb)

    s_jpeg = squash(jd, 8.0, 35.0)
    s_edge = squash(es, 3.0, 55.0)
    s_light = squash(lv, 0.02, 0.35)
    s_lap = squash(lap, 90.0, 2200.0)
    s_noise = squash(nr, 1.8, 17.0)
    s_block = squash(bvs, 0.35, 42.0)
    s_hf = squash(hf, 0.01, 0.11)

    if has_exif(image_bytes):
        s_exif = 0.0
        raw_exif = "yes"
    else:
        s_exif = 0.12
        raw_exif = "no"

    core_scores = [s_jpeg, s_edge, s_light, s_lap, s_noise, s_block, s_hf]
    avg_core = sum(core_scores) / len(core_scores)
    combined = round(min(1.0, avg_core + s_exif), 3)

    ela_png = ela_preview_png(rgb)

    table = pd.DataFrame(
        [
            {
                "check": "JPEG re-save mismatch",
                "score_0_to_1": round(s_jpeg, 3),
                "raw": round(jd, 2),
            },
            {
                "check": "edge / texture roughness",
                "score_0_to_1": round(s_edge, 3),
                "raw": round(es, 2),
            },
            {
                "check": "relative lightness jitter",
                "score_0_to_1": round(s_light, 3),
                "raw": round(lv, 4),
            },
            {
                "check": "Laplacian sharpness",
                "score_0_to_1": round(s_lap, 3),
                "raw": round(lap, 1),
            },
            {
                "check": "noise residual strength",
                "score_0_to_1": round(s_noise, 3),
                "raw": round(nr, 2),
            },
            {
                "check": "8×8 block variance spread",
                "score_0_to_1": round(s_block, 3),
                "raw": round(bvs, 2),
            },
            {
                "check": "spectral HF energy share",
                "score_0_to_1": round(s_hf, 3),
                "raw": round(hf, 4),
            },
            {
                "check": "EXIF breadcrumb (+0–0.12 if missing)",
                "score_0_to_1": round(s_exif, 3),
                "raw": raw_exif,
            },
        ],
    )

    interpretation = combined_interpretation(combined)

    return {
        "table": table,
        "combined": combined,
        "interpretation": interpretation,
        "ela_png": ela_png,
    }


def _static_bar_chart_png(
    labels: list[str],
    vals_a: list[float],
    vals_b: list[float] | None,
) -> bytes:
    """Non-interactive chart as PNG (no hover / zoom in the browser)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(len(labels), 1)
    fig_w = min(16.0, max(9.0, 1.35 * n))
    fig, ax = plt.subplots(figsize=(fig_w, 4.8), dpi=120)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#ffffff")

    x = np.arange(len(labels))
    w = 0.34
    c_a, c_b = "#4f46e5", "#ea580c"
    ax.bar(
        x - (w / 2 if vals_b else 0),
        vals_a,
        w if vals_b else 0.55,
        label="Primary",
        color=c_a,
        edgecolor="#312e81",
        linewidth=0.6,
        zorder=3,
    )
    if vals_b is not None:
        ax.bar(
            x + w / 2,
            vals_b,
            w,
            label="Comparison",
            color=c_b,
            edgecolor="#9a3412",
            linewidth=0.6,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9, color="#334155")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Signal strength (0 = mild, 1 = strong)", fontsize=11,
                  color="#475569")
    ax.set_title(
        "Deepfake-style cue comparison — seven pixel checks (0–1)",
        fontsize=12,
        fontweight="600",
        color="#0f172a",
        pad=12,
    )
    ax.axhline(0, color="#cbd5e1", linewidth=0.8, zorder=1)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94a3b8", zorder=0)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=10)
    for s in ax.spines.values():
        s.set_color("#e2e8f0")
    plt.tight_layout()
    out = BytesIO()
    fig.savefig(out, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out.getvalue()


def _inject_style() -> None:
    st.markdown(
        """
<style>
  html, body, .stApp {
    font-family: "Segoe UI", "Inter", ui-sans-serif, system-ui, -apple-system,
      Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 17px;
    line-height: 1.55;
    color: #334155;
  }
  .stApp {
    background: linear-gradient(160deg, #eef2ff 0%, #fdf4ff 38%, #ecfeff 100%);
  }
  [data-testid="stHeader"] {
    background: rgba(255,255,255,0.72);
    backdrop-filter: blur(10px);
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.92) !important;
    border-radius: 18px !important;
    border: 1px solid #c7d2fe !important;
    box-shadow: 0 8px 30px rgba(79, 70, 229, 0.08);
    padding: 0.6rem 1.1rem 1.1rem 1.1rem;
  }
  .hero-wrap {
    padding: 0.2rem 0 1.1rem 0;
    border-left: 5px solid #4f46e5;
    padding-left: 1rem;
  }
  .hero-wrap h1 {
    margin: 0;
    font-weight: 800;
    letter-spacing: -0.04em;
    font-size: 2.15rem;
    background: linear-gradient(90deg, #4f46e5, #db2777, #0891b2);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    color: transparent;
  }
  .hero-wrap .hero-tagline {
    margin: 0.35rem 0 0 0;
    color: #5b21b6;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.01em;
  }
  .hero-wrap p:not(.hero-tagline) {
    margin: 0.65rem 0 0 0;
    color: #475569;
    font-size: 1.08rem;
    max-width: 44rem;
  }
  div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff 0%, #eef2ff 100%);
    border: 1px solid #a5b4fc;
    border-radius: 14px;
    padding: 0.85rem 1.05rem;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.12);
  }
  div[data-testid="stMetric"] label {
    color: #64748b !important;
    font-size: 0.95rem !important;
  }
  div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    background: linear-gradient(90deg, #4f46e5, #db2777);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    color: transparent;
    font-weight: 800 !important;
    font-size: 1.85rem !important;
  }
  .stButton > button {
    border-radius: 14px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 0.55rem 1.25rem !important;
    background: linear-gradient(90deg, #4f46e5, #7c3aed) !important;
    border: none !important;
    color: #ffffff !important;
  }
  .stButton > button:hover {
    filter: brightness(1.06);
    color: #ffffff !important;
  }
  [data-testid="stExpander"] {
    border: 1px solid #e9d5ff !important;
    border-radius: 12px !important;
    background: rgba(255,255,255,0.85) !important;
  }
  h1, h2, h3, h4, h5, h6 {
    color: #1e1b4b !important;
    letter-spacing: -0.02em;
  }
</style>
""",
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Deepfake detection comparison",
    layout="wide",
    initial_sidebar_state="collapsed",
)
_inject_style()

st.markdown(
    """
<div class="hero-wrap">
  <h1>Deepfake Detector</h1>
  <p class="hero-tagline">A deepfake detection comparison tool</p>
  <p>
    This app is built around <strong>comparison</strong>: you run the same
    offline checks on two images—including classic-style <strong>Error Level Analysis</strong>
    (JPEG resave map), an <strong>FFT</strong>-based high-frequency cue, and other
    pixel signals—and see side by side where they differ. Typical workflow: contrast
    a <strong>suspect</strong> file against a <strong>reference</strong> or two candidates.
  </p>
  <p>
    Everything stays on your computer. Scores are <strong>0–1 cues</strong>, not
    proof of AI or authenticity. One image gives a profile; <strong>two images</strong>
    give a real side-by-side detection comparison on the same measures.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown("##### Compare images (deepfake-style cues)")
    st.caption(
        "Best use: upload two photos—e.g. a questioned image and a known-good "
        "reference, or two versions of the same claim—then compare scores and bars."
    )
    u1, u2 = st.columns(2)
    with u1:
        upload_a = st.file_uploader(
            "Primary image (required)",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            help="First file to scan with the same offline checks as the optional second image.",
        )
    with u2:
        upload_b = st.file_uploader(
            "Image to compare (recommended)",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            help="Second file for side-by-side detection comparison: combined scores, tables, and bar chart.",
        )

pv1, pv2 = st.columns(2)
with pv1:
    if upload_a is not None:
        st.image(upload_a, use_column_width=True)
with pv2:
    if upload_b is not None:
        st.image(upload_b, use_column_width=True)

if upload_a is None:
    st.stop()

run = st.button("Run detection comparison", type="primary", use_container_width=True)
if not run:
    st.caption("Choose at least the primary image, then run the comparison.")
    st.stop()

with st.spinner("Analyzing…"):
    ra = analyze(upload_a.getvalue())
    rb = analyze(upload_b.getvalue()) if upload_b is not None else None

with st.container(border=True):
    st.markdown("##### Detection comparison results")
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Combined cue score · primary image", f"{ra['combined']:.3f}")
        st.markdown(ra["interpretation"])
    with m2:
        if rb:
            st.metric("Combined cue score · comparison image", f"{rb['combined']:.3f}")
            st.markdown(rb["interpretation"])
        else:
            st.metric("Comparison image", "—")
            st.info(
                "**Comparison mode:** add a second image above to see a full "
                "deepfake-style **detection comparison**—two combined scores, two "
                "tables, ELA previews, FFT cue, overlapping bars across **seven** checks."
            )

    if rb is not None:
        ta = ra["table"].iloc[:-1].reset_index(drop=True)
        tb = rb["table"].iloc[:-1].reset_index(drop=True)
        gap = (
            ta["score_0_to_1"].astype(float) - tb["score_0_to_1"].astype(float)
        ).abs()
        imax = int(gap.argmax())
        top_name = str(ta.iloc[imax]["check"])
        top_d = float(gap.iloc[imax])
        st.info(
            f"**Where they differ most:** “{top_name}” has the largest gap between "
            f"the two images on this run (Δ ≈ **{top_d:.3f}** on each cue’s 0–1 scale)."
        )

    st.markdown("###### How the combined score fits comparison screening")
    st.markdown(COMBINED_HELP)
    with st.expander("What each row in the table means (detection cues)", expanded=False):
        for cname, helpt in CHECK_HELP.items():
            st.markdown(f"**{cname}**  \n{helpt}")

    st.markdown("**Per-image cues · primary**")
    st.caption(
        "Each **Score (0–1)** is this tool’s own scale for that cue—use it to "
        "**compare** rows against the other image. Higher ≠ “confirmed fake.”"
    )
    st.dataframe(
        _table_for_display(ra["table"]),
        hide_index=True,
        use_container_width=True,
        height=min(420, 56 + len(ra["table"]) * 38),
    )

    if rb:
        st.markdown("**Per-image cues · comparison**")
        st.dataframe(
            _table_for_display(rb["table"]),
            hide_index=True,
            use_container_width=True,
            height=min(420, 56 + len(rb["table"]) * 38),
        )

    st.markdown("##### Forensic preview · ELA-style map")
    st.caption(
        "Each map shows **where pixels move** when we JPEG-save the crop again "
        "(Error Level Analysis style). Uneven hotspots can hint at pasted areas or "
        "mixed compression—**compare** layouts between images; still not AI proof."
    )
    eco1, eco2 = st.columns(2 if rb else 1)
    with eco1:
        st.image(
            BytesIO(ra["ela_png"]),
            use_column_width=True,
        )
        st.caption("Primary · JPEG resave residual (amplified)")
    if rb:
        with eco2:
            st.image(
                BytesIO(rb["ela_png"]),
                use_column_width=True,
            )
            st.caption("Comparison · JPEG resave residual (amplified)")

    st.markdown("**Side-by-side comparison · seven core cues**")
    st.caption(
        "Same seven checks as in the tables (EXIF is only in the combined score). "
        "Compare bar height per cue—not a fake/real label."
    )
    core_a = ra["table"].iloc[:-1]
    checks = [
        CHART_LABEL_SHORT.get(name, name) for name in core_a["check"].tolist()
    ]
    vals_a = core_a["score_0_to_1"].astype(float).tolist()
    if rb is not None:
        core_b = rb["table"].iloc[:-1]
        vals_b = core_b["score_0_to_1"].astype(float).tolist()
    else:
        vals_b = None
    png = _static_bar_chart_png(checks, vals_a, vals_b)
    st.image(BytesIO(png), use_column_width=True)

import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress
import matplotlib.pyplot as plt
import io

# ---------------------------------------------------------
# 1. إعدادات الصفحة ودعم اللغة العربية الصحيح (RTL + LTR Isolation)
# ---------------------------------------------------------
st.set_page_config(
    page_title="حاسبة ومحاكية الامتزاز الكيميائي الشاملة",
    page_icon="🧪",
    layout="wide"
)

st.markdown("""
<style>
    html, body, [class*="css"] {
        direction: rtl;
        text-align: right;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        direction: rtl;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        font-weight: bold;
    }
    .rtl-box {
        direction: rtl;
        text-align: right;
        background-color: #f8fafc;
        border-right: 4px solid #0284c7;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 12px;
        line-height: 1.9;
        color: #1e293b;
        font-size: 15.5px;
    }
    .rtl-box h4 {
        margin: 0 0 8px 0;
        color: #0369a1;
        font-size: 17px;
    }
    .ltr {
        direction: ltr;
        unicode-bidi: isolate;
        display: inline-block;
        font-weight: 600;
        color: #0f172a;
    }
    .main-banner {
        direction: rtl;
        text-align: right;
        background: linear-gradient(90deg, #f0f9ff 0%, #e0f2fe 100%);
        border-right: 5px solid #0284c7;
        padding: 16px 20px;
        border-radius: 8px;
        margin-bottom: 18px;
    }
</style>
""", unsafe_allow_html=True)

R_GAS = 8.314  # J/(mol·K)

def ltr(text: str) -> str:
    """عزل أي رمز أو رقم أو معادلة إنجليزية داخل النص العربي."""
    return f'<span class="ltr" dir="ltr">{text}</span>'

# ---------------------------------------------------------
# 2. دوال النماذج الرياضية للامتزاز (Isotherm Models)
# ---------------------------------------------------------
def langmuir_func(Ce, qmax, KL):
    return (qmax * KL * Ce) / (1.0 + KL * Ce)

def freundlich_func(Ce, KF, n):
    return KF * (Ce ** (1.0 / n))

def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    rmse = np.sqrt(ss_res / n)
    chi2 = np.sum(((y_true - y_pred) ** 2) / np.where(y_pred == 0, 1e-12, y_pred))
    return r2, rmse, chi2

def fit_isotherms_linear_and_nonlinear(Ce, qe, T_C):
    T_K = T_C + 273.15
    results = {}

    # 1. Langmuir
    slope_L, intercept_L, r_L, _, _ = linregress(Ce, Ce / qe)
    qmax_lin = 1.0 / slope_L
    KL_lin = slope_L / intercept_L
    r2_L_lin = r_L ** 2
    try:
        popt_L, _ = curve_fit(langmuir_func, Ce, qe, p0=[qmax_lin, max(KL_lin, 1e-4)], maxfev=10000)
        qmax_nl, KL_nl = popt_L
        r2_L_nl, rmse_L_nl, chi2_L_nl = calc_metrics(qe, langmuir_func(Ce, *popt_L))
    except Exception:
        qmax_nl, KL_nl, r2_L_nl, rmse_L_nl, chi2_L_nl = qmax_lin, KL_lin, r2_L_lin, np.nan, np.nan

    RL = 1.0 / (1.0 + KL_nl * np.max(Ce))
    results["Langmuir"] = {
        "linear": {"qmax (mg/g)": qmax_lin, "KL (L/mg)": KL_lin, "R²": r2_L_lin},
        "nonlinear": {"qmax (mg/g)": qmax_nl, "KL (L/mg)": KL_nl, "RL (at Cmax)": RL, "R²": r2_L_nl, "RMSE": rmse_L_nl, "χ²": chi2_L_nl}
    }

    # 2. Freundlich
    slope_F, intercept_F, r_F, _, _ = linregress(np.log(Ce), np.log(qe))
    inv_n_lin = slope_F
    n_lin = 1.0 / slope_F if slope_F != 0 else np.nan
    KF_lin = np.exp(intercept_F)
    r2_F_lin = r_F ** 2
    try:
        popt_F, _ = curve_fit(freundlich_func, Ce, qe, p0=[KF_lin, max(n_lin, 0.5)], maxfev=10000)
        KF_nl, n_nl = popt_F
        r2_F_nl, rmse_F_nl, chi2_F_nl = calc_metrics(qe, freundlich_func(Ce, *popt_F))
    except Exception:
        KF_nl, n_nl, r2_F_nl, rmse_F_nl, chi2_F_nl = KF_lin, n_lin, r2_F_lin, np.nan, np.nan

    results["Freundlich"] = {
        "linear": {"KF": KF_lin, "1/n": inv_n_lin, "n": n_lin, "R²": r2_F_lin},
        "nonlinear": {"KF": KF_nl, "1/n": 1.0 / n_nl, "n": n_nl, "R²": r2_F_nl, "RMSE": rmse_F_nl, "χ²": chi2_F_nl}
    }

    # 3. Temkin
    slope_T, intercept_T, r_T, _, _ = linregress(np.log(Ce), qe)
    B_lin = slope_T
    bT_lin = (R_GAS * T_K) / B_lin if B_lin != 0 else np.nan
    KT_lin = np.exp(intercept_T / B_lin) if B_lin != 0 else np.nan
    r2_T_lin = r_T ** 2
    results["Temkin"] = {
        "linear": {"bT (J/mol)": bT_lin, "KT (L/mg)": KT_lin, "B": B_lin, "R²": r2_T_lin}
    }

    # 4. Dubinin-Radushkevich (D-R)
    eps = R_GAS * T_K * np.log(1.0 + 1.0 / Ce)
    slope_D, intercept_D, r_D, _, _ = linregress(eps ** 2, np.log(qe))
    bD_lin = -slope_D
    qD_lin = np.exp(intercept_D)
    ED_lin = 1.0 / np.sqrt(2.0 * bD_lin) if bD_lin > 0 else np.nan
    r2_D_lin = r_D ** 2
    results["D-R"] = {
        "linear": {"qD (mg/g)": qD_lin, "bD (mol²/J²)": bD_lin, "ED (J/mol)": ED_lin, "R²": r2_D_lin}
    }

    # 5. Halsey
    slope_H, intercept_H, r_H, _, _ = linregress(np.log(Ce), np.log(qe))
    n_H = -1.0 / slope_H if slope_H != 0 else np.nan
    KH_H = np.exp(intercept_H * n_H) if not np.isnan(n_H) else np.nan
    r2_H_lin = r_H ** 2
    results["Halsey"] = {
        "linear": {"n": n_H, "KH": KH_H, "R²": r2_H_lin}
    }

    return results

# ---------------------------------------------------------
# 3. العنوان الرئيسي وحقول الإدخال العامة (قابلة للتخصيص لكل طالب)
# ---------------------------------------------------------
st.markdown("""
<div class="main-banner">
    <h2 style="margin:0; color:#0c4a6e;">🧪 منصة تحليل ونمذجة الامتزاز الكيميائي الشاملة</h2>
    <p style="margin:6px 0 0 0; color:#334155;">إعداد وإشراف: <b>د. إيمان مصطفى البكري</b> — أداة بحثية عامة لحساب وتفسير نماذج الإيزوثيرم الخمسة، الحركية، والترموديناميك</p>
</div>
""", unsafe_allow_html=True)

with st.expander("⚙️ بيانات الدراسة الأساسية (اضغط لتخصيص اسم مادتك والملوّث ودرجة الحرارة)", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        adsorbent_name = st.text_input(
            "اسم المادة المازّة (اختياري):",
            value="",
            placeholder="مثال: تفل قصب السكر، كربون منشط، كيتوزان..."
        )
    with col2:
        adsorbate_name = st.text_input(
            "اسم المادة الملوّثة / الممتزّة (اختياري):",
            value="",
            placeholder="مثال: أزرق الميثيلين، أيونات الرصاص..."
        )
    with col3:
        T_celsius = st.number_input("درجة حرارة تجربة الإيزوثيرم (°C):", value=25.0, step=5.0)

    col4, col5 = st.columns(2)
    with col4:
        mass_g = st.number_input("كتلة المادة المازّة m (g):", value=0.20, min_value=0.0001, step=0.05, format="%.4f")
    with col5:
        volume_L = st.number_input("حجم المحلول V (L):", value=0.10, min_value=0.0001, step=0.05, format="%.4f")

# أسماء افتراضية مهنية في حال ترك الطالب الخانة فارغة
display_adsorbent = adsorbent_name.strip() if adsorbent_name.strip() else "المادة المازّة المدروسة"
display_adsorbate = adsorbate_name.strip() if adsorbate_name.strip() else "المادة الممتزّة (الملوّث)"

tabs = st.tabs([
    "1️⃣ الإيزوثيرم والنماذج الخمسة",
    "2️⃣ الدراسة الترموديناميكية",
    "3️⃣ الدراسة الحركية (PFO & PSO)",
    "4️⃣ التفسير العلمي التلقائي"
])

# ---------------------------------------------------------
# التبويب الأول: الإيزوثيرم والنماذج الخمسة
# ---------------------------------------------------------
with tabs[0]:
    st.markdown(f"### بيانات التوازن — {display_adsorbate} على {display_adsorbent} عند {ltr(f'{T_celsius:.1f} °C')}", unsafe_allow_html=True)

    default_data = pd.DataFrame({
        "C0 (mg/L)": [100.0, 200.0, 300.0, 400.0, 500.0],
        "Ce (mg/L)": [1.90, 17.50, 37.80, 69.70, 139.20]
    })

    st.write("يمكنك تعديل القيم التجريبية أدناه مباشرةً أو إضافة صفوف جديدة:")
    edited_df = st.data_editor(default_data, num_rows="dynamic", use_container_width=True)
    df_calc = edited_df.dropna().copy()
    df_calc = df_calc[(df_calc["C0 (mg/L)"] > 0) & (df_calc["Ce (mg/L)"] > 0) & (df_calc["C0 (mg/L)"] > df_calc["Ce (mg/L)"])]

    if len(df_calc) >= 3:
        df_calc["qe (mg/g)"] = ((df_calc["C0 (mg/L)"] - df_calc["Ce (mg/L)"]) * volume_L) / mass_g
        df_calc["Removal (%)"] = ((df_calc["C0 (mg/L)"] - df_calc["Ce (mg/L)"]) / df_calc["C0 (mg/L)"]) * 100.0

        st.write("### النتائج المحسوبة للتركيز والتوازن")
        st.dataframe(df_calc.style.format("{:.3f}"), use_container_width=True)

        res = fit_isotherms_linear_and_nonlinear(df_calc["Ce (mg/L)"].values, df_calc["qe (mg/g)"].values, T_celsius)

        rows = []
        for model_name, data in res.items():
            lin = data["linear"]
            nl = data.get("nonlinear", {})
            rows.append({
                "النموذج (Model)": model_name,
                "R² (خطي)": round(lin["R²"], 4),
                "R² (غير خطي)": round(nl["R²"], 4) if "R²" in nl else "—",
                "RMSE": round(nl["RMSE"], 3) if "RMSE" in nl else "—",
                "χ²": round(nl["χ²"], 3) if "χ²" in nl else "—",
                "أهم الثوابت (خطي)": ", ".join([f"{k}={v:.4g}" for k, v in lin.items() if k != "R²"])
            })
        summary_df = pd.DataFrame(rows)
        st.write("### مقارنة النماذج الخمسة (خطي vs غير خطي)")
        st.dataframe(summary_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
        Ce_exp = df_calc["Ce (mg/L)"].values
        qe_exp = df_calc["qe (mg/g)"].values
        Ce_smooth = np.linspace(Ce_exp.min(), Ce_exp.max(), 200)

        ax.scatter(Ce_exp, qe_exp, color="black", s=60, zorder=5, label="Experimental Data")
        ax.plot(Ce_smooth, langmuir_func(Ce_smooth, res["Langmuir"]["nonlinear"]["qmax (mg/g)"], res["Langmuir"]["nonlinear"]["KL (L/mg)"]), label="Langmuir (NL)", linewidth=2)
        ax.plot(Ce_smooth, freundlich_func(Ce_smooth, res["Freundlich"]["nonlinear"]["KF"], res["Freundlich"]["nonlinear"]["n"]), "--", label="Freundlich (NL)", linewidth=2)
        ax.set_xlabel("Ce (mg/L)")
        ax.set_ylabel("qe (mg/g)")
        ax.set_title(f"Adsorption Isotherms ({T_celsius}°C)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        st.pyplot(fig)

        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df_calc.to_excel(writer, sheet_name="Experimental_Data", index=False)
            summary_df.to_excel(writer, sheet_name="Isotherm_Models", index=False)
        st.download_button(
            label="📥 تحميل نتائج الإيزوثيرم (Excel)",
            data=output.getvalue(),
            file_name=f"adsorption_isotherms_{T_celsius}C.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    else:
        st.warning("الرجاء إدخال 3 نقاط تجريبية صالحة على الأقل بحيث يكون C0 > Ce > 0.")

# ---------------------------------------------------------
# التبويب الثاني: الدراسة الترموديناميكية
# ---------------------------------------------------------
with tabs[1]:
    st.subheader("حساب المعاملات الترموديناميكية (ΔG°, ΔH°, ΔS°)")
    thermo_default = pd.DataFrame({
        "T (°C)": [25.0, 35.0, 45.0, 55.0],
        "Kc (ثابت التوازن)": [0.259, 0.310, 0.384, 0.410]
    })
    thermo_df = st.data_editor(thermo_default, num_rows="dynamic", use_container_width=True)
    t_clean = thermo_df.dropna().copy()
    t_clean = t_clean[t_clean["Kc (ثابت التوازن)"] > 0]

    if len(t_clean) >= 2:
        t_clean["T (K)"] = t_clean["T (°C)"] + 273.15
        t_clean["1/T (K⁻¹)"] = 1.0 / t_clean["T (K)"]
        t_clean["ln(Kc)"] = np.log(t_clean["Kc (ثابت التوازن)"])
        t_clean["ΔG° (J/mol)"] = -R_GAS * t_clean["T (K)"] * t_clean["ln(Kc)"]

        slope_vh, intercept_vh, r_vh, _, _ = linregress(t_clean["1/T (K⁻¹)"], t_clean["ln(Kc)"])
        dH = -slope_vh * R_GAS
        dS = intercept_vh * R_GAS

        c1, c2, c3 = st.columns(3)
        c1.metric("ΔH° (J/mol)", f"{dH:,.2f}")
        c2.metric("ΔS° (J/mol·K)", f"{dS:,.2f}")
        c3.metric("R² (Van't Hoff)", f"{r_vh**2:.4f}")

        st.dataframe(t_clean.style.format({"T (K)": "{:.2f}", "1/T (K⁻¹)": "{:.6f}", "ln(Kc)": "{:.4f}", "ΔG° (J/mol)": "{:,.2f}"}), use_container_width=True)

        fig_vh, ax_vh = plt.subplots(figsize=(7, 3.8), dpi=150)
        ax_vh.scatter(t_clean["1/T (K⁻¹)"], t_clean["ln(Kc)"], color="crimson", s=60, label="Experimental")
        ax_vh.plot(t_clean["1/T (K⁻¹)"], intercept_vh + slope_vh * t_clean["1/T (K⁻¹)"], color="navy", label="Van't Hoff Fit")
        ax_vh.set_xlabel("1 / T (K⁻¹)")
        ax_vh.set_ylabel("ln(Kc)")
        ax_vh.set_title("Van't Hoff Plot")
        ax_vh.grid(True, alpha=0.3)
        ax_vh.legend()
        st.pyplot(fig_vh)

# ---------------------------------------------------------
# التبويب الثالث: الدراسة الحركية (PFO & PSO)
# ---------------------------------------------------------
with tabs[2]:
    st.subheader("⏱️ نمذجة الحركية (Pseudo-First-Order & Pseudo-Second-Order)")
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        T_kinetic = st.number_input("درجة حرارة تجربة الحركية (°C):", value=float(T_celsius), step=5.0)
    with col_k2:
        qe_exp_input = st.number_input("قيمة التوازن التجريبية qe,exp (mg/g):", value=131.10, min_value=0.01, step=1.0)

    pfo_r2, pso_r2 = np.nan, np.nan
    k1_val, k2_val, qe_pfo, qe_pso = np.nan, np.nan, np.nan, np.nan

    kin_default = pd.DataFrame({
        "t (min)": [5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0],
        "qt (mg/g)": [75.0, 98.0, 115.0, 123.0, 128.0, 130.0, 131.0]
    })
    st.write("أدخل بيانات الزمن (min) والكمية الممتزّة qt (mg/g) لتجربتك:")
    kin_df = st.data_editor(kin_default, num_rows="dynamic", use_container_width=True)
    k_clean = kin_df.dropna().copy()
    k_clean = k_clean[(k_clean["t (min)"] > 0) & (k_clean["qt (mg/g)"] > 0)]

    if len(k_clean) >= 3:
        t_vals = k_clean["t (min)"].values
        qt_vals = k_clean["qt (mg/g)"].values

        # 1. Pseudo-First-Order
        valid_pfo = qt_vals < qe_exp_input
        if np.sum(valid_pfo) >= 2:
            sl1, int1, r1, _, _ = linregress(t_vals[valid_pfo], np.log(qe_exp_input - qt_vals[valid_pfo]))
            k1_val = -sl1
            qe_pfo = np.exp(int1)
            pfo_r2 = r1 ** 2

        # 2. Pseudo-Second-Order
        sl2, int2, r2, _, _ = linregress(t_vals, t_vals / qt_vals)
        qe_pso = 1.0 / sl2
        k2_val = (sl2 ** 2) / int2
        pso_r2 = r2 ** 2

        kin_summary = pd.DataFrame([
            {"النموذج الحركي": "Pseudo-First-Order (PFO)", "qe,cal (mg/g)": round(qe_pfo, 3), "الثابت": f"k1 = {k1_val:.5f} min⁻¹", "R²": round(pfo_r2, 4)},
            {"النموذج الحركي": "Pseudo-Second-Order (PSO)", "qe,cal (mg/g)": round(qe_pso, 3), "الثابت": f"k2 = {k2_val:.5f} g/(mg·min)", "R²": round(pso_r2, 4)}
        ])
        st.dataframe(kin_summary, use_container_width=True)

        fig_kin, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
        if np.sum(valid_pfo) >= 2:
            ax1.scatter(t_vals[valid_pfo], np.log(qe_exp_input - qt_vals[valid_pfo]), color="teal", label="Experimental")
            ax1.plot(t_vals[valid_pfo], int1 + sl1 * t_vals[valid_pfo], color="orange", label=f"PFO Fit (R²={pfo_r2:.4f})")
        ax1.set_xlabel("t (min)")
        ax1.set_ylabel("ln(qe - qt)")
        ax1.set_title(f"Pseudo-First-Order ({T_kinetic}°C)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.scatter(t_vals, t_vals / qt_vals, color="purple", label="Experimental")
        ax2.plot(t_vals, int2 + sl2 * t_vals, color="green", label=f"PSO Fit (R²={pso_r2:.4f})")
        ax2.set_xlabel("t (min)")
        ax2.set_ylabel("t / qt (min·g/mg)")
        ax2.set_title(f"Pseudo-Second-Order ({T_kinetic}°C)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        st.pyplot(fig_kin)

# ---------------------------------------------------------
# التبويب الرابع: التفسير العلمي التلقائي العميق (RTL بالكامل + عزل المعادلات)
# ---------------------------------------------------------
with tabs[3]:
    st.subheader("🧠 التفسير العلمي المتكامل للنتائج")

    if len(df_calc) >= 3:
        best_model = summary_df.loc[summary_df["R² (خطي)"].idxmax(), "النموذج (Model)"]
        best_r2 = summary_df["R² (خطي)"].max()
        qmax_val = res["Langmuir"]["nonlinear"]["qmax (mg/g)"]
        KL_val = res["Langmuir"]["nonlinear"]["KL (L/mg)"]
        RL_val = res["Langmuir"]["nonlinear"]["RL (at Cmax)"]
        r2_L_nl = res["Langmuir"]["nonlinear"]["R²"]
        rmse_L = res["Langmuir"]["nonlinear"]["RMSE"]

        KF_val = res["Freundlich"]["linear"]["KF"]
        n_val = res["Freundlich"]["linear"]["n"]
        inv_n_val = res["Freundlich"]["linear"]["1/n"]
        r2_F_nl = res["Freundlich"]["nonlinear"]["R²"]
        rmse_F = res["Freundlich"]["nonlinear"]["RMSE"]

        bT_val = res["Temkin"]["linear"]["bT (J/mol)"]
        KT_val = res["Temkin"]["linear"]["KT (L/mg)"]

        E_val = res["D-R"]["linear"]["ED (J/mol)"]
        qD_val = res["D-R"]["linear"]["qD (mg/g)"]

        n_halsey = res["Halsey"]["linear"]["n"]

        rl_text = "ملائم ومُفضَّل (Favorable)" if 0 < RL_val < 1 else ("خطي" if RL_val == 1 else "غير ملائم")
        n_text = "الامتزاز مُفضَّل فيزيائياً ويدل على سطح غير متجانس بدرجة واضحة" if 0 < inv_n_val < 1 else "الامتزاز غير مفضل عند هذا النطاق من التراكيز"
        ed_text = "امتزاز فيزيائي (Physisorption) تسيطر عليه قوى فان دير فالس والروابط الضعيفة" if E_val < 8000 else ("تبادل أيوني / امتزاز كيميائي متوسط (Chem/Ion-exchange)" if E_val <= 16000 else "امتزاز كيميائي قوي (Chemisorption)")
        nl_winner = "Langmuir" if r2_L_nl >= r2_F_nl else "Freundlich"

        st.markdown(f"""
        <div class="rtl-box">
            <h4>أولاً: تحليل وتفسير نماذج الإيزوثيرم عند درجة حرارة {ltr(f'{T_celsius:.1f} °C')} ({display_adsorbate} على {display_adsorbent})</h4>
            <ul>
                <li><b>النموذج الأفضل تطابقاً (الخطي):</b> حقّق نموذج <b>{best_model}</b> أعلى معامل ارتباط خطي {ltr(f'R² = {best_r2:.4f}')}.</li>
                <li><b>التحقق بالانحدار غير الخطي (الأدق للنشر العلمي):</b> عند مقارنة الخطأ المعياري وملاءمة المنحنى الأصلي، يتفوّق نموذج <b>{nl_winner}</b> ({ltr(f'Langmuir: R² = {r2_L_nl:.4f}, RMSE = {rmse_L:.2f}')} مقابل {ltr(f'Freundlich: R² = {r2_F_nl:.4f}, RMSE = {rmse_F:.2f}')}).</li>
                <li><b>دلالة معاملات {ltr('Langmuir')}:</b> بلغت السعة القصوى للطبقة الأحادية {ltr(f'qmax = {qmax_val:.2f} mg/g')} وثابت الألفة {ltr(f'KL = {KL_val:.4f} L/mg')}. كما بلغ معامل الفصل عند أعلى تركيز {ltr(f'RL = {RL_val:.4f}')}، وبما أن {ltr('0 < RL < 1')} فإن العملية تُصنَّف بأنها <b>{rl_text}</b>.</li>
                <li><b>دلالة معاملات {ltr('Freundlich')}:</b> بلغت سعة الامتزاز التقريبية {ltr(f'KF = {KF_val:.2f}')}، وقيمة مؤشر التجانس {ltr(f'1/n = {inv_n_val:.4f}')} ({ltr(f'n = {n_val:.3f}')})، مما يؤكد أن <b>{n_text}</b>.</li>
                <li><b>دلالة نموذج {ltr('Temkin')}:</b> بلغ ثابت طاقة الربط المرتبط بحرارة الامتزاز {ltr(f'bT = {bT_val:.2f} J/mol')} وثابت التوازن {ltr(f'KT = {KT_val:.3f} L/mg')}، وهو ما يعكس تناقص حرارة الامتزاز خطياً مع زيادة تغطية السطح نتيجة التداخلات بين الجزيئات الممتزّة.</li>
                <li><b>آلية الامتزاز وفق {ltr('Dubinin–Radushkevich (D-R)')}:</b> بلغت السعة النظرية للمسام {ltr(f'qD = {qD_val:.2f} mg/g')} وطاقة الامتزاز الحرّة {ltr(f'ED = {E_val:,.2f} J/mol')} ({ltr(f'{E_val/1000:.2f} kJ/mol')})، مما يُشير إلى أن الآلية الغالبة هي <b>{ed_text}</b>.</li>
                <li><b>دلالة نموذج {ltr('Halsey')}:</b> قيمة {ltr(f'n = {n_halsey:.3f}')} تصف احتمالية الامتزاز متعدد الطبقات على سطح غير متجانس وتتكامل مع دلالات {ltr('Freundlich')}.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    if len(t_clean) >= 2:
        dg_min = t_clean["ΔG° (J/mol)"].min()
        dg_max = t_clean["ΔG° (J/mol)"].max()
        spont_text = "تلقائية (Spontaneous) في جميع الدرجات المدروسة" if dg_max < 0 else ("غير تلقائية في الظروف القياسية (تحتاج طاقة/تحفيز حراري)" if dg_min > 0 else "تتحول من غير تلقائية إلى تلقائية مع ارتفاع درجة الحرارة")
        dh_text = "ماصّة للحرارة (Endothermic)؛ لذا تتحسّن السعة عادةً برفع درجة الحرارة" if dH > 0 else "طاردة للحرارة (Exothermic)؛ لذا يُفضَّل العمل عند درجات حرارة منخفضة"
        ds_text = "زيادة العشوائية ودرجة الحرية الجزيئية عند السطح الفاصل صلب–سائل" if dS > 0 else "نقصان العشوائية وزيادة انتظام الجزيئات عند سطح الامتزاز"

        st.markdown(f"""
        <div class="rtl-box">
            <h4>ثانياً: التحليل الترموديناميكي ({ltr("Van't Hoff")})</h4>
            <ul>
                <li><b>الإنثالبي {ltr(f'ΔH° = {dH:,.2f} J/mol')}:</b> تشير الإشارة إلى أن عملية الامتزاز <b>{dh_text}</b>.</li>
                <li><b>الإنتروبي {ltr(f'ΔS° = {dS:,.2f} J/(mol·K)')}:</b> تشير الإشارة إلى <b>{ds_text}</b>.</li>
                <li><b>الطاقة الحرّة لجبس {ltr('ΔG°')}:</b> تتراوح بين {ltr(f'{dg_min:,.2f}')} و{ltr(f'{dg_max:,.2f} J/mol')}، مما يدل على أن العملية <b>{spont_text}</b>.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    if not np.isnan(pso_r2) and not np.isnan(pfo_r2):
        best_kin = "Pseudo-Second-Order (PSO)" if pso_r2 >= pfo_r2 else "Pseudo-First-Order (PFO)"
        diff_pso = abs(qe_pso - qe_exp_input)
        diff_pfo = abs(qe_pfo - qe_exp_input) if not np.isnan(qe_pfo) else np.nan
        kin_interp = (
            "يتوافق مع افتراض أن الخطوة المحدِّدة لسرعة الامتزاز تعتمد على التفاعل أو التشارك الإلكتروني بين المواقع النشطة وجزيئات الملوّث"
            if best_kin == "Pseudo-Second-Order (PSO)"
            else "يتوافق مع امتزاز سريع في المراحل الأولى يعتمد خطياً على تركيز المواقع الشاغرة"
        )
        st.markdown(f"""
        <div class="rtl-box">
            <h4>ثالثاً: التحليل الحركي عند درجة حرارة {ltr(f'{T_kinetic:.1f} °C')}</h4>
            <ul>
                <li><b>النموذج الحركي الأنسب:</b> نموذج <b>{ltr(best_kin)}</b> بمعامل ارتباط {ltr(f'R²(PSO) = {pso_r2:.4f}')} مقابل {ltr(f'R²(PFO) = {pfo_r2:.4f}')}.</li>
                <li><b>تقارب السعة المحسوبة مع التجريبية ({ltr(f'qe,exp = {qe_exp_input:.2f} mg/g')}):</b> في نموذج {ltr('PSO')} بلغت {ltr(f'qe,cal = {qe_pso:.2f} mg/g')} (فارق مطلق {ltr(f'{diff_pso:.2f} mg/g')})، بينما في {ltr('PFO')} بلغت {ltr(f'qe,cal = {qe_pfo:.2f} mg/g')} (فارق مطلق {ltr(f'{diff_pfo:.2f} mg/g')}).</li>
                <li><b>التفسير الميكانيكي:</b> {kin_interp}.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

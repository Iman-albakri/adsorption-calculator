import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress
import matplotlib.pyplot as plt
import io

# ---------------------------------------------------------
# 1. إعدادات الصفحة ودعم اللغة العربية (RTL)
# ---------------------------------------------------------
st.set_page_config(
    page_title="حاسبة ومحاكية الامتزاز الكيميائي الشاملة",
    page_icon="🧪",
    layout="wide"
)

st.markdown("""
<style>
    html, body, [class*="css"]  {
        direction: rtl;
        text-align: right;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

R_GAS = 8.314  # J/(mol·K)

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
# 3. واجهة التطبيق الرئيسية
# ---------------------------------------------------------
st.title("🧪 منصة تحليل ونمذجة الامتزاز الكيميائي الشاملة")
st.markdown("إعداد وإشراف: **د. إيمان مصطفى البكري** — أداة بحثية تفاعلية لحساب وتفسير **نماذج الإيزوثيرم الخمسة، الحركية، والترموديناميك**")

with st.sidebar:
    st.header("⚙️ معلومات الدراسة الأساسية")
    adsorbent_name = st.text_input("اسم المادة المازّة (Adsorbent)", value="تفل قصب السكر غير المعالج")
    adsorbate_name = st.text_input("اسم المادة الملوّثة / الممتزّة (Adsorbate)", value="أزرق الميثيلين (Methylene Blue)")
    T_celsius = st.number_input("درجة الحرارة (°C)", value=25.0, step=5.0)
    mass_g = st.number_input("كتلة المادة المازّة m (g)", value=0.20, min_value=0.0001, step=0.05, format="%.4f")
    volume_L = st.number_input("حجم المحلول V (L)", value=0.10, min_value=0.0001, step=0.05, format="%.4f")
    st.divider()
    st.info("يتم حساب كمية الامتزاز تلقائياً وفق المعادلة:\n$$q_e = \\frac{(C_0 - C_e) \\cdot V}{m}$$\nونسبة الإزالة:\n$$R\\% = \\frac{C_0 - C_e}{C_0} \\times 100$$")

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
    st.subheader(f"بيانات التوازن — {adsorbent_name} / {adsorbate_name} عند {T_celsius} °C")

    default_data = pd.DataFrame({
        "C0 (mg/L)": [100.0, 200.0, 300.0, 400.0, 500.0],
        "Ce (mg/L)": [1.90, 17.50, 37.80, 69.70, 139.20]
    })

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
        ax.set_title(f"Adsorption Isotherms ({adsorbate_name} on {adsorbent_name}, {T_celsius}°C)")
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
    st.write("أدخل بيانات الزمن (min) والكمية الممتزّة $q_t$ (mg/g) لحساب ثوابت السرعة $k_1$ و$k_2$:")

    kinetic_mode = st.radio(
        "اختر وضع العرض:",
        ["إدخال بيانات تجريبية (الزمن t مقابل qt)", "مراجعة ملخص نتائج البحث (تفل قصب السكر)"],
        horizontal=True
    )

    pfo_r2, pso_r2 = np.nan, np.nan
    k1_val, k2_val, qe_pfo, qe_pso = np.nan, np.nan, np.nan, np.nan

    if kinetic_mode == "إدخال بيانات تجريبية (الزمن t مقابل qt)":
        qe_exp_input = st.number_input("قيمة التوازن التجريبية qe,exp (mg/g)", value=131.10, min_value=0.01, step=1.0)
        kin_default = pd.DataFrame({
            "t (min)": [5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0],
            "qt (mg/g)": [75.0, 98.0, 115.0, 123.0, 128.0, 130.0, 131.0]
        })
        kin_df = st.data_editor(kin_default, num_rows="dynamic", use_container_width=True)
        k_clean = kin_df.dropna().copy()
        k_clean = k_clean[(k_clean["t (min)"] > 0) & (k_clean["qt (mg/g)"] > 0)]

        if len(k_clean) >= 3:
            t_vals = k_clean["t (min)"].values
            qt_vals = k_clean["qt (mg/g)"].values

            # 1. Pseudo-First-Order: ln(qe - qt) = ln(qe) - k1 * t
            valid_pfo = qt_vals < qe_exp_input
            if np.sum(valid_pfo) >= 2:
                sl1, int1, r1, _, _ = linregress(t_vals[valid_pfo], np.log(qe_exp_input - qt_vals[valid_pfo]))
                k1_val = -sl1
                qe_pfo = np.exp(int1)
                pfo_r2 = r1 ** 2

            # 2. Pseudo-Second-Order: t/qt = 1/(k2 * qe^2) + t/qe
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
            ax1.set_title("Pseudo-First-Order")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            ax2.scatter(t_vals, t_vals / qt_vals, color="purple", label="Experimental")
            ax2.plot(t_vals, int2 + sl2 * t_vals, color="green", label=f"PSO Fit (R²={pso_r2:.4f})")
            ax2.set_xlabel("t (min)")
            ax2.set_ylabel("t / qt (min·g/mg)")
            ax2.set_title("Pseudo-Second-Order")
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            st.pyplot(fig_kin)
    else:
        st.write("### ملخص نتائج الحركية المرجعية من دراسة تفل قصب السكر غير المعالج")
        ref_kin = pd.DataFrame({
            "C0 (mg/L)": [100, 200, 300, 400, 500],
            "qe,exp (mg/g)": [49.05, 91.25, 131.10, 165.15, 180.40],
            "PFO: qe,cal (mg/g)": [4.27, 8.28, 16.40, 14.93, 17.43],
            "PFO: k1 (min⁻¹)": [0.023, 0.025, 0.033, 0.0359, 0.0386],
            "PFO: R²": [0.981, 0.942, 0.967, 0.893, 0.9354],
            "PSO: qe,cal (mg/g)": [49.50, 92.59, 133.33, 166.67, 181.81],
            "PSO: k2 (g/mg·min)": [0.012, 0.0065, 0.00405, 0.005, 0.00445],
            "PSO: R²": [0.9997, 0.9997, 0.9998, 0.9999, 0.9999]
        })
        st.dataframe(ref_kin, use_container_width=True)
        st.success("تتطابق قيم $q_{e,\\text{cal}}$ في نموذج **Pseudo-Second-Order** بدقة عالية جداً مع القيم التجريبية $q_{e,\\text{exp}}$ عبر جميع التراكيز ($R^2 \\ge 0.9997$).")

# ---------------------------------------------------------
# التبويب الرابع: التفسير العلمي التلقائي
# ---------------------------------------------------------
with tabs[3]:
    st.subheader("🧠 التفسير العلمي الآلي للنتائج")
    if len(df_calc) >= 3:
        best_model = summary_df.loc[summary_df["R² (خطي)"].idxmax(), "النموذج (Model)"]
        best_r2 = summary_df["R² (خطي)"].max()
        n_val = res["Freundlich"]["linear"]["n"]
        inv_n_val = res["Freundlich"]["linear"]["1/n"]
        E_val = res["D-R"]["linear"]["ED (J/mol)"]
        RL_val = res["Langmuir"]["nonlinear"]["RL (at Cmax)"]

        st.markdown(f"""
        * **أفضل نموذج إيزوثيرم عند {T_celsius} °C:** نموذج **{best_model}** بمعامل ارتباط خطي ($R^2 = {best_r2:.4f}$).
        * **طبيعة السطح من Freundlich:** قيمة $1/n = {inv_n_val:.4f}$ وقيمة $n = {n_val:.3f}$؛ {"مما يدل على أن الامتزاز **مُفضَّل فيزيائياً (Favorable)** ويميل السطح إلى عدم التجانس." if 0 < inv_n_val < 1 else "مما يدل على أن الامتزاز غير مفضل عند هذا النطاق."}
        * **معامل الفصل $R_L$ من Langmuir:** القيمة المحسوبة عند أعلى تركيز هي $R_L = {RL_val:.4f}$ ({"ملائم ومفضّل لأن $0 < R_L < 1$" if 0 < RL_val < 1 else "غير ملائم"}).
        * **آلية الامتزاز من طاقة Dubinin–Radushkevich ($E_D$):** القيمة المحسوبة هي $E_D = {E_val:,.2f}\\text{{ J/mol}}$ ({"أقل من 8 kJ/mol، مما يشير إلى **امتزاز فيزيائي (Physisorption)**" if E_val < 8000 else "بين 8 و16 kJ/mol مما يشير إلى تبادل أيوني / امتزاز كيميائي"}).
        """)
    if len(t_clean) >= 2:
        st.markdown(f"""
        * **التفسير الترموديناميكي (Van't Hoff):**
          * إشارة **$\\Delta H^\\circ = {dH:,.2f}\\text{{ J/mol}}$** تشير إلى أن العملية **{"ماصّة للحرارة (Endothermic)" if dH > 0 else "طاردة للحرارة (Exothermic)"}**.
          * إشارة **$\\Delta S^\\circ = {dS:,.2f}\\text{{ J/mol·K}}$** تشير إلى **{"زيادة العشوائية" if dS > 0 else "نقصان العشوائية"}** عند سطح التماس بين الصلب والسائل.
        """)
    if not np.isnan(pso_r2) and not np.isnan(pfo_r2):
        best_kin = "Pseudo-Second-Order (PSO)" if pso_r2 >= pfo_r2 else "Pseudo-First-Order (PFO)"
        st.markdown(f"""
        * **التفسير الحركي:** النموذج الأكثر تطابقاً هو **{best_kin}** ($R^2_{{\\text{{PSO}}}} = {pso_r2:.4f}$ مقابل $R^2_{{\\text{{PFO}}}} = {pfo_r2:.4f}$).
        """)

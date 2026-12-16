import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.optimize import curve_fit

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(
    page_title="Population Growth Simulator",
    page_icon="🌍",
    layout="wide"
)

st.markdown("""
<style>
    .main {background-color: #0e1117;}
    [data-testid="stMetric"] {
        background: #171c27;
        border: 1px solid #293244;
        padding: 16px;
        border-radius: 12px;
    }
    .project-note {
        background: #172333;
        border-left: 4px solid #29b6a6;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# DATASET: SAME LOGIC AS THE JUPYTER NOTEBOOK
# -------------------------------------------------
@st.cache_data
def create_dataset():
    np.random.seed(42)
    years = np.arange(1926, 2026)
    population = 500000
    data = []

    for i, year in enumerate(years):
        if i == 0:
            births = 0
            deaths = 0
            migration = 0
            growth_rate = 0
        else:
            birth_rate = max(0.012, 0.025 - i * 0.00013)
            death_rate = 0.007 + i * 0.000015

            births = int(population * birth_rate)
            deaths = int(population * death_rate)
            migration = np.random.randint(-1000, 2500)

            previous_population = population
            population = population + births - deaths + migration
            growth_rate = ((population - previous_population) / previous_population) * 100

        data.append({
            "Year": year,
            "Population": population,
            "Births": births,
            "Deaths": deaths,
            "Migration": migration,
            "Growth_Rate": round(growth_rate, 2)
        })

    return pd.DataFrame(data)


df = create_dataset()

# -------------------------------------------------
# MATHEMATICAL MODELS: SAME THREE APPROACHES
# -------------------------------------------------
X = (df["Year"] - 1926).to_numpy()
y = df["Population"].to_numpy()

linear_model = LinearRegression()
linear_model.fit(X.reshape(-1, 1), y)
linear_pred = linear_model.predict(X.reshape(-1, 1))

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X.reshape(-1, 1))
poly_model = LinearRegression()
poly_model.fit(X_poly, y)
poly_pred = poly_model.predict(X_poly)

def exponential_function(x, a, b):
    return a * np.exp(b * x)

params, _ = curve_fit(
    exponential_function,
    X,
    y,
    p0=[500000, 0.01],
    maxfev=10000
)
a, b = params
exp_pred = exponential_function(X, a, b)

predictions = {
    "Linear": linear_pred,
    "Polynomial": poly_pred,
    "Exponential": exp_pred
}

results = []
for model_name, pred in predictions.items():
    results.append({
        "Model": model_name,
        "R²": r2_score(y, pred),
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred))
    })
results_df = pd.DataFrame(results)

# -------------------------------------------------
# FORECAST 2026-2035
# -------------------------------------------------
future_years = np.arange(2026, 2036)
future_X = future_years - 1926

future_linear = linear_model.predict(future_X.reshape(-1, 1))
future_poly = poly_model.predict(poly.transform(future_X.reshape(-1, 1)))
future_exp = exponential_function(future_X, a, b)

forecast_df = pd.DataFrame({
    "Year": future_years,
    "Linear": np.round(future_linear).astype(int),
    "Polynomial": np.round(future_poly).astype(int),
    "Exponential": np.round(future_exp).astype(int)
})

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.title("🌍 Population Growth Simulator")
st.caption("Riyazi modellər və onların sistemli analizdə tətbiqi")
st.markdown("""
<div class="project-note">
<b>Layihə haqqında:</b> 1926–2025-ci illər üçün süni yaradılmış demoqrafik məlumatlar
əsasında əhali dinamikası təhlil edilir. Üç riyazi model qurulur və 2026–2035-ci illər
üçün proqnozlar müqayisə olunur.
</div>
""", unsafe_allow_html=True)

st.warning(
    "Qeyd: Dataset real tarixi statistika deyil. Bu, riyazi modelləşdirməni nümayiş etdirmək "
    "üçün yaradılmış sintetik simulyasiyadır."
)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("📊 Nəzarət paneli")
page = st.sidebar.radio(
    "Bölmə seçin",
    ["Ümumi baxış", "Demoqrafik analiz", "Riyazi modellər", "Proqnoz", "What-if simulyasiyası"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Məlumat dövrü: 1926–2025")
st.sidebar.caption("Proqnoz dövrü: 2026–2035")

# -------------------------------------------------
# PAGE 1: OVERVIEW
# -------------------------------------------------
if page == "Ümumi baxış":
    st.subheader("Layihənin əsas göstəriciləri")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Müşahidə sayı", f"{len(df):,}")
    c2.metric("Başlanğıc əhali", f"{df['Population'].iloc[0]:,}")
    c3.metric("2025-ci il əhalisi", f"{df['Population'].iloc[-1]:,}")
    total_change = (df["Population"].iloc[-1] / df["Population"].iloc[0] - 1) * 100
    c4.metric("Ümumi dəyişmə", f"{total_change:.1f}%")

    st.subheader("1926–2025: əhali dinamikası")
    fig = px.area(
        df, x="Year", y="Population",
        labels={"Year": "İl", "Population": "Əhali sayı"},
        title="100 il ərzində əhali sayının dəyişməsi"
    )
    fig.update_traces(line_color="#29b6a6", fillcolor="rgba(41,182,166,0.18)")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**İzah:** Qrafik sintetik dataset üzrə əhali sayının uzunmüddətli dəyişməsini göstərir. "
                "Əhali sayı doğum, ölüm və xalis miqrasiya göstəricilərinin birgə təsiri ilə formalaşır.")

    st.subheader("Datasetə qısa baxış")
    st.dataframe(df, use_container_width=True, hide_index=True)

# -------------------------------------------------
# PAGE 2: DEMOGRAPHIC ANALYSIS
# -------------------------------------------------
elif page == "Demoqrafik analiz":
    st.subheader("Demoqrafik göstəricilərin təhlili")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Doğum və ölüm", "Artım faizi", "Miqrasiya", "Korrelyasiya"]
    )

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Year"], y=df["Births"], mode="lines", name="Doğum", line=dict(color="#29b6a6")))
        fig.add_trace(go.Scatter(x=df["Year"], y=df["Deaths"], mode="lines", name="Ölüm", line=dict(color="#ff8a65")))
        fig.update_layout(title="İllər üzrə doğum və ölüm sayı", xaxis_title="İl", yaxis_title="İnsan sayı")
        st.plotly_chart(fig, use_container_width=True)
        st.info("Doğum və ölüm arasındakı fərq təbii artımı formalaşdırır. Bu göstəricilər miqrasiya ilə birlikdə əhali dinamikasına təsir edir.")

    with tab2:
        fig = px.bar(
            df.iloc[1:], x="Year", y="Growth_Rate",
            labels={"Year": "İl", "Growth_Rate": "Artım faizi (%)"},
            title="İllik əhali artım faizi"
        )
        fig.update_traces(marker_color="#6c8cff")
        st.plotly_chart(fig, use_container_width=True)
        st.info("Əhali sayı artsa belə, artım faizi azala bilər. Sayın dəyişməsi ilə artım tempini fərqləndirmək vacibdir.")

    with tab3:
        fig = px.scatter(
            df.iloc[1:], x="Migration", y="Growth_Rate",
            color="Growth_Rate", color_continuous_scale="Teal",
            hover_data=["Year", "Births", "Deaths"],
            labels={"Migration": "Xalis miqrasiya", "Growth_Rate": "Artım faizi (%)"},
            title="Miqrasiya və artım faizi arasındakı əlaqə"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("Müsbət xalis miqrasiya əhalini artıra, mənfi miqrasiya isə azalda bilər. Miqrasiyanın təsiri doğum və ölüm göstəricilərindən ayrı qiymətləndirilməməlidir.")

    with tab4:
        corr = df[["Population", "Births", "Deaths", "Migration", "Growth_Rate"]].corr()
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Demoqrafik göstəricilər arasında korrelyasiya"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("Korrelyasiya dəyişənlər arasındakı xətti əlaqəni göstərir, lakin səbəb-nəticə əlaqəsini sübut etmir. Bu nəticələr sintetik məlumatlara əsaslanır.")

# -------------------------------------------------
# PAGE 3: MODELS
# -------------------------------------------------
elif page == "Riyazi modellər":
    st.subheader("Üç riyazi modelin müqayisəsi")

    model_choice = st.selectbox(
        "Model seçin",
        ["Bütün modellər", "Linear Regression", "Polynomial Regression", "Exponential Regression"]
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=y, mode="markers", name="Dataset",
        marker=dict(color="white", size=5, opacity=0.65)
    ))

    model_map = {
        "Linear Regression": ("Linear", linear_pred, "#29b6a6"),
        "Polynomial Regression": ("Polynomial", poly_pred, "#ffb74d"),
        "Exponential Regression": ("Exponential", exp_pred, "#ba8cff")
    }

    for label, (name, pred, color) in model_map.items():
        if model_choice == "Bütün modellər" or model_choice == label:
            fig.add_trace(go.Scatter(
                x=df["Year"], y=pred, mode="lines", name=label,
                line=dict(width=3, color=color)
            ))

    fig.update_layout(
        title="Real göstəricilər və model nəticələri",
        xaxis_title="İl", yaxis_title="Əhali sayı",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Model yanaşmaları:**")
    st.markdown("""
    - **Linear Regression:** sabit mütləq artım tendensiyasını düz xəttlə təsvir edir.
    - **Polynomial Regression:** əyri trayektoriyanı və dəyişən artım tempini modelləşdirir.
    - **Exponential Regression:** sabit nisbi artım fərziyyəsinə əsaslanır.
    """)

    st.subheader("Model qiymətləndirmə göstəriciləri")
    st.dataframe(
        results_df.style.format({"R²": "{:.4f}", "MAE": "{:,.2f}", "RMSE": "{:,.2f}"}),
        use_container_width=True,
        hide_index=True
    )

    metric_choice = st.radio("Müqayisə ediləcək göstərici", ["R²", "MAE", "RMSE"], horizontal=True)
    fig_metric = px.bar(
        results_df, x="Model", y=metric_choice, color="Model",
        title=f"Modellərin {metric_choice} göstəricisi üzrə müqayisəsi",
        text_auto=".4f"
    )
    st.plotly_chart(fig_metric, use_container_width=True)

    st.caption("Diqqət: bu metriklər notebook-dakı kimi bütün dataset üzərində hesablanıb (in-sample). "
               "Onlar modelin mövcud məlumatlara uyğunluğunu göstərir; müstəqil test dəqiqliyi deyil.")

# -------------------------------------------------
# PAGE 4: FORECAST
# -------------------------------------------------
elif page == "Proqnoz":
    st.subheader("2026–2035-ci illər üçün əhali proqnozu")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Population"], mode="lines",
        name="1926–2025 dataset", line=dict(color="white", width=3)
    ))
    colors = {"Linear": "#29b6a6", "Polynomial": "#ffb74d", "Exponential": "#ba8cff"}
    for col, color in colors.items():
        fig.add_trace(go.Scatter(
            x=forecast_df["Year"], y=forecast_df[col],
            mode="lines+markers", name=col,
            line=dict(color=color, width=3, dash="dash")
        ))
    fig.update_layout(
        title="Tarixi məlumatlar və üç modelin gələcək proqnozları",
        xaxis_title="İl", yaxis_title="Əhali sayı",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Proqnoz cədvəli")
    st.dataframe(
        forecast_df.style.format({
            "Linear": "{:,.0f}", "Polynomial": "{:,.0f}", "Exponential": "{:,.0f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    selected_year = st.slider("Proqnoz ilini seçin", 2026, 2035, 2035)
    selected = forecast_df[forecast_df["Year"] == selected_year].iloc[0]
    cols = st.columns(3)
    for col, model_name in zip(cols, ["Linear", "Polynomial", "Exponential"]):
        col.metric(model_name, f"{selected[model_name]:,.0f}")

    st.info("Modellərin fərqli proqnoz verməsi onların riyazi fərziyyələrinin fərqli olmasından irəli gəlir. "
            "Bunlar sintetik məlumatlara əsaslanan ssenarilərdir, real demoqrafik proqnoz deyil.")

# -------------------------------------------------
# PAGE 5: WHAT-IF SIMULATOR
# -------------------------------------------------
elif page == "What-if simulyasiyası":
    st.subheader("Ssenari simulyatoru")
    st.write("Parametrləri dəyişdirərək 2025-ci ildən sonrakı 10 il üçün əhali sayının necə dəyişə biləcəyini araşdır.")

    col1, col2, col3 = st.columns(3)
    with col1:
        birth_rate = st.slider("İllik doğum faizi (%)", 0.5, 4.0, 1.8, 0.1)
    with col2:
        death_rate = st.slider("İllik ölüm faizi (%)", 0.2, 2.0, 0.9, 0.1)
    with col3:
        migration = st.slider("İllik xalis miqrasiya", -5000, 10000, 1000, 250)

    scenario_population = int(df["Population"].iloc[-1])
    scenario_rows = []
    for year in range(2026, 2036):
        births = int(scenario_population * birth_rate / 100)
        deaths = int(scenario_population * death_rate / 100)
        scenario_population = scenario_population + births - deaths + migration
        scenario_rows.append({
            "Year": year,
            "Population": scenario_population,
            "Births": births,
            "Deaths": deaths,
            "Migration": migration
        })

    scenario_df = pd.DataFrame(scenario_rows)

    historical = df[["Year", "Population"]].copy()
    historical["Series"] = "Dataset (1926–2025)"
    scenario_plot = scenario_df[["Year", "Population"]].copy()
    scenario_plot["Series"] = "Sənin ssenarin"
    combined = pd.concat([historical, scenario_plot], ignore_index=True)

    fig = px.line(
        combined, x="Year", y="Population", color="Series",
        markers=True, title="Parametrlərə əsasən əhali ssenarisi",
        labels={"Year": "İl", "Population": "Əhali sayı", "Series": "Göstərici"}
    )
    st.plotly_chart(fig, use_container_width=True)

    final_population = int(scenario_df["Population"].iloc[-1])
    change = (final_population / df["Population"].iloc[-1] - 1) * 100
    m1, m2, m3 = st.columns(3)
    m1.metric("2035-ci il ssenari əhalisi", f"{final_population:,}")
    m2.metric("2025-dən dəyişmə", f"{change:+.2f}%")
    m3.metric("2035-ci il doğum sayı", f"{scenario_df['Births'].iloc[-1]:,}")

    st.subheader("Ssenari üzrə illik nəticələr")
    st.dataframe(scenario_df, use_container_width=True, hide_index=True)

    csv = scenario_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Ssenari nəticələrini CSV kimi yüklə",
        data=csv,
        file_name="population_scenario.csv",
        mime="text/csv"
    )

    st.caption("Bu bölmə istifadəçinin daxil etdiyi sabit illik faizlər və xalis miqrasiya əsasında sadə what-if ssenarisi hesablayır. "
               "Bu, əvvəlki üç reqressiya modelindən ayrıdır.")

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption("Population Growth Simulator | Riyazi modellər və sistemli analiz | Sintetik tədris layihəsi")

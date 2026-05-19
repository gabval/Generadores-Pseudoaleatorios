import streamlit as st
import pandas as pd
import plotly.express as px
import math
import scipy.stats as stats
import numpy as np

# ==========================================
# 1. CONFIGURACIÓN Y ESTÉTICA (Frontend)
# ==========================================
# Configuración inicial de Streamlit para usar todo el ancho de la pantalla
st.set_page_config(layout="wide", page_title="Generadores Pseudoaleatorios", page_icon="🧮")

# CSS embebido: Define la estética visual (Dark theme, botones en color Cyan, tablas oscuras).
st.markdown("""
<style>
    .stApp { background-color: #1a1c23; color: #e0e0e0; }
    [data-testid="stSidebar"] { background-color: #121418; }
    .stButton>button { background-color: #00e5ff; color: #000000; font-weight: 800; width: 100%; border-radius: 4px; border: none; transition: 0.3s; }
    .stButton>button:hover { background-color: #00b8cc; color: white; }
    [data-testid="stDataFrame"] { background-color: #1e2228; }
    h1, h2, h3, h4, h5 { color: #ffffff !important; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .success-text { color: #00ff00; font-weight: bold; padding: 10px; background-color: rgba(0, 255, 0, 0.1); border-radius: 5px; margin-bottom: 10px;}
    .error-text { color: #ff3333; font-weight: bold; padding: 10px; background-color: rgba(255, 51, 51, 0.1); border-radius: 5px; margin-bottom: 10px;}
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { color: white; background-color: #1e2228; border-radius: 4px 4px 0 0; padding: 10px 20px; }
    .stTabs [aria-selected="true"] { background-color: #00e5ff !important; color: black !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LÓGICA DE LOS GENERADORES (Backend)
# ==========================================

class CuadradoMedio:
    """
    Método de Cuadrado Medio (John von Neumann).
    Teoría: Toma un número de 'n' dígitos, lo eleva al cuadrado produciendo un número 
    de hasta '2n' dígitos. Se extraen los 'n' dígitos centrales como el siguiente valor 
    aleatorio y se repite el proceso.
    """
    def __init__(self, semilla: int, n: int):
        self.semilla = semilla
        self.n = n
        
    def generar(self, cantidad: int = 1000) -> list:
        valores = []
        x_i = self.semilla
        for i in range(1, cantidad + 1):
            cuadrado = x_i ** 2
            
            # Lógica matemática (equivalente a Zero-Padding con strings):
            # 1. Al dividir (//) entre 10^(n/2), eliminamos los dígitos sobrantes a la derecha.
            # 2. Al aplicar módulo (%) 10^n, nos quedamos exactamente con los 'n' dígitos.
            # Esto funciona matemáticamente incluso si el cuadrado tiene menos de 2n dígitos.
            div_derecha = 10 ** (self.n // 2)
            centro = (cuadrado // div_derecha) % (10 ** self.n)
            
            # Normalización a intervalo [0, 1)
            u_i = centro / (10 ** self.n)
            
            valores.append({'i': i, 'X_i': x_i, 'X_i^2': cuadrado, 'Valor Generado': centro, 'U_i': u_i})
            
            # Control de degeneración:
            # Los métodos de cuadrado medio tienden a colapsar a 0.
            # Si sucede, inyectamos una perturbación multiplicando por una constante (4567).
            if centro == 0:
                x_i = (x_i * 4567) % (10 ** self.n)
                if x_i == 0: x_i = 4567
            else:
                x_i = centro
        return valores

class CongruencialMixto:
    """
    Generador Congruencial Lineal Mixto (LCG).
    Fórmula: X_{n+1} = (a * X_n + c) (mod m)
    Donde: 'a' es multiplicador, 'c' es adición, 'm' es módulo.
    """
    def __init__(self, semilla: int, a: int, c: int, m: int):
        self.semilla = semilla
        self.a = a
        self.c = c
        self.m = m
        
    def factores_primos(self, n):
        """Calcula los factores primos únicos de un número (necesario para Hull-Dobell)."""
        i = 2
        factores = set()
        while i * i <= n:
            if n % i: i += 1
            else:
                n //= i
                factores.add(i)
        if n > 1: factores.add(n)
        return factores

    def verifica_hull_dobell(self):
        """
        Teorema de Hull-Dobell: 
        Un generador congruencial mixto alcanza su periodo máximo 'm' si y solo si:
        1. 'c' y 'm' son primos relativos (mcd = 1).
        2. 'a-1' es múltiplo de todos los factores primos de 'm'.
        3. Si 'm' es múltiplo de 4, entonces 'a-1' también debe serlo.
        """
        razones = []
        cumple = True
        
        # 1. mcd(c, m) = 1
        if math.gcd(self.c, self.m) != 1:
            cumple = False
            razones.append(f"mcd(c, m) = {math.gcd(self.c, self.m)} ≠ 1")
            
        # 2. (a-1) mod p = 0 para todo p primo divisor de m
        primos = self.factores_primos(self.m)
        fallos_primos = [str(p) for p in primos if (self.a - 1) % p != 0]
        if fallos_primos:
            cumple = False
            razones.append(f"(a-1) no es divisible por los factores primos de m: {', '.join(fallos_primos)}")
            
        # 3. Si 4 divide a m, 4 divide a (a-1)
        if self.m % 4 == 0 and (self.a - 1) % 4 != 0:
            cumple = False
            razones.append("4 divide a m, pero (a-1) no es divisible por 4")
                
        return cumple, razones
        
    def calcular_periodo(self):
        """
        Simula la serie para encontrar el ciclo de repetición real.
        El periodo se concreta cuando la serie vuelve a iterar sobre la semilla inicial exacta.
        """
        x_i = (self.a * self.semilla + self.c) % self.m
        max_iters = min(self.m + 1, 100000) # Límite de seguridad computacional
        for i in range(1, max_iters):
            if x_i == self.semilla:
                return i
            x_i = (self.a * x_i + self.c) % self.m
        return f"Aún no repite la semilla inicial en {max_iters-1} iteraciones"

    def generar(self, cantidad: int = 1000) -> list:
        valores = []
        x_i = self.semilla
        for i in range(1, cantidad + 1):
            x_next = (self.a * x_i + self.c) % self.m
            u_i = x_next / self.m # Normalización U_i en el rango [0, 1)
            
            valores.append({'i': i, 'X_i': x_i, '(a*X_i + c)': self.a * x_i + self.c, 'Valor Generado': x_next, 'U_i': u_i})
            x_i = x_next
        return valores

class Fibonacci:
    """
    Generador Aditivo de Fibonacci.
    Fórmula: X_{n+1} = (X_n + X_{n-1}) (mod m)
    Requiere de dos valores iniciales semilla (X_0 y X_1).
    """
    def __init__(self, x0: int, x1: int, m: int):
        self.x0 = x0
        self.x1 = x1
        self.m = m
        
    def calcular_periodo(self):
        curr_x0, curr_x1 = self.x0, self.x1
        max_iters = min(self.m * self.m + 1, 100000)
        for i in range(1, max_iters):
            x_next = (curr_x0 + curr_x1) % self.m
            curr_x0 = curr_x1
            curr_x1 = x_next
            # En Fibonacci, el ciclo se cierra solo cuando reaparecen los DOS valores iniciales en orden
            if curr_x0 == self.x0 and curr_x1 == self.x1:
                return i
        return f"> {max_iters-1}"
        
    def generar(self, cantidad: int = 1000) -> list:
        valores = []
        xi_minus_1 = self.x0
        xi = self.x1
        
        for i in range(1, cantidad + 1):
            x_next = (xi + xi_minus_1) % self.m
            u_i = x_next / self.m
            
            valores.append({'i': i, 'X_{i-1}': xi_minus_1, 'X_i': xi, 'Valor Generado': x_next, 'U_i': u_i})
            
            # Desplazamiento de memoria para la próxima iteración
            xi_minus_1 = xi
            xi = x_next
            
        return valores

class Multiplicativo:
    """
    Generador Congruencial Multiplicativo (Variante del Mixto donde c=0).
    Fórmula: X_{n+1} = (a * X_n) (mod m)
    Teoría: No puede contener 0 como semilla ya que todas las iteraciones subsiguientes colapsarían a 0.
    """
    def __init__(self, semilla: int, a: int, m: int):
        self.semilla = semilla
        self.a = a
        self.m = m
        
    def calcular_periodo(self):
        x_i = (self.a * self.semilla) % self.m
        max_iters = min(self.m + 1, 100000)
        for i in range(1, max_iters):
            if x_i == self.semilla:
                return i
            x_i = (self.a * x_i) % self.m
        return f"Aún no repite la semilla inicial en {max_iters-1} iteraciones"

    def generar(self, cantidad: int = 1000) -> list:
        valores = []
        x_i = self.semilla
        
        for i in range(1, cantidad + 1):
            x_next = (self.a * x_i) % self.m
            u_i = x_next / self.m
            
            valores.append({'i': i, 'X_i': x_i, '(a*X_i)': self.a * x_i, 'Valor Generado': x_next, 'U_i': u_i})
            x_i = x_next
            
        return valores

# ==========================================
# 3. INTERFAZ DE USUARIO STREAMLIT (Frontend Sidebar)
# ==========================================
st.title("Generadores Pseudoaleatorios y Pruebas Estadísticas")

with st.sidebar:
    st.markdown("### ⚙️ CONFIGURACIÓN GENERADOR")
    
    # Grupos de Métodos
    grupos = ["No Congruentes", "Congruentes"]
    grupo_seleccionado = st.selectbox("Grupo de Métodos:", options=grupos)
    
    # Métodos correspondientes al grupo
    if grupo_seleccionado == "No Congruentes":
        metodos = ["Cuadrado Medio", "Fibonacci"]
    else:
        metodos = ["Lineal Mixto", "Multiplicativo"]
        
    # Selector de métodos que controla la renderización condicional de la UI
    metodo = st.selectbox("Método:", options=metodos)
    st.markdown("---")
    
    # Manejo de estados (Session State) para que los datos persistan en memoria y permitan botones de Presets rápidos
    
    if metodo == "Cuadrado Medio":
        if 'semilla_cm' not in st.session_state: st.session_state['semilla_cm'] = 4567
        semilla = st.number_input("Semilla (X₀):", min_value=1, value=st.session_state['semilla_cm'], step=1)
        n_digitos = st.selectbox("Número de dígitos (n):", options=[4, 6])
        
    elif metodo == "Lineal Mixto":
        if 'cm_x0' not in st.session_state: st.session_state['cm_x0'] = 7
        if 'cm_a' not in st.session_state: st.session_state['cm_a'] = 5
        if 'cm_c' not in st.session_state: st.session_state['cm_c'] = 24
        if 'cm_m' not in st.session_state: st.session_state['cm_m'] = 100
        semilla = st.number_input("Semilla (X₀):", min_value=0, value=st.session_state['cm_x0'], step=1)
        a_val = st.number_input("Multiplicador (a):", min_value=1, value=st.session_state['cm_a'], step=1)
        c_val = st.number_input("Adición (c):", min_value=0, value=st.session_state['cm_c'], step=1)
        m_val = st.number_input("Módulo (m):", min_value=2, value=st.session_state['cm_m'], step=1)

    elif metodo == "Fibonacci":
        if 'fib_x0' not in st.session_state: st.session_state['fib_x0'] = 1
        if 'fib_x1' not in st.session_state: st.session_state['fib_x1'] = 1
        if 'fib_m' not in st.session_state: st.session_state['fib_m'] = 100
        
        x0_val = st.number_input("Semilla 1 (X₀):", min_value=0, value=st.session_state['fib_x0'], step=1)
        x1_val = st.number_input("Semilla 2 (X₁):", min_value=0, value=st.session_state['fib_x1'], step=1)
        m_val = st.number_input("Módulo (m):", min_value=2, value=st.session_state['fib_m'], step=1)

    elif metodo == "Multiplicativo":
        if 'mult_x0' not in st.session_state: st.session_state['mult_x0'] = 17
        if 'mult_a' not in st.session_state: st.session_state['mult_a'] = 203
        if 'mult_m' not in st.session_state: st.session_state['mult_m'] = 100000
        semilla = st.number_input("Semilla (X₀) - No debe ser 0:", min_value=1, value=st.session_state['mult_x0'], step=1)
        a_val = st.number_input("Multiplicador (a):", min_value=1, value=st.session_state['mult_a'], step=1)
        m_val = st.number_input("Módulo (m):", min_value=2, value=st.session_state['mult_m'], step=1)
        
    st.markdown("---")
    
    # Pre-sets de Escalamiento globales
    st.markdown("### 📏 ESCALAMIENTO")
    if 'esc_a' not in st.session_state: st.session_state['esc_a'] = 5.0
    if 'esc_b' not in st.session_state: st.session_state['esc_b'] = 20.0
    
    generar_btn = st.button("🚀 GENERAR Y ANALIZAR")

# ==========================================
# 4. EJECUCIÓN, VISUALIZACIÓN Y PRUEBAS ESTADÍSTICAS
# ==========================================
if generar_btn:
    df = pd.DataFrame()
    u_vals = []
    
    # Inicialización condicional de la instancia del Generador basado en el método elegido
    if metodo == "Cuadrado Medio":
        generador = CuadradoMedio(semilla=semilla, n=n_digitos)
        resultados = generador.generar(cantidad=1000)
        df = pd.DataFrame(resultados)
        
    elif metodo == "Lineal Mixto":
        generador = CongruencialMixto(semilla=semilla, a=a_val, c=c_val, m=m_val)
        cumple_hd, razones_hd = generador.verifica_hull_dobell()
        periodo_real = generador.calcular_periodo()
        resultados = generador.generar(cantidad=1000)
        df = pd.DataFrame(resultados)
        
        # Retroalimentación visual sobre las validaciones teóricas de Hull-Dobell
        if cumple_hd:
            st.markdown(f"<div class='success-text'>✅ Cumple Condiciones de Hull-Dobell. Período Máximo Garantizado (m={m_val}). Período Real Calculado: {periodo_real}.</div>", unsafe_allow_html=True)
        else:
            razones_str = " | ".join(razones_hd)
            st.markdown(f"<div class='error-text'>❌ No cumple Condiciones de Hull-Dobell. Motivo(s): {razones_str}. Período Real Calculado: {periodo_real} (m={m_val}).</div>", unsafe_allow_html=True)
            
    elif metodo == "Fibonacci":
        generador = Fibonacci(x0=x0_val, x1=x1_val, m=m_val)
        periodo_real = generador.calcular_periodo()
        resultados = generador.generar(cantidad=1000)
        df = pd.DataFrame(resultados)
        st.markdown(f"<div style='margin-bottom: 15px'>Período Real Calculado: <b>{periodo_real}</b> (m={m_val}).</div>", unsafe_allow_html=True)
        
    elif metodo == "Multiplicativo":
        if semilla == 0:
            st.error("Error: En el Método Multiplicativo la semilla no puede ser 0 porque anula la ecuación iterativa.")
            st.stop()
        else:
            generador = Multiplicativo(semilla=semilla, a=a_val, m=m_val)
            periodo_real = generador.calcular_periodo()
            resultados = generador.generar(cantidad=1000)
            df = pd.DataFrame(resultados)
            st.markdown(f"<div style='margin-bottom: 15px'>Período Real Calculado: <b>{periodo_real}</b> (m={m_val}).</div>", unsafe_allow_html=True)

    # Convertimos los números normalizados U_i a variables de tipo float de numpy para validación estadística
    u_vals = df['U_i'].astype(float).values

    # Estructura de Pestañas (Tabs)
    tab1, tab2 = st.tabs(["📊 Generador y Visualización", "🧪 Pruebas de Hipótesis"])
    
    with tab1:
        col_izq, col_der = st.columns([1.1, 1.9])
        
        with col_izq:
            st.markdown("##### DATA TABLE (PRIMEROS 20 TÉRMINOS)")
            df_mostrar = df.head(20).copy()
            
            # Formateo puramente visual (Añade zero padding para la presentación, sin afectar los datos reales)
            if metodo == "Cuadrado Medio":
                df_mostrar['X_i'] = df_mostrar['X_i'].apply(lambda x: f"{x:0{n_digitos}d}")
                df_mostrar['X_i^2'] = df_mostrar['X_i^2'].apply(lambda x: f"{x:0{2*n_digitos}d}")
                df_mostrar['Valor Generado'] = df_mostrar['Valor Generado'].apply(lambda x: f"{x:0{n_digitos}d}")
            
            if 'U_i' in df_mostrar.columns:
                df_mostrar['U_i'] = df_mostrar['U_i'].apply(lambda x: f"{x:.4f}")
                
            st.dataframe(df_mostrar, use_container_width=True, hide_index=True)
            
        with col_der:
            st.markdown("##### HISTOGRAMA DE FRECUENCIAS (1000 VALORES)")
            
            # Genera un histograma interactivo de los valores generados, en 10 bins, abarcando [0, 1]
            fig = px.histogram(df, x='U_i', nbins=10, range_x=[0, 1])
            fig.update_layout(
                template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Rango U_i [0, 1]", yaxis_title="Frecuencia",
                bargap=0.1, height=300
            )
            fig.update_traces(marker_color='#00e5ff', marker_line_color='black', marker_line_width=1)
            # Agrega la línea base teórica de la distribución Uniforme ideal
            fig.add_hline(y=100, line_dash="dot", line_color="#00ff00", annotation_text="Frecuencia Esperada (100)", annotation_font_color="#00ff00")
            st.plotly_chart(fig, use_container_width=True)
            
            # --- SECCIÓN DE ESCALAMIENTO ---
            st.markdown("---")
            st.markdown("##### 📏 ESCALAMIENTO (Transformación Y = a + (b-a)*U)")
            st.markdown("<small>Convierte un valor Pseudoaleatorio U_i de distribución uniforme estandar U(0,1) a una variable Y uniforme en el rango U(a,b).</small>", unsafe_allow_html=True)
            
            c_a, c_b = st.columns(2)
            a_esc = c_a.number_input("Límite Inferior (a):", value=st.session_state['esc_a'], key='esc_a_input')
            b_esc = c_b.number_input("Límite Superior (b):", value=st.session_state['esc_b'], key='esc_b_input')
            
            if b_esc > a_esc:
                # Ecuación de la transformada inversa para una distribución uniforme
                Y_transformados = a_esc + (b_esc - a_esc) * u_vals
                
                min_real = Y_transformados.min()
                max_real = Y_transformados.max()
                
                st.markdown(f"""
                <div style="display:flex; justify-content: space-around; background-color: #252830; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                    <div><b>Mínimo Real Observado:</b> <span style="color:#00e5ff">{min_real:.4f}</span></div>
                    <div><b>Máximo Real Observado:</b> <span style="color:#00e5ff">{max_real:.4f}</span></div>
                </div>
                """, unsafe_allow_html=True)
                
                df_esc = pd.DataFrame({
                    'i': df['i'].head(10), 
                    'U_i (Original)': [f"{x:.4f}" for x in u_vals[:10]], 
                    'Y_i (Escalado)': [f"{x:.4f}" for x in Y_transformados[:10]]
                })
                st.markdown("<small>Vista Previa: Primeros 10 valores transformados:</small>", unsafe_allow_html=True)
                st.dataframe(df_esc, use_container_width=True, hide_index=True)
            else:
                st.warning("⚠️ El límite superior 'b' debe ser estrictamente mayor que el límite inferior 'a'.")

    # ==========================================
    # PESTAÑA 2: PRUEBAS DE HIPÓTESIS
    # ==========================================
    with tab2:
        st.markdown("<br>", unsafe_allow_html=True)
        col_t1, col_t2 = st.columns(2)
        
        with col_t1:
            st.markdown("#### 1. Test χ² - Uniformidad (Ej. 6)")
            st.markdown("<small><b>Teoría:</b> Prueba Bondad de Ajuste que analiza si la frecuencia observada en sub-intervalos coincide con la distribución uniforme teórica. H₀: Los datos provienen de una distribución Uniforme Continua.</small>", unsafe_allow_html=True)
            
            # np.histogram agrupa los datos en 'k=10' intervalos
            f_obs, bin_edges = np.histogram(u_vals, bins=10, range=(0, 1))
            # Frecuencia Esperada: Asumiendo distribución uniforme, f_e = N / k
            f_exp = len(u_vals) / 10 
            
            # Estadístico Chi-Cuadrado: Sumatoria de ((f_o - f_e)^2) / f_e
            chi2_calc = sum(((f_obs - f_exp) ** 2) / f_exp)
            # Valor crítico obtenido mediante distribución acumulada inversa (ppf). Grados de libertad (df) = k - 1
            chi2_tabla = stats.chi2.ppf(0.95, df=9) # alpha = 0.05
            
            df_chi = pd.DataFrame({
                'Intervalo': [f"[{bin_edges[j]:.1f}, {bin_edges[j+1]:.1f})" for j in range(10)],
                'f_o': f_obs,
                'f_e': [f_exp] * 10,
                '((fo-fe)²/fe)': [f"{((o - f_exp)**2)/f_exp:.4f}" for o in f_obs]
            })
            st.dataframe(df_chi, use_container_width=True, hide_index=True)
            
            # Contraste de Hipótesis: Si Chi calculado <= Chi de Tabla, no se rechaza la nulidad
            decision_chi = "<span style='color:#00ff00'>✅ Acepta H₀ (Distribución Uniforme)</span>" if chi2_calc <= chi2_tabla else "<span style='color:#ff3333'>❌ Rechaza H₀ (No Uniforme)</span>"
            st.markdown(f"""
            <div style="background-color: #252830; padding: 15px; border-radius: 5px;">
                <b>Estadístico χ²_calc:</b> <code>{chi2_calc:.4f}</code><br>
                <b>Valor Crítico χ²_tabla (α=0.05, df=9):</b> <code>{chi2_tabla:.4f}</code><br>
                <b>Decisión:</b> {decision_chi}
            </div>
            """, unsafe_allow_html=True)

        with col_t2:
            st.markdown("#### 2. Test t-Student - Independencia (Ej. 7)")
            st.markdown("<small><b>Teoría:</b> Prueba la autocorrelación serial de la muestra para distintos rezagos 'h'. Evalúa estadísticamente si elementos separados por 'h' posiciones guardan correlación de Pearson nula. H₀: Independencia (Correlación = 0).</small>", unsafe_allow_html=True)
            
            n_tot = len(u_vals)
            resultados_t = []
            
            for h in [1, 2, 3]:
                # Función autocorr que calcula el coeficiente de Pearson (Rho muestral) entre U_i y U_{i+h}
                rho_h = pd.Series(u_vals).autocorr(lag=h)
                if pd.isna(rho_h): rho_h = 0
                
                # Grados de libertad para la prueba de hipótesis t (N - rezago - 2)
                df_t = n_tot - h - 2
                
                # Cálculo de estadístico t para la correlación lineal
                if rho_h**2 < 1:
                    t_calc = rho_h * math.sqrt(df_t) / math.sqrt(1 - rho_h**2)
                else:
                    t_calc = float('inf')
                    
                # Valor crítico (Tabla t de Student), Prueba a 2 colas, α=0.05 (prob=0.975)
                t_tabla = stats.t.ppf(0.975, df_t) 
                
                # Contraste: Si el |t calculado| es menor que el t tabular, la correlación no es significativa
                decision_t = "✅ Acepta H₀" if abs(t_calc) <= t_tabla else "❌ Rechaza H₀"
                
                resultados_t.append({
                    'h': h,
                    'ρ^ (Corr)': f"{rho_h:.4f}",
                    't_calc': f"{t_calc:.4f}",
                    't_tabla': f"{t_tabla:.4f}",
                    'Decisión': decision_t
                })
                
            st.dataframe(pd.DataFrame(resultados_t), use_container_width=True, hide_index=True)
            
            st.markdown("#### Gráfico de Dispersión (Nube de Puntos, h=1)")
            st.markdown("<small>Visualización de dependencia bidimensional. Una mancha densa y sin patrones estructurales (como líneas o rayas concéntricas) indica alta aleatoriedad/independencia espacial.</small>", unsafe_allow_html=True)
            
            fig_scatter = px.scatter(
                x=u_vals[:-1], 
                y=u_vals[1:],
                labels={'x': 'U_i', 'y': 'U_{i+1}'},
                opacity=0.5
            )
            fig_scatter.update_layout(
                template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=10, r=10, t=10, b=10), height=300
            )
            fig_scatter.update_traces(marker_color='#00e5ff', marker_size=4)
            st.plotly_chart(fig_scatter, use_container_width=True)

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import sympy as sp

# Configuración de página y layout
st.set_page_config(page_title="Cálculo Multivariable: Funciones Vectoriales", layout="wide")
st.title("🌌 Análisis Dinámico de Funciones Vectoriales")
st.markdown("Evalúa trayectorias tridimensionales parametrizadas por $t$. Ingresa las ecuaciones de las componentes para calcular derivadas, integrales, longitud de arco y curvatura.")

# --- SIDEBAR: ENTRADA DE USUARIO ---
st.sidebar.header("1. Parámetros de la Curva")
st.sidebar.markdown("Define las componentes $x(t), y(t), z(t)$:")

x_str = st.sidebar.text_input("Componente X:", "cos(t)")
y_str = st.sidebar.text_input("Componente Y:", "sin(t)")
z_str = st.sidebar.text_input("Componente Z:", "t")

st.sidebar.header("2. Dominio de Evaluación")
t_min = st.sidebar.number_input("t inicial (Límite inferior)", value=0.0)
t_max = st.sidebar.number_input("t final (Límite superior)", value=10.0)
t_eval = st.sidebar.slider("Punto de análisis (t₀) para vectores tangentes:", float(t_min), float(t_max), float(t_min + (t_max-t_min)/2))

# Variable simbólica global
t = sp.symbols('t', real=True)

try:
    # --- MOTOR DE CÁLCULO SIMBÓLICO (SYMPY) ---
    # 1. Parseo de ecuaciones
    x_sym = sp.sympify(x_str)
    y_sym = sp.sympify(y_str)
    z_sym = sp.sympify(z_str)
    r_vec = sp.Matrix([x_sym, y_sym, z_sym])

    # 2. Derivadas (Velocidad y Aceleración)
    v_vec = sp.diff(r_vec, t)
    a_vec = sp.diff(v_vec, t)

    # 3. Magnitud de la velocidad ||v(t)|| (necesaria para longitud y curvatura)
    v_mag = sp.sqrt(v_vec.dot(v_vec))

    # 4. Integral (Antiderivada general)
    int_r = sp.integrate(r_vec, t)

    # --- MOTOR NUMÉRICO (NUMPY) PARA VISUALIZACIÓN ---
    t_vals = np.linspace(float(t_min), float(t_max), 300)
    
    # Lambdify convierte expresiones de SymPy en funciones rápidas de NumPy
    fx = sp.lambdify(t, x_sym, 'numpy')
    fy = sp.lambdify(t, y_sym, 'numpy')
    fz = sp.lambdify(t, z_sym, 'numpy')
    
    X = fx(t_vals)
    Y = fy(t_vals)
    Z = fz(t_vals)
    
    # Manejo de constantes (si la derivada es 0, lambdify a veces devuelve un escalar, lo forzamos a array)
    if isinstance(X, (int, float)): X = np.full_like(t_vals, X)
    if isinstance(Y, (int, float)): Y = np.full_like(t_vals, Y)
    if isinstance(Z, (int, float)): Z = np.full_like(t_vals, Z)

    # Evaluación en t0
    p0 = [float(fx(t_eval)), float(fy(t_eval)), float(fz(t_eval))]
    
    # Evaluar vector velocidad en t0
    vx_fn = sp.lambdify(t, v_vec[0], 'numpy')
    vy_fn = sp.lambdify(t, v_vec[1], 'numpy')
    vz_fn = sp.lambdify(t, v_vec[2], 'numpy')
    
    v0 = [
        float(vx_fn(t_eval)) if not isinstance(vx_fn(t_eval), (int, float)) else float(vx_fn(t_eval)),
        float(vy_fn(t_eval)) if not isinstance(vy_fn(t_eval), (int, float)) else float(vy_fn(t_eval)),
        float(vz_fn(t_eval)) if not isinstance(vz_fn(t_eval), (int, float)) else float(vz_fn(t_eval))
    ]

    # --- PLOTLY: VISUALIZACIÓN 3D ---
    fig = go.Figure()
    
    # Traza principal de la curva
    fig.add_trace(go.Scatter3d(
        x=X, y=Y, z=Z, 
        mode='lines', 
        line=dict(color='#00FFCC', width=6), 
        name="Trayectoria r(t)"
    ))
    
    # Punto evaluado
    fig.add_trace(go.Scatter3d(
        x=[p0[0]], y=[p0[1]], z=[p0[2]], 
        mode='markers', 
        marker=dict(size=8, color='#FF3366'), 
        name=f"Posición en t={t_eval:.2f}"
    ))
    
    # Vector Tangente (Velocidad)
    fig.add_trace(go.Cone(
        x=[p0[0]], y=[p0[1]], z=[p0[2]], 
        u=[v0[0]], v=[v0[1]], w=[v0[2]], 
        sizemode="absolute", sizeref=2, 
        colorscale='Reds', showscale=False, 
        name="Vector Tangente v(t)"
    ))

    fig.update_layout(
        scene=dict(aspectmode='data', bgcolor='rgba(0,0,0,0)'), 
        margin=dict(l=0, r=0, b=0, t=0), 
        height=650,
        paper_bgcolor='rgba(0,0,0,0)'
    )

    # --- ESTRUCTURA DEL DASHBOARD ---
    col_plot, col_math = st.columns([5, 4])
    
    with col_plot:
        st.plotly_chart(fig, use_container_width=True)

    with col_math:
        st.subheader("🧮 Solución Analítica Paso a Paso")
        # Pestañas para dividir la carga cognitiva del estudiante
        t1, t2, t3 = st.tabs(["1. Vectores Fundamentales", "2. Integración", "3. Longitud de Arco"])
        
        with t1:
            st.markdown("**Vector Posición $\\vec{r}(t)$:**")
            st.latex(r"\vec{r}(t) = \langle " + sp.latex(x_sym) + ", " + sp.latex(y_sym) + ", " + sp.latex(z_sym) + r" \rangle")
            
            st.markdown("**Vector Tangente / Velocidad $\\vec{v}(t) = \\vec{r}'(t)$:**")
            st.latex(r"\vec{v}(t) = \langle " + sp.latex(v_vec[0]) + ", " + sp.latex(v_vec[1]) + ", " + sp.latex(v_vec[2]) + r" \rangle")
            
            st.markdown("**Vector Aceleración $\\vec{a}(t) = \\vec{v}'(t)$:**")
            st.latex(r"\vec{a}(t) = \langle " + sp.latex(a_vec[0]) + ", " + sp.latex(a_vec[1]) + ", " + sp.latex(a_vec[2]) + r" \rangle")

        with t2:
            st.markdown("**Integral Indefinida de la Función Vectorial:**")
            st.info("Para integrar una función vectorial, se integra de forma independiente cada componente en función de $t$.")
            st.latex(r"\int \vec{r}(t) dt = \langle " + sp.latex(int_r[0]) + ", " + sp.latex(int_r[1]) + ", " + sp.latex(int_r[2]) + r" \rangle + \vec{C}")

        with t3:
            st.markdown("**Longitud de Arco ($L$):**")
            st.write(f"Para calcular la distancia recorrida a lo largo de la curva desde $t={t_min}$ hasta $t={t_max}$, usamos la integral de la norma de la velocidad:")
            st.latex(r"L = \int_{a}^{b} ||\vec{v}(t)|| dt = \int_{a}^{b} \sqrt{x'(t)^2 + y'(t)^2 + z'(t)^2} dt")
            
            # Mostrar la integral formulada
            st.latex(r"L = \int_{" + str(t_min) + "}^{" + str(t_max) + "} " + sp.latex(v_mag) + r" dt")
            
            # Usar SciPy para calcular el valor numérico exacto de la integral para evitar bloqueos de SymPy
            from scipy.integrate import quad
            mag_func = sp.lambdify(t, v_mag, 'numpy')
            longitud_num, error = quad(mag_func, t_min, t_max)
            
            st.success(f"**Resultado Numérico:** $L \approx {longitud_num:.4f}$ unidades")

except Exception as e:
    st.error(f"⚠️ Error en la expresión matemática. Asegúrate de usar la notación correcta de Python.")
    st.write("Ejemplos válidos:")
    st.code("- Potencias: t**2 (no t^2)\n- Funciones: cos(t), exp(t), log(t)\n- Multiplicación explícita: 2*t (no 2t)")
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import sympy as sp

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Calc Multi: Superficies", layout="wide", initial_sidebar_state="expanded")

st.title("📐 Laboratorio Interactivo: Integrales de Superficie")
st.markdown("""
Esta herramienta te permite visualizar distintas superficies paramétricas y calcular paso a paso los vectores tangentes, 
el vector normal y el diferencial de área necesarios para plantear una integral de superficie.
""")

# --- VARIABLES SIMBÓLICAS (El cerebro matemático) ---
# Definimos las variables como reales y positivas para simplificar raíces cuadradas y valores absolutos
u, v = sp.symbols('u v', real=True)
a_sym, R_sym, h_sym = sp.symbols('a R h', real=True, positive=True)

# --- PANEL LATERAL: SELECCIÓN DE FIGURAS Y PARÁMETROS ---
st.sidebar.header("1. Elige tu Superficie")
figura = st.sidebar.selectbox(
    "Catálogo de Superficies", 
    ["Paraboloide", "Esfera", "Cilindro", "Cono"]
)

st.sidebar.header("2. Ajusta los Parámetros")

# Dependiendo de la figura, mostramos sliders distintos y definimos las ecuaciones
if figura == "Paraboloide":
    a_val = st.sidebar.slider("Apertura (a)", 0.1, 3.0, 1.0)
    R_val = st.sidebar.slider("Radio máximo (R)", 1.0, 5.0, 3.0)
    h_val = 1.0 # No se usa en paraboloide, pero se inicializa
    
    # Ecuaciones paramétricas
    x_eq = u * sp.cos(v)
    y_eq = u * sp.sin(v)
    z_eq = a_sym * u**2
    
    # Límites para dibujar
    u_min, u_max = 0, R_val
    v_min, v_max = 0, 2*np.pi
    u_label, v_label = "Radio (u)", "Ángulo (v)"

elif figura == "Esfera":
    R_val = st.sidebar.slider("Radio de la Esfera (R)", 1.0, 5.0, 3.0)
    a_val, h_val = 1.0, 1.0
    
    # u = ángulo polar (phi), v = ángulo azimutal (theta)
    x_eq = R_sym * sp.sin(u) * sp.cos(v)
    y_eq = R_sym * sp.sin(u) * sp.sin(v)
    z_eq = R_sym * sp.cos(u)
    
    u_min, u_max = 0, np.pi
    v_min, v_max = 0, 2*np.pi
    u_label, v_label = "Ángulo Polar (u)", "Ángulo Azimutal (v)"

elif figura == "Cilindro":
    R_val = st.sidebar.slider("Radio (R)", 1.0, 5.0, 3.0)
    h_val = st.sidebar.slider("Altura (h)", 1.0, 10.0, 5.0)
    a_val = 1.0
    
    x_eq = R_sym * sp.cos(v)
    y_eq = R_sym * sp.sin(v)
    z_eq = u
    
    u_min, u_max = 0, h_val
    v_min, v_max = 0, 2*np.pi
    u_label, v_label = "Altura (u)", "Ángulo (v)"

elif figura == "Cono":
    R_val = st.sidebar.slider("Radio base (R)", 1.0, 5.0, 3.0)
    h_val = st.sidebar.slider("Altura (h)", 1.0, 10.0, 5.0)
    a_val = 1.0
    
    # Cono invertido: vértice en origen
    x_eq = (R_sym/h_sym) * u * sp.cos(v)
    y_eq = (R_sym/h_sym) * u * sp.sin(v)
    z_eq = u
    
    u_min, u_max = 0, h_val
    v_min, v_max = 0, 2*np.pi
    u_label, v_label = "Altura (u)", "Ángulo (v)"

# --- CÁLCULOS SIMBÓLICOS (PASO A PASO) ---
# Vector de posición r
r_vec = sp.Matrix([x_eq, y_eq, z_eq])

# Derivadas parciales (Vectores Tangentes)
ru_vec = sp.diff(r_vec, u)
rv_vec = sp.diff(r_vec, v)

# Vector Normal (Producto Cruz)
normal_vec = sp.simplify(ru_vec.cross(rv_vec))

# Diferencial de área (Magnitud del vector normal)
# sp.trigsimp simplifica expresiones trigonométricas como sin^2 + cos^2 = 1
dS_mag = sp.trigsimp(sp.sqrt(sp.simplify(normal_vec.dot(normal_vec))))

# --- TABS PARA ORGANIZAR LA INFORMACIÓN ---
tab1, tab2 = st.tabs(["💻 Visor 3D Interactivo", "📚 Explicación Matemática Paso a Paso"])

with tab1:
    st.subheader(f"Visualización: {figura}")
    
    # Convertimos las expresiones matemáticas en funciones numéricas veloces con lambdify
    func_x = sp.lambdify((u, v, a_sym, R_sym, h_sym), x_eq, 'numpy')
    func_y = sp.lambdify((u, v, a_sym, R_sym, h_sym), y_eq, 'numpy')
    func_z = sp.lambdify((u, v, a_sym, R_sym, h_sym), z_eq, 'numpy')
    
    # Creamos la malla de puntos numéricos
    res = 50
    u_num = np.linspace(u_min, u_max, res)
    v_num = np.linspace(v_min, v_max, res)
    U_num, V_num = np.meshgrid(u_num, v_num)
    
    # Evaluamos la malla
    X_num = func_x(U_num, V_num, a_val, R_val, h_val)
    Y_num = func_y(U_num, V_num, a_val, R_val, h_val)
    Z_num = func_z(U_num, V_num, a_val, R_val, h_val)
    
    # Renderizamos en Plotly
    fig = go.Figure(data=[go.Surface(x=X_num, y=Y_num, z=Z_num, colorscale='Blues')])
    fig.update_layout(
        scene=dict(
            xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
            aspectmode='data' # Mantiene la proporción real 1:1:1
        ),
        margin=dict(l=0, r=0, b=0, t=0), height=600
    )
    st.plotly_chart(fig, width='stretch')

with tab2:
    st.header("Resolución Analítica")
    st.write("A continuación, el sistema de álgebra computacional resuelve el problema paso a paso para la figura que elegiste:")
    
    # Paso 1
    st.markdown("### Paso 1: Parametrización de la Superficie $\\vec{r}(u,v)$")
    st.write("Expresamos las coordenadas $x, y, z$ en función de nuestros dos parámetros de control.")
    st.latex(r"\vec{r}(u,v) = \begin{bmatrix} x(u,v) \\ y(u,v) \\ z(u,v) \end{bmatrix} = " + sp.latex(r_vec))
    
    st.divider()
    
    # Paso 2
    st.markdown("### Paso 2: Vectores Tangentes $\\vec{r}_u$ y $\\vec{r}_v$")
    st.write("""
    Para saber cómo se inclina la superficie en cualquier punto, derivamos la función respecto a cada parámetro. 
    *   $\\vec{r}_u$ indica el movimiento si solo variamos $u$.
    *   $\\vec{r}_v$ indica el movimiento si solo variamos $v$.
    """)
    col_a, col_b = st.columns(2)
    with col_a:
        st.latex(r"\vec{r}_u = \frac{\partial \vec{r}}{\partial u} = " + sp.latex(ru_vec))
    with col_b:
        st.latex(r"\vec{r}_v = \frac{\partial \vec{r}}{\partial v} = " + sp.latex(rv_vec))
        
    st.divider()
    
    # Paso 3
    st.markdown("### Paso 3: Vector Normal ($\\vec{r}_u \\times \\vec{r}_v$)")
    st.write("""
    Si hacemos el **producto cruz** de los dos vectores tangentes, obtenemos un tercer vector. 
    Este vector es perpendicular a la superficie (apunta hacia afuera) y es vital para calcular flujos.
    """)
    st.latex(r"\vec{N} = \vec{r}_u \times \vec{r}_v = " + sp.latex(normal_vec))
    
    st.divider()
    
    # Paso 4
    st.markdown("### Paso 4: Diferencial de Área ($dS$)")
    st.write(r"""
    El tamaño (la magnitud o norma) de ese vector normal representa geométricamente el área del paralelogramo formado por los vectores tangentes. 
    Multiplicado por $du\,dv$, nos da un "cuadrito de área" infinitesimal en la superficie curva.
    """)
    st.latex(r"dS = \| \vec{r}_u \times \vec{r}_v \| \, du \, dv")
    st.latex(r"\| \vec{r}_u \times \vec{r}_v \| = \sqrt{N_x^2 + N_y^2 + N_z^2}")
    
    # Mostramos la fórmula simplificada por el motor matemático
    st.info("💡 Expresión simplificada para esta superficie:")
    st.latex(r"dS = \left(" + sp.latex(dS_mag) + r"\right) \, du \, dv")
    
    st.divider()
    
    # Paso 5
    st.markdown("### Planteamiento de la Integral")
    st.write("Finalmente, si quisieras calcular el **área total** de esta superficie, resolverías la siguiente integral doble utilizando los límites de los parámetros:")
    
    # Construcción elegante de la integral con LaTeX
    lim_u = f"^{{{sp.latex(u_max)}}}_{{{sp.latex(u_min)}}}"
    lim_v = f"^{{{sp.latex(v_max)}}}_{{{sp.latex(v_min)}}}"
    st.latex(rf"\text{{Área}} = \iint_S dS = \int{lim_v} \int{lim_u} \left( {sp.latex(dS_mag)} \right) du \, dv")
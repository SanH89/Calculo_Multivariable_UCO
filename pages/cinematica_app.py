import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go

# Configuración del Dashboard
st.set_page_config(page_title="Cinemática y Triedro Móvil", layout="wide")
st.title("🎢 Cinemática Vectorial: Movimiento, Curvatura y Triedro de Frenet")
st.markdown("Analiza la trayectoria de una partícula $\\vec{r}(t)$. El sistema calculará la velocidad, aceleración, curvatura y construirá el sistema de coordenadas local (Triedro Móvil) en tiempo real.")

# --- DEFINICIÓN DE SÍMBOLOS ---
t = sp.symbols('t', real=True)

# --- BARRA LATERAL ---
st.sidebar.header("1. Ecuaciones Paramétricas")
st.sidebar.markdown("Trayectoria $\\vec{r}(t)$:")
x_str = st.sidebar.text_input("x(t):", "3*cos(t)", help="Ejemplo: 3*cos(t)")
y_str = st.sidebar.text_input("y(t):", "3*sin(t)", help="Ejemplo: 3*sin(t)")
z_str = st.sidebar.text_input("z(t):", "t", help="Ejemplo: t")

st.sidebar.header("2. Dominio del Tiempo")
t_min = st.sidebar.number_input("Tiempo inicial (t_min)", value=0.0)
t_max = st.sidebar.number_input("Tiempo final (t_max)", value=15.0)

st.sidebar.header("3. Instante de Análisis")
t0_val = st.sidebar.slider("Evaluación en t₀", float(t_min), float(t_max), float(t_min + (t_max-t_min)/3))

# --- MOTOR MATEMÁTICO SIMBÓLICO (SYMPY) ---
# locals={'t': t} evita errores de conversión asegurando que SymPy use nuestra variable 't'
x_sym = sp.sympify(x_str, locals={'t': t})
y_sym = sp.sympify(y_str, locals={'t': t})
z_sym = sp.sympify(z_str, locals={'t': t})
r_vec = sp.Matrix([x_sym, y_sym, z_sym])

# Derivadas (Velocidad y Aceleración)
v_vec = sp.diff(r_vec, t)
a_vec = sp.diff(v_vec, t)

# --- MOTOR NUMÉRICO Y CINEMÁTICO (NUMPY) ---
# Evaluación numérica en el instante t0
r0 = np.array([float(x_sym.evalf(subs={t: t0_val})), 
               float(y_sym.evalf(subs={t: t0_val})), 
               float(z_sym.evalf(subs={t: t0_val}))])

v0 = np.array([float(v_vec[0].evalf(subs={t: t0_val})), 
               float(v_vec[1].evalf(subs={t: t0_val})), 
               float(v_vec[2].evalf(subs={t: t0_val}))])

a0 = np.array([float(a_vec[0].evalf(subs={t: t0_val})), 
               float(a_vec[1].evalf(subs={t: t0_val})), 
               float(a_vec[2].evalf(subs={t: t0_val}))])

# Cálculos del Triedro de Frenet-Serret
rapidez = np.linalg.norm(v0)

# 1. Vector Tangente Unitario (T)
T_vec = v0 / rapidez if rapidez != 0 else np.zeros(3)

# 2. Vector Normal Unitario (N)
a_T = np.dot(v0, a0) / rapidez if rapidez != 0 else 0
comp_normal = a0 - a_T * T_vec
norma_comp_normal = np.linalg.norm(comp_normal)
N_vec = comp_normal / norma_comp_normal if norma_comp_normal != 0 else np.zeros(3)

# 3. Vector Binormal Unitario (B = T x N)
B_vec = np.cross(T_vec, N_vec)

# 4. Curvatura (k)
cruz_va = np.cross(v0, a0)
curvatura = np.linalg.norm(cruz_va) / (rapidez**3) if rapidez != 0 else 0

# --- PREPARACIÓN DE DATOS PARA GRÁFICOS ---
t_vals = np.linspace(float(t_min), float(t_max), 300)
X = sp.lambdify(t, x_sym, 'numpy')(t_vals) + np.zeros_like(t_vals)
Y = sp.lambdify(t, y_sym, 'numpy')(t_vals) + np.zeros_like(t_vals)
Z = sp.lambdify(t, z_sym, 'numpy')(t_vals) + np.zeros_like(t_vals)

# Escala visual para que las flechas se vean proporcionales al tamaño de la curva
escala = (np.max(X) - np.min(X)) * 0.20
if escala == 0: escala = 1

# --- RENDERIZADO DEL RECURSO ---
col_grafico, col_teoria = st.columns([5, 4])

with col_grafico:
    st.subheader(f"Trayectoria 3D en $t = {t0_val:.2f}$")
    fig = go.Figure()
    
    # Traza de la partícula
    fig.add_trace(go.Scatter3d(x=X, y=Y, z=Z, mode='lines', line=dict(color='#00FFCC', width=5), name='Trayectoria r(t)'))
    
    # Partícula actual
    fig.add_trace(go.Scatter3d(x=[r0[0]], y=[r0[1]], z=[r0[2]], mode='markers', marker=dict(size=8, color='white'), name='Partícula P(t₀)'))
    
    # TRIEDRO MÓVIL
    # Vector Tangente (Cian)
    fig.add_trace(go.Scatter3d(x=[r0[0], r0[0] + T_vec[0]*escala], y=[r0[1], r0[1] + T_vec[1]*escala], z=[r0[2], r0[2] + T_vec[2]*escala], mode='lines+markers', line=dict(color='#00FFFF', width=6), marker=dict(size=4), name='Tangente (T)'))
    
    # Vector Normal (Magenta)
    fig.add_trace(go.Scatter3d(x=[r0[0], r0[0] + N_vec[0]*escala], y=[r0[1], r0[1] + N_vec[1]*escala], z=[r0[2], r0[2] + N_vec[2]*escala], mode='lines+markers', line=dict(color='#FF00FF', width=6), marker=dict(size=4), name='Normal (N)'))
    
    # Vector Binormal (Amarillo)
    fig.add_trace(go.Scatter3d(x=[r0[0], r0[0] + B_vec[0]*escala], y=[r0[1], r0[1] + B_vec[1]*escala], z=[r0[2], r0[2] + B_vec[2]*escala], mode='lines+markers', line=dict(color='#FFFF00', width=6), marker=dict(size=4), name='Binormal (B)'))

    # Ajuste de proporciones gráficas
    fig.update_layout(
        scene=dict(aspectmode='data', xaxis_title='Eje X', yaxis_title='Eje Y', zaxis_title='Eje Z'), 
        height=650, 
        margin=dict(l=0, r=0, b=0, t=0), 
        plot_bgcolor='black', 
        paper_bgcolor='rgb(20,20,20)',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    st.plotly_chart(fig, width='stretch')

with col_teoria:
    st.subheader("📚 Diccionario Analítico y Cinemático")
    
    st.markdown("Selecciona cada concepto para explorar su definición matemática, interpretación física y valores en el instante $t_0$.")
    
    with st.expander("1. Cinemática Básica: Posición, Velocidad y Aceleración", expanded=False):
        st.write("**Vector Posición $\\vec{r}(t)$:** Define la ubicación exacta de la partícula en el espacio.")
        st.latex(r"\vec{r}(t_0) = \langle " + f"{r0[0]:.2f}, {r0[1]:.2f}, {r0[2]:.2f}" + r" \rangle")
        
        st.write("**Vector Velocidad $\\vec{v}(t) = \\vec{r}'(t)$:** Nos dice la dirección inmediata del movimiento y qué tan rápido se avanza.")
        st.latex(r"\vec{v}(t_0) = \langle " + f"{v0[0]:.2f}, {v0[1]:.2f}, {v0[2]:.2f}" + r" \rangle")
        
        st.write("**Rapidez $||\\vec{v}(t)||$:** Es un número escalar. Es lo que marca el velocímetro de un auto.")
        st.latex(r"||\vec{v}(t_0)|| = " + f"{rapidez:.4f}")
        
        st.write("**Vector Aceleración $\\vec{a}(t) = \\vec{v}'(t)$:** Mide el 'tirón' que obliga a la partícula a salirse de la línea recta.")
        st.latex(r"\vec{a}(t_0) = \langle " + f"{a0[0]:.2f}, {a0[1]:.2f}, {a0[2]:.2f}" + r" \rangle")

    with st.expander("2. Descomposición de la Aceleración y Curvatura", expanded=False):
        st.write("La aceleración total se divide en dos componentes ortogonales que explican el comportamiento físico:")
        
        st.markdown("**Aceleración Tangencial ($a_T$):**")
        st.write("Es la proyección de la aceleración sobre la velocidad. **¿Pisas el acelerador o el freno?**")
        st.latex(r"a_T = \frac{\vec{v} \cdot \vec{a}}{||\vec{v}||} = " + f"{a_T:.4f}")
        
        st.markdown(r"**Aceleración Normal ($a_N$):**")
        st.write(r"Es la fuerza perpendicular al movimiento. **¿Giras el volante?** Mide el cambio en la dirección.")
        st.latex(r"a_N = \frac{||\vec{v} \times \vec{a}||}{||\vec{v}||} = " + f"{norma_comp_normal:.4f}")
        
        st.markdown(r"**Curvatura ($\kappa$):**")
        st.write(r"Mide qué tan 'cerrada' es la trayectoria. Una línea recta tiene $\kappa = 0$.")
        st.latex(r"\kappa = \frac{||\vec{v} \times \vec{a}||}{||\vec{v}||^3} = " + f"{curvatura:.4f}")

    with st.expander("3. El Triedro Móvil (Frenet-Serret)", expanded=True):
        st.info("Es un marco de referencia local (un sistema de ejes XYZ propio de la partícula) que viaja y gira junto con ella.")
        
        st.markdown("**Vector Tangente Unitario ($\\vec{T}$):** *(Cian)*")
        st.write("Es la 'mirada' de la partícula. Hacia dónde apunta exactamente en este instante.")
        st.latex(r"\vec{T} = \frac{\vec{v}}{||\vec{v}||}")
        
        st.markdown("**Vector Normal Unitario ($\\vec{N}$):** *(Magenta)*")
        st.write("Es el 'volante'. Siempre apunta hacia el centro de la curvatura de la trayectoria.")
        st.latex(r"\vec{N} = \frac{\vec{T}'}{||\vec{T}'||}")
        
        st.markdown("**Vector Binormal Unitario ($\\vec{B}$):** *(Amarillo)*")
        st.write("Es el eje de 'bisagra', perpendicular al movimiento y al giro. Actúa como el eje de rotación instantáneo.")
        st.latex(r"\vec{B} = \vec{T} \times \vec{N}")

    with st.expander("4. Los Tres Planos Fundamentales", expanded=False):
        st.markdown("""
        *   **Plano Osculador ($\\vec{T}$ y $\\vec{N}$):** El plano que 'mejor besa' a la curva. La aceleración $\\vec{a}$ siempre vive atrapada en este plano.
        *   **Plano Normal ($\\vec{N}$ y $\\vec{B}$):** Es perpendicular a la dirección de movimiento. 
        *   **Plano Rectificante ($\\vec{T}$ y $\\vec{B}$):** El plano sobre el cual la curva intenta 'enderezarse'. 
        """)
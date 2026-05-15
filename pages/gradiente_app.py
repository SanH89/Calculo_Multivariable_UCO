import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff

# Configuración del Dashboard
st.set_page_config(page_title="Cálculo Vectorial: Superficies y Gradiente", layout="wide")
st.title("🧭 Análisis Topológico: Superficies, Gradiente y Derivada Direccional")
st.markdown("Explora la anatomía de una superficie $z = f(x,y)$. Analiza su plano tangente, la dirección de máximo crecimiento (Gradiente) y la tasa de cambio en direcciones arbitrarias.")

# --- DEFINICIÓN DE SÍMBOLOS (Sin supuestos restrictivos para evitar conflictos de parseo) ---
x, y = sp.symbols('x y')

# --- BARRA LATERAL ---
st.sidebar.header("1. Ecuación de la Superficie")
func_str = st.sidebar.text_input("Función z = f(x,y):", "-x**2 - y**2 + 10")

st.sidebar.header("2. Punto de Análisis (P₀)")
x0 = st.sidebar.number_input("Coordenada X (x₀)", value=1.0, step=0.5)
y0 = st.sidebar.number_input("Coordenada Y (y₀)", value=1.0, step=0.5)

st.sidebar.header("3. Vector de Dirección")
theta_deg = st.sidebar.slider("Ángulo de dirección θ (°)", 0, 360, 45)
theta_rad = np.radians(theta_deg)

# --- MOTOR MATEMÁTICO (SYMPY) ---
# Usamos 'locals' para obligar al texto a usar nuestras variables exactas
# y 'evalf' para forzar la evaluación numérica en lugar de fraccionaria.
f = sp.sympify(func_str, locals={'x': x, 'y': y})
z0 = float(f.evalf(subs={x: x0, y: y0}))

# Derivadas Parciales y Gradiente
fx = sp.diff(f, x)
fy = sp.diff(f, y)
grad_f = sp.Matrix([fx, fy])

grad_x0 = float(fx.evalf(subs={x: x0, y: y0}))
grad_y0 = float(fy.evalf(subs={x: x0, y: y0}))

# Vector Normal a la Superficie N = <fx, fy, -1>
N_vec = sp.Matrix([grad_x0, grad_y0, -1])

# Plano Tangente: z - z0 = fx(x0,y0)(x-x0) + fy(x0,y0)(y-y0)
plano_tangente_eq = z0 + grad_x0*(x - x0) + grad_y0*(y - y0)

# Derivada Direccional
u_vec = sp.Matrix([sp.cos(theta_rad), sp.sin(theta_rad)])
u_x, u_y = float(u_vec[0]), float(u_vec[1])
deriv_dir_val = grad_x0 * u_x + grad_y0 * u_y

# --- MOTOR GRÁFICO (NUMPY/PLOTLY) ---
R = 3
x_vals = np.linspace(x0 - R, x0 + R, 40)
y_vals = np.linspace(y0 - R, y0 + R, 40)
X, Y = np.meshgrid(x_vals, y_vals)

f_num = sp.lambdify((x, y), f, 'numpy')
plano_num = sp.lambdify((x, y), plano_tangente_eq, 'numpy')

# TRUCO TENSORIAL: Sumar zeros_like() garantiza que si la función devuelve un número 
# suelto (escalar), este se convierta automáticamente en una matriz de la forma de X.
Z = f_num(X, Y) + np.zeros_like(X)
Z_plano = plano_num(X, Y) + np.zeros_like(X)

# Grilla para campo vectorial (menos puntos para visualizar mejor las flechas)
xg = np.linspace(x0 - R, x0 + R, 12)
yg = np.linspace(y0 - R, y0 + R, 12)
Xg, Yg = np.meshgrid(xg, yg)

U = sp.lambdify((x, y), fx, 'numpy')(Xg, Yg) + np.zeros_like(Xg)
V = sp.lambdify((x, y), fy, 'numpy')(Xg, Yg) + np.zeros_like(Xg)

# --- RENDERIZADO DEL RECURSO ---
col_izq, col_der = st.columns([5, 4])

with col_izq:
    tab_3d, tab_2d = st.tabs(["Topología 3D", "Mapa de Contornos 2D"])
    
    with tab_3d:
        fig3d = go.Figure()
        # Superficie Original (Mantenemos Viridis para el 3D por su textura volumétrica)
        fig3d.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Viridis', opacity=0.8, name='Superficie f(x,y)', showscale=False))
        # Plano Tangente
        fig3d.add_trace(go.Surface(x=X, y=Y, z=Z_plano, colorscale='Reds', opacity=0.4, name='Plano Tangente', showscale=False))
        
        # Punto P0 y Vectores
        fig3d.add_trace(go.Scatter3d(x=[x0], y=[y0], z=[z0], mode='markers', marker=dict(size=6, color='black'), name='Punto P₀'))
        fig3d.add_trace(go.Scatter3d(x=[x0, x0 + float(N_vec[0])*0.5], y=[y0, y0 + float(N_vec[1])*0.5], z=[z0, z0 + float(N_vec[2])*0.5], mode='lines+markers', line=dict(color='white', width=5), name='Vector Normal N'))
        fig3d.add_trace(go.Scatter3d(x=[x0, x0 + grad_x0*0.5], y=[y0, y0 + grad_y0*0.5], z=[z0, z0], mode='lines+markers', line=dict(color='yellow', width=6), name='Gradiente ∇f'))
        
        fig3d.update_layout(
            title="Vista Espacial 3D",
            scene=dict(
                aspectmode='data',
                xaxis_title='Eje X',
                yaxis_title='Eje Y',
                zaxis_title='Altura (Z)'
            ), 
            height=600, 
            margin=dict(l=20, r=20, b=20, t=50),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        st.plotly_chart(fig3d, use_container_width=True)

    with tab_2d:
        # CAMBIO 1: Mapa de colores 'Magma' para oscurecer el fondo y resaltar vectores
        fig2d = ff.create_quiver(Xg, Yg, U, V, scale=0.1, arrow_scale=0.3, name='Campo Gradiente', line=dict(color='rgba(255,255,255,0.2)')) # Campo sutil
        fig2d.add_trace(go.Contour(x=x_vals, y=y_vals, z=Z, colorscale='Magma', showscale=True, name='Elevación Z', colorbar=dict(title="Altura (Z)")))
        
        # CAMBIO 2: Colores de alto contraste para los vectores
        fig2d.add_trace(go.Scatter(x=[x0], y=[y0], mode='markers', marker=dict(size=12, color='#00FFCC'), name='P₀ (Evaluación)')) # Punto Cian Brillante
        fig2d.add_trace(go.Scatter(x=[x0, x0 + grad_x0*0.5], y=[y0, y0 + grad_y0*0.5], mode='lines+markers', line=dict(color='white', width=4), name='∇f (Máx Crecimiento)')) # Vector Blanco Puro
        fig2d.add_trace(go.Scatter(x=[x0, x0 + u_x], y=[y0, y0 + u_y], mode='lines+markers', line=dict(color='#FF3366', width=3), name='Dirección u (Análisis)')) # Vector Rosa Neón
        
        fig2d.update_layout(
            title="Proyección Ortogonal 2D (Curvas de Nivel)",
            height=550, 
            margin=dict(l=60, r=60, b=60, t=60),
            plot_bgcolor='rgb(20, 20, 20)',
            xaxis_title='Eje X',
            yaxis_title='Eje Y',
            yaxis=dict(scaleanchor="x", scaleratio=1), # Garantiza que 90 grados se vean como 90 grados
            legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig2d, use_container_width=True)

with col_der:
    st.subheader("📚 Glosario y Formulación Matemática")
    
    with st.expander("1. La Superficie y el Plano Tangente", expanded=False):
        st.write("**Superficie:** Representación geométrica de $z = f(x,y)$. Puede ser una función de costo en optimización o una distribución térmica.")
        st.write("**Plano Tangente:** Aproximación lineal a la superficie en $P_0$.")
        st.latex(r"z - z_0 = f_x(x_0,y_0)(x - x_0) + f_y(x_0,y_0)(y - y_0)")
        
        st.write("**Vector Normal ($\\vec{N}$):** Vector ortogonal al plano, base de las integrales de superficie.")
        st.latex(r"\vec{N} = \langle f_x, f_y, -1 \rangle = \langle " + f"{grad_x0:.2f}, {grad_y0:.2f}, -1" + r" \rangle")

    # Explicación detallada del mapa de contornos agregada al Dashboard
    with st.expander("2. Interpretación del Mapa 2D (Curvas de Nivel)", expanded=True):
        st.markdown("""
        **¿Qué estoy viendo en el gráfico 2D?**
        Es una vista superior ("vista de dron") de la superficie. Perdimos la dimensión de la altura (Z), así que la representamos con **colores** y **líneas**.
        
        *   **El Gradiente de Color:** La barra lateral indica el valor escalar de la altura $Z$. Los colores claros/cálidos representan picos (alturas máximas), y los oscuros representan valles o profundidades.
        *   **Líneas Equipotenciales:** Cada línea conecta puntos que comparten la misma altitud exacta. Caminar sobre la línea implica no subir ni bajar.
        *   **El Vector Gradiente ($\\nabla f$):** Observa cómo el vector blanco siempre apunta hacia el color más claro (máximo crecimiento) y cruza las líneas de nivel en un ángulo perfecto de **90 grados**.
        """)
        st.latex(r"\nabla f(" + str(x0) + ", " + str(y0) + r") = \langle " + f"{grad_x0:.2f}, {grad_y0:.2f}" + r" \rangle")

    with st.expander("3. Derivada Direccional ($D_{\\vec{u}}f$)", expanded=False):
        st.write("Calcula la pendiente exacta si caminamos desde $P_0$ en la dirección $\\vec{u}$ (Vector Rosa).")
        st.latex(r"D_{\vec{u}}f = \nabla f(x_0, y_0) \cdot \vec{u}")
        st.latex(r"D_{\vec{u}}f = (" + f"{grad_x0:.2f})({u_x:.4f}) + ({grad_y0:.2f})({u_y:.4f}) = {deriv_dir_val:.4f}")
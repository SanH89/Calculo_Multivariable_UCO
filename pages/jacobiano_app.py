import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go

# Configuración del Dashboard
st.set_page_config(page_title="Teorema del Cambio de Variable", layout="wide")
st.title("🔀 Cambio de Variable y El Determinante Jacobiano")
st.markdown("Visualiza cómo una transformación matemática deforma el espacio. El Jacobiano cuantifica exactamente esa deformación para corregir el cálculo de integrales múltiples.")

# --- DEFINICIÓN DE SÍMBOLOS ---
u, v = sp.symbols('u v', real=True)

# --- BARRA LATERAL: ENTRADAS DE TRANSFORMACIÓN ---
st.sidebar.header("1. Transformación T(u, v)")
st.sidebar.info("Define cómo se mapean las variables del plano 'uv' (sencillo) al plano 'xy' (complejo).")

# Selectores rápidos para ejemplos clásicos
ejemplo = st.sidebar.selectbox("Ejemplos Clásicos:", [
    "Coordenadas Polares", 
    "Transformación Lineal (Cizalladura)", 
    "Transformación No Lineal",
    "Personalizado"
])

if ejemplo == "Coordenadas Polares":
    x_def, y_def = "u * cos(v)", "u * sin(v)"
    u_min, u_max, v_min, v_max = 0.0, 5.0, 0.0, 2*np.pi
elif ejemplo == "Transformación Lineal (Cizalladura)":
    x_def, y_def = "2*u + v", "u - v"
    u_min, u_max, v_min, v_max = -2.0, 2.0, -2.0, 2.0
elif ejemplo == "Transformación No Lineal":
    x_def, y_def = "u**2 - v**2", "2*u*v"
    u_min, u_max, v_min, v_max = 0.0, 2.0, 0.0, 2.0
else:
    x_def, y_def = "u", "v"
    u_min, u_max, v_min, v_max = -2.0, 2.0, -2.0, 2.0

x_str = st.sidebar.text_input("Ecuación x(u, v):", x_def)
y_str = st.sidebar.text_input("Ecuación y(u, v):", y_def)

st.sidebar.header("2. Región S en el plano uv")
col1, col2 = st.sidebar.columns(2)
u_i = col1.number_input("u min", value=float(u_min))
u_f = col2.number_input("u max", value=float(u_max))
v_i = col1.number_input("v min", value=float(v_min))
v_f = col2.number_input("v max", value=float(v_max))

# --- MOTOR MATEMÁTICO (SYMPY) ---
try:
    # Evitamos colisiones de parseo inyectando el namespace local
    x_sym = sp.sympify(x_str, locals={'u': u, 'v': v})
    y_sym = sp.sympify(y_str, locals={'u': u, 'v': v})
    
    # 1. Matriz Jacobiana
    xu = sp.diff(x_sym, u)
    xv = sp.diff(x_sym, v)
    yu = sp.diff(y_sym, u)
    yv = sp.diff(y_sym, v)
    
    J_matrix = sp.Matrix([[xu, xv], [yu, yv]])
    
    # 2. Determinante Jacobiano
    J_det = sp.simplify(J_matrix.det())
    
    # Evaluar Jacobiano en el centro de la región para propósitos de métrica
    u_mid = u_i + (u_f - u_i)/2
    v_mid = v_i + (v_f - v_i)/2
    J_val_mid = float(abs(J_det.subs({u: u_mid, v: v_mid})))

    # --- MOTOR GRÁFICO (NUMPY / PLOTLY) ---
    f_x = sp.lambdify((u, v), x_sym, 'numpy')
    f_y = sp.lambdify((u, v), y_sym, 'numpy')

    lineas_u = 15 # Cantidad de líneas en la malla
    lineas_v = 15
    puntos_res = 50 # Resolución por línea para que las curvas se vean suaves

    u_vals = np.linspace(u_i, u_f, lineas_u)
    v_vals = np.linspace(v_i, v_f, lineas_v)
    
    u_dense = np.linspace(u_i, u_f, puntos_res)
    v_dense = np.linspace(v_i, v_f, puntos_res)

    # Construcción eficiente de mallas usando np.nan para cortar trazos
    # Plano UV (Malla Rectangular Perfecta)
    uv_grid_x, uv_grid_y = [], []
    for vi in v_vals:
        uv_grid_x.extend(u_dense.tolist() + [np.nan])
        uv_grid_y.extend(np.full_like(u_dense, vi).tolist() + [np.nan])
    for ui in u_vals:
        uv_grid_x.extend(np.full_like(v_dense, ui).tolist() + [np.nan])
        uv_grid_y.extend(v_dense.tolist() + [np.nan])

    # Plano XY (Malla Transformada)
    xy_grid_x, xy_grid_y = [], []
    # Líneas de v constante (varía u)
    for vi in v_vals:
        X_tmp = f_x(u_dense, np.full_like(u_dense, vi)) + np.zeros_like(u_dense)
        Y_tmp = f_y(u_dense, np.full_like(u_dense, vi)) + np.zeros_like(u_dense)
        xy_grid_x.extend(X_tmp.tolist() + [np.nan])
        xy_grid_y.extend(Y_tmp.tolist() + [np.nan])
    # Líneas de u constante (varía v)
    for ui in u_vals:
        X_tmp = f_x(np.full_like(v_dense, ui), v_dense) + np.zeros_like(v_dense)
        Y_tmp = f_y(np.full_like(v_dense, ui), v_dense) + np.zeros_like(v_dense)
        xy_grid_x.extend(X_tmp.tolist() + [np.nan])
        xy_grid_y.extend(Y_tmp.tolist() + [np.nan])

    # --- RENDERIZADO DEL DASHBOARD ---
    st.markdown("### 🗺️ Mapeo del Espacio Topológico")
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        fig_uv = go.Figure()
        fig_uv.add_trace(go.Scatter(x=uv_grid_x, y=uv_grid_y, mode='lines', line=dict(color='#00FFFF', width=1.5)))
        fig_uv.update_layout(
            title="Espacio de Integración S (Plano uv)",
            xaxis_title="Eje u", yaxis_title="Eje v",
            height=450, margin=dict(l=40, r=40, t=40, b=40),
            plot_bgcolor='rgb(20,20,20)',
            yaxis=dict(scaleanchor="x", scaleratio=1), # Clave para mantener proporción 1:1
            showlegend=False
        )
        st.plotly_chart(fig_uv, use_container_width=True)

    with col_g2:
        fig_xy = go.Figure()
        fig_xy.add_trace(go.Scatter(x=xy_grid_x, y=xy_grid_y, mode='lines', line=dict(color='#FF3366', width=1.5)))
        fig_xy.update_layout(
            title="Región Real R (Plano xy)",
            xaxis_title="Eje x", yaxis_title="Eje y",
            height=450, margin=dict(l=40, r=40, t=40, b=40),
            plot_bgcolor='rgb(20,20,20)',
            yaxis=dict(scaleanchor="x", scaleratio=1),
            showlegend=False
        )
        st.plotly_chart(fig_xy, use_container_width=True)

    # SECCIÓN TEÓRICA / SOCRÁTICA
    st.markdown("---")
    st.subheader("📚 Motor de Inferencia Analítica: El Jacobiano")
    
    c_math1, c_math2 = st.columns([1, 1])
    
    with c_math1:
        with st.expander("1. El Problema Analítico", expanded=True):
            st.write("Imagina que debes integrar una función sobre la región del Plano $xy$ (gráfica derecha). Debido a sus curvas o inclinaciones, definir los límites $dx dy$ es una pesadilla algorítmica.")
            st.write("El **Teorema del Cambio de Variable** nos permite mapear esa región compleja hacia un rectángulo perfecto en el Plano $uv$ (gráfica izquierda), donde los límites de integración son simples constantes numéricas.")
            st.latex(r"\iint_R f(x,y) \, dx \, dy = \iint_S f(x(u,v), y(u,v)) \, |J(u,v)| \, du \, dv")

        with st.expander("2. ¿Qué es exactamente el Jacobiano?", expanded=True):
            st.write("Es la **Tasa de Cambio de Área**. Al pasar del rectángulo perfecto (Plano $uv$) a la figura deformada (Plano $xy$), la malla se estira o se comprime.")
            st.write("Si no multiplicamos por el determinante de la matriz Jacobiana $|J(u,v)|$, estaríamos midiendo mal el área transformada. Es el equivalente a aplicar un *scaler* en un dataset y usar su inversa para no perder la varianza original.")

    with c_math2:
        with st.expander("3. Cálculo de la Matriz Jacobiana", expanded=True):
            st.latex(r"J(u,v) = \frac{\partial(x,y)}{\partial(u,v)} = \det \begin{pmatrix} \frac{\partial x}{\partial u} & \frac{\partial x}{\partial v} \\ \frac{\partial y}{\partial u} & \frac{\partial y}{\partial v} \end{pmatrix}")
            st.markdown("Calculando las derivadas parciales de tu transformación:")
            st.latex(r"J = \det \begin{pmatrix} " + sp.latex(xu) + r" & " + sp.latex(xv) + r" \\ " + sp.latex(yu) + r" & " + sp.latex(yv) + r" \end{pmatrix}")

        with st.expander("4. El Determinante de Transformación", expanded=True):
            st.markdown("Resolviendo el determinante (producto de diagonales):")
            st.latex(r"|J(u,v)| = \left| (" + sp.latex(xu) + r")(" + sp.latex(yv) + r") - (" + sp.latex(xv) + r")(" + sp.latex(yu) + r") \right|")
            st.success(f"**Jacobiano Simplificado:**")
            st.latex(r"J(u,v) = " + sp.latex(J_det))
            
            if J_val_mid != 1:
                st.info(f"💡 Evaluado en el centro de tu malla, el área se distorsiona por un factor de **{J_val_mid:.2f}**. Un cuadro de área 1 en 'uv' equivale a un paralelogramo de área {J_val_mid:.2f} en 'xy'.")
            else:
                st.info("💡 Tu Jacobiano es constante e igual a 1. Esto significa que la transformación rota o desplaza el espacio, pero conserva el área intacta al 100%.")

except Exception as e:
    st.error(f"⚠️ Error matemático: Verifica la notación de tus ecuaciones. Usa '*'' para multiplicar y '**' para potencias.")
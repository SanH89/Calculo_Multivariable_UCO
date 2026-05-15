import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff

# Configuración del Dashboard
st.set_page_config(page_title="Teorema de Green", layout="wide")
st.title("🔄 Teorema de Green e Integrales de Línea")
st.markdown("Comprueba el principio de equivalencia dimensional: El trabajo realizado por un campo vectorial a lo largo de una curva cerrada es exactamente igual a la suma del rotacional en el área interior.")

# --- DEFINICIÓN DE SÍMBOLOS ---
x, y, t, r_polar, theta = sp.symbols('x y t r theta', real=True)

# --- BARRA LATERAL ---
st.sidebar.header("1. Campo Vectorial F(x,y)")
P_str = st.sidebar.text_input("Componente P(x,y):", "-y", help="Fuerza en la dirección X")
Q_str = st.sidebar.text_input("Componente Q(x,y):", "x", help="Fuerza en la dirección Y")

st.sidebar.header("2. Frontera (Curva C)")
st.sidebar.info("La región D será un círculo de radio R, parametrizado como un camino cerrado en sentido antihorario.")
R_val = st.sidebar.number_input("Radio de la región (R)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

# --- MOTOR MATEMÁTICO (SYMPY) ---
try:
    # Parseo de componentes del campo
    P = sp.sympify(P_str, locals={'x': x, 'y': y})
    Q = sp.sympify(Q_str, locals={'x': x, 'y': y})
    
    # 1. PARAMETRIZACIÓN DE LA CURVA (Frontera C)
    x_t = R_val * sp.cos(t)
    y_t = R_val * sp.sin(t)
    dx_dt = sp.diff(x_t, t)
    dy_dt = sp.diff(y_t, t)
    
    # 2. CÁLCULO: INTEGRAL DE LÍNEA (Lado Izquierdo de Green)
    # F(r(t)) * r'(t) dt
    integrando_linea = P.subs({x: x_t, y: y_t}) * dx_dt + Q.subs({x: x_t, y: y_t}) * dy_dt
    integrando_linea_simp = sp.simplify(integrando_linea)
    resultado_linea = sp.integrate(integrando_linea_simp, (t, 0, 2*sp.pi))
    
    # 3. CÁLCULO: ROTACIONAL Y DOBLE INTEGRAL (Lado Derecho de Green)
    dQ_dx = sp.diff(Q, x)
    dP_dy = sp.diff(P, y)
    rotacional = dQ_dx - dP_dy
    rotacional_simp = sp.simplify(rotacional)
    
    # Transformación a polares para la integral doble
    rot_polar = rotacional_simp.subs({x: r_polar*sp.cos(theta), y: r_polar*sp.sin(theta)})
    integrando_doble = rot_polar * r_polar # Multiplicado por el Jacobiano 'r'
    
    int_r = sp.integrate(integrando_doble, (r_polar, 0, R_val))
    resultado_doble = sp.integrate(int_r, (theta, 0, 2*sp.pi))

    # --- MOTOR GRÁFICO (NUMPY/PLOTLY) ---
    grid_lim = R_val + 1
    xg = np.linspace(-grid_lim, grid_lim, 15)
    yg = np.linspace(-grid_lim, grid_lim, 15)
    Xg, Yg = np.meshgrid(xg, yg)
    
    # Evaluación del campo para el Quiver Plot
    P_num = sp.lambdify((x, y), P, 'numpy')
    Q_num = sp.lambdify((x, y), Q, 'numpy')
    
    U = P_num(Xg, Yg) + np.zeros_like(Xg)
    V = Q_num(Xg, Yg) + np.zeros_like(Xg)
    
    # Evaluación de la Curva Paramétrica
    t_vals = np.linspace(0, 2*np.pi, 100)
    X_c = R_val * np.cos(t_vals)
    Y_c = R_val * np.sin(t_vals)
    
    # Calcular vectores del campo SOBRE la curva para mostrar la fuerza de la integral de línea
    U_c = P_num(X_c, Y_c) + np.zeros_like(X_c)
    V_c = Q_num(X_c, Y_c) + np.zeros_like(X_c)

    # --- RENDERIZADO DEL RECURSO ---
    col_viz, col_math = st.columns([5, 4])
    
    with col_viz:
        fig = ff.create_quiver(Xg, Yg, U, V, scale=0.15, arrow_scale=0.3, name='Campo Vectorial F', line=dict(color='rgba(255,255,255,0.3)', width=1))
        
        # Área interior D (Sombreado)
        fig.add_trace(go.Scatter(x=X_c, y=Y_c, fill='toself', fillcolor='rgba(0, 255, 204, 0.2)', line=dict(color='rgba(255,255,255,0)'), name='Región Interior D', hoverinfo='none'))
        
        # Frontera C (Línea)
        fig.add_trace(go.Scatter(x=X_c, y=Y_c, mode='lines', line=dict(color='#00FFCC', width=4), name='Curva Frontera C'))
        
        # Campo vectorial evaluado estrictamente sobre la curva
        fig_q2 = ff.create_quiver(X_c[::5], Y_c[::5], U_c[::5], V_c[::5], scale=0.2, arrow_scale=0.4, line=dict(color='#FF3366', width=2), name='F evaluado en C')
        fig.add_traces(data=fig_q2.data)
        
        fig.update_layout(
            title="Geometría del Teorema de Green",
            height=600,
            xaxis_title="Eje X", yaxis_title="Eje Y",
            yaxis=dict(scaleanchor="x", scaleratio=1), # Anclaje isométrico
            plot_bgcolor='rgb(20,20,20)',
            margin=dict(l=40, r=40, b=40, t=60),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_math:
        st.subheader("⚖️ Comprobación Analítica")
        
        with st.expander("1. Campo Vectorial F(x,y)", expanded=True):
            st.latex(r"\vec{F}(x,y) = \langle P(x,y), Q(x,y) \rangle = \langle " + sp.latex(P) + r", " + sp.latex(Q) + r" \rangle")
            
        st.markdown("---")
            
        with st.expander("2. La Frontera: Integral de Línea", expanded=True):
            st.write("Calculamos la circulación total a lo largo del perímetro de la circunferencia:")
            st.latex(r"\oint_C \vec{F} \cdot d\vec{r} = \int_0^{2\pi} \left[ P(x(t), y(t))x'(t) + Q(x(t), y(t))y'(t) \right] dt")
            st.write("Sustituyendo la parametrización de la frontera:")
            st.latex(r"\int_0^{2\pi} \left( " + sp.latex(integrando_linea_simp) + r" \right) dt")
            st.success(f"**Resultado de la Circulación:**")
            st.latex(r"\mathbf{" + sp.latex(resultado_linea) + r"}")
            
        st.markdown("---")

        with st.expander("3. El Interior: Integral Doble (Rotacional)", expanded=True):
            st.write("Calculamos la suma de las rotaciones microscópicas en toda el área interior $D$:")
            st.latex(r"\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y} = " + sp.latex(dQ_dx) + r" - (" + sp.latex(dP_dy) + r") = " + sp.latex(rotacional_simp))
            st.write("Planteando la integral doble con el Jacobiano polar ($r$):")
            st.latex(r"\iint_D \left(" + sp.latex(rotacional_simp) + r"\right) dA = \int_0^{2\pi} \int_0^{" + str(R_val) + r"} \left(" + sp.latex(rot_polar) + r"\right) \textcolor{red}{r} \, dr \, d\theta")
            st.success(f"**Resultado de la Acumulación Interna:**")
            st.latex(r"\mathbf{" + sp.latex(resultado_doble) + r"}")

        if sp.simplify(resultado_linea - resultado_doble) == 0:
            st.info("💡 **Conclusión:** Ambos resultados son idénticos. El Teorema de Green se cumple analíticamente.")
        else:
            st.error("⚠️ Discrepancia detectada. Revisa la continuidad del campo vectorial.")

except Exception as e:
    st.error("⚠️ Error matemático: Verifica la notación del campo vectorial en la barra lateral.")
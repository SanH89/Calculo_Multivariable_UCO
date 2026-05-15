import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go

# Configuración del Dashboard
st.set_page_config(page_title="Teoremas de Stokes y Gauss", layout="wide")
st.title("🌐 Teoremas Fundamentales del Cálculo Vectorial 3D")
st.markdown("Compara y analiza los dos pilares del cálculo avanzado: El Teorema de Stokes (Rotación/Circulación) y el Teorema de la Divergencia de Gauss (Expansión/Flujo).")

# Selector de Teorema
teorema_sel = st.sidebar.radio("Selecciona el Teorema a Analizar:", ["Teorema de Stokes", "Teorema de la Divergencia (Gauss)"])

# --- DEFINICIÓN DE SÍMBOLOS GLOBAL ---
x, y, z = sp.symbols('x y z', real=True)

if teorema_sel == "Teorema de Stokes":
    st.header("🌪️ Teorema de Stokes")
    st.markdown("Relaciona la integral de línea alrededor de una curva cerrada plana $C$ con la integral de superficie del **rotacional** sobre una superficie abierta $S$ limitada por $C$.")
    
    st.sidebar.header("1. Campo Vectorial F(x,y,z)")
    st.sidebar.info("Ejemplo clásico de rotación: F = <-y, x, z>")
    P_str = st.sidebar.text_input("Componente P:", "-y", key="stokes_P")
    Q_str = st.sidebar.text_input("Componente Q:", "x", key="stokes_Q")
    R_str = st.sidebar.text_input("Componente R:", "z", key="stokes_R")
    
    st.sidebar.header("2. Superficie S (Paraboloide)")
    st.sidebar.markdown("Z = Altura - $x^2$ - $y^2$")
    altura = st.sidebar.slider("Altura de la cúpula", 1.0, 5.0, 4.0)

    # Motor Matemático Stokes
    try:
        P = sp.sympify(P_str, locals={'x':x, 'y':y, 'z':z})
        Q = sp.sympify(Q_str, locals={'x':x, 'y':y, 'z':z})
        R_comp = sp.sympify(R_str, locals={'x':x, 'y':y, 'z':z})
        
        # Rotacional (Nabla x F)
        rot_x = sp.diff(R_comp, y) - sp.diff(Q, z)
        rot_y = sp.diff(P, z) - sp.diff(R_comp, x)
        rot_z = sp.diff(Q, x) - sp.diff(P, y)
        
        # Renderizado Gráfico Stokes
        rad = np.sqrt(altura)
        u_vals = np.linspace(0, rad, 20)
        v_vals = np.linspace(0, 2*np.pi, 30)
        U, V = np.meshgrid(u_vals, v_vals)
        X_s = U * np.cos(V)
        Y_s = U * np.sin(V)
        Z_s = altura - X_s**2 - Y_s**2
        
        # Borde (Curva C) en Z=0
        t_vals = np.linspace(0, 2*np.pi, 50)
        X_c = rad * np.cos(t_vals)
        Y_c = rad * np.sin(t_vals)
        Z_c = np.zeros_like(t_vals)

        col_plot, col_math = st.columns([5, 4])
        
        with col_plot:
            fig = go.Figure()
            # Superficie
            fig.add_trace(go.Surface(x=X_s, y=Y_s, z=Z_s, colorscale='Viridis', opacity=0.7, name='Superficie S', showscale=False))
            # Frontera
            fig.add_trace(go.Scatter3d(x=X_c, y=Y_c, z=Z_c, mode='lines', line=dict(color='#FF3366', width=8), name='Curva Frontera C'))
            
            # Vector Rotacional en el ápice
            fig.add_trace(go.Cone(x=[0], y=[0], z=[altura], u=[float(rot_x.subs({x:0, y:0, z:altura}))], v=[float(rot_y.subs({x:0, y:0, z:altura}))], w=[float(rot_z.subs({x:0, y:0, z:altura}))], sizemode="absolute", sizeref=1.5, colorscale='Reds', name='Rotacional ∇xF', showscale=False))
            
            fig.update_layout(scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z'), height=550, margin=dict(l=0, r=0, b=0, t=0), plot_bgcolor='black', paper_bgcolor='rgb(20,20,20)', legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
            st.plotly_chart(fig, use_container_width=True)

        with col_math:
            st.subheader("📚 Motor de Inferencia y Teoría")
            st.latex(r"\oint_C \vec{F} \cdot d\vec{r} = \iint_S (\nabla \times \vec{F}) \cdot d\vec{S}")
            
            with st.expander("1. 🧠 El Concepto Socrático", expanded=False):
                st.write("**La Extensión de Green al 3D:**")
                st.write("Imagina un aro para hacer burbujas de jabón. La curva **$C$** (línea roja) es el aro de plástico rígido, y la superficie **$S$** (malla 3D) es la película de jabón flexible.")
                st.write("El teorema afirma que, sin importar cómo el viento deforme la burbuja, la suma de todos los pequeños torbellinos (rotacional) sobre su superficie siempre será exactamente igual al trabajo de circulación calculado únicamente a lo largo del aro rígido exterior.")

            with st.expander("2. 🧮 El Campo y su Rotacional", expanded=True):
                st.latex(r"\vec{F} = \langle " + sp.latex(P) + ", " + sp.latex(Q) + ", " + sp.latex(R_comp) + r" \rangle")
                st.write("Calculamos los giros microscópicos $\\nabla \\times \\vec{F}$ mediante el determinante matricial de derivadas parciales:")
                st.latex(r"\nabla \times \vec{F} = \langle " + sp.latex(rot_x) + ", " + sp.latex(rot_y) + ", " + sp.latex(rot_z) + r" \rangle")
            
            with st.expander("3. 🌍 Aplicación en la Vida Real (Ingeniería)", expanded=False):
                st.write("**Electromagnetismo y Ley de Faraday:**")
                st.write("Si asumimos que la línea roja es una espira de alambre de cobre, el Teorema de Stokes nos permite predecir el **voltaje inducido** en ese cable.")
                st.write("¿Cómo? Midiendo la tasa de cambio del **flujo magnético** (el rotacional) que atraviesa el área transversal de la cúpula. Este principio exacto es el que rige el diseño de los generadores hidroeléctricos y los motores eléctricos industriales.")

    except Exception as e:
        st.error("⚠️ Error matemático. Revisa la sintaxis de las ecuaciones del campo F.")

elif teorema_sel == "Teorema de la Divergencia (Gauss)":
    st.header("🧲 Teorema de la Divergencia de Gauss")
    st.markdown("Relaciona el **flujo saliente** de un campo a través de una superficie cerrada $S$, con la acumulación o expansión neta (Divergencia) del campo dentro del **volumen** $V$ encerrado.")
    
    st.sidebar.header("1. Campo Vectorial F(x,y,z)")
    st.sidebar.info("Ejemplo de expansión radial: F = <x, y, z>")
    P_str = st.sidebar.text_input("Componente P:", "x", key="gauss_P")
    Q_str = st.sidebar.text_input("Componente Q:", "y", key="gauss_Q")
    R_str = st.sidebar.text_input("Componente R:", "z", key="gauss_R")
    
    st.sidebar.header("2. Volumen V (Esfera Cerrada)")
    radio = st.sidebar.slider("Radio de la Esfera (R)", 1.0, 5.0, 2.0)

    # Motor Matemático Gauss
    try:
        P = sp.sympify(P_str, locals={'x':x, 'y':y, 'z':z})
        Q = sp.sympify(Q_str, locals={'x':x, 'y':y, 'z':z})
        R_comp = sp.sympify(R_str, locals={'x':x, 'y':y, 'z':z})
        
        # Divergencia (Nabla dot F)
        div_F = sp.diff(P, x) + sp.diff(Q, y) + sp.diff(R_comp, z)
        div_F_simp = sp.simplify(div_F)
        
        # Renderizado Gráfico Gauss
        phi_v = np.linspace(0, np.pi, 20)
        theta_v = np.linspace(0, 2*np.pi, 30)
        PHI, THETA = np.meshgrid(phi_v, theta_v)
        X_e = radio * np.sin(PHI) * np.cos(THETA)
        Y_e = radio * np.sin(PHI) * np.sin(THETA)
        Z_e = radio * np.cos(PHI)
        
        # Malla dispersa para los vectores de flujo
        phi_v_s = np.linspace(0.2, np.pi-0.2, 5)
        theta_v_s = np.linspace(0, 2*np.pi, 8)
        PHI_s, THETA_s = np.meshgrid(phi_v_s, theta_v_s)
        X_v = radio * np.sin(PHI_s) * np.cos(THETA_s)
        Y_v = radio * np.sin(PHI_s) * np.sin(THETA_s)
        Z_v = radio * np.cos(PHI_s)
        
        # Corrección tensorial con np.zeros_like para campos constantes
        P_num = sp.lambdify((x, y, z), P, 'numpy')(X_v, Y_v, Z_v) + np.zeros_like(X_v)
        Q_num = sp.lambdify((x, y, z), Q, 'numpy')(X_v, Y_v, Z_v) + np.zeros_like(Y_v)
        R_num = sp.lambdify((x, y, z), R_comp, 'numpy')(X_v, Y_v, Z_v) + np.zeros_like(Z_v)

        col_plot, col_math = st.columns([5, 4])
        
        with col_plot:
            fig = go.Figure()
            # Esfera Cerrada
            fig.add_trace(go.Surface(x=X_e, y=Y_e, z=Z_e, colorscale='Ice', opacity=0.4, name='Superficie Cerrada S', showscale=False))
            # Campo Vectorial (Flujo atravesando la superficie)
            fig.add_trace(go.Cone(x=X_v.flatten(), y=Y_v.flatten(), z=Z_v.flatten(), u=P_num.flatten(), v=Q_num.flatten(), w=R_num.flatten(), sizemode="absolute", sizeref=radio*0.3, colorscale='YlOrRd', name='Flujo Vectorial F', showscale=False))
            
            fig.update_layout(scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z'), height=550, margin=dict(l=0, r=0, b=0, t=0), plot_bgcolor='black', paper_bgcolor='rgb(20,20,20)', legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
            st.plotly_chart(fig, use_container_width=True)

        with col_math:
            st.subheader("📚 Motor de Inferencia y Teoría")
            st.latex(r"\iint_S \vec{F} \cdot d\vec{S} = \iiint_V (\nabla \cdot \vec{F}) dV")
            
            with st.expander("1. 🧠 El Concepto Socrático", expanded=False):
                st.write("**Flujo Externo vs. Expansión Interna:**")
                st.write("Este teorema conecta el interior de un volumen 3D con su 'cáscara' externa.")
                st.write("Nos dice que calcular la cantidad neta de fluido/energía que atraviesa la superficie cerrada **$S$** (el flujo, representado por las flechas de la gráfica) es matemáticamente idéntico a sumar las tasas de expansión o compresión individuales (la Divergencia) de cada punto dentro de todo el volumen interior **$V$**.")

            with st.expander("2. 🧮 El Campo y su Divergencia", expanded=True):
                st.latex(r"\vec{F} = \langle " + sp.latex(P) + ", " + sp.latex(Q) + ", " + sp.latex(R_comp) + r" \rangle")
                st.write("A diferencia del rotacional (vector), la divergencia es un operador diferencial que produce un **escalar**. Suma las derivadas parciales puras:")
                st.latex(r"\nabla \cdot \vec{F} = \frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y} + \frac{\partial R}{\partial z}")
                st.success(f"**Resultado de la Divergencia:**")
                st.latex(r"\nabla \cdot \vec{F} = " + sp.latex(div_F_simp))
            
            with st.expander("3. 🌍 Aplicación en la Vida Real (Ingeniería)", expanded=False):
                st.write("**Dinámica de Fluidos y Transferencia de Calor:**")
                st.write("Imagina que la esfera es un Data Center completamente sellado. Necesitas saber cuánto **calor total** están generando los servidores en su interior (la integral de la divergencia volumétrica).")
                st.write("Gauss nos dice que no necesitas entrar a medir cada servidor; basta con colocar sensores en la envolvente del edificio y medir el calor neto que escapa a través de los muros y el techo (el flujo superficial). Lo que sale por la 'cáscara' equivale exactamente a lo que se genera internamente.")

    except Exception as e:
        st.error("⚠️ Error matemático. Revisa la sintaxis de las ecuaciones del campo F.")
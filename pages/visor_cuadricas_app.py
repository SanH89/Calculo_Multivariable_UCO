import streamlit as st
import numpy as np
import plotly.graph_objects as go

# Configuración del Dashboard
st.set_page_config(page_title="Explorador de Curvas y Superficies 3D", layout="wide")
st.title("🎨 Explorador de Curvas y Superficies (Cuádricas)")
st.markdown("Visualización interactiva para entender cómo las ecuaciones matemáticas moldean el espacio en 2D y 3D.")

# --- BARRA LATERAL: SELECCIÓN DINÁMICA ---
st.sidebar.header("1. Selección de Figura")
figura = st.sidebar.selectbox("📊 Elige una forma geométrica:", [
    "Cardioide (2D)", "Rosas Polares (2D)", "Cilindros", "Esferas", 
    "Elipsoide", "Paraboloide Elíptico", "Paraboloide Hiperbólico", 
    "Hiperboloide de Una Hoja", "Hiperboloide de Dos Hojas", "Cono Elíptico"
])

st.sidebar.header("2. Controles de Parámetros")

# Inicialización de variables para el gráfico
fig = go.Figure()
ecuacion_latex = ""
explicacion_teorica = ""
es_2d = False

# --- MOTOR MATEMÁTICO Y LÓGICA DE FIGURAS ---

if figura == "Cardioide (2D)":
    es_2d = True
    A = st.sidebar.slider("Parámetro A", 0.1, 3.0, 1.0, 0.1)
    B = st.sidebar.slider("Parámetro B", 0.1, 3.0, 1.0, 0.1)
    
    th = np.linspace(0, 2*np.pi, 200)
    r = A + B * np.cos(th)
    X = r * np.cos(th)
    Y = r * np.sin(th)
    
    fig.add_trace(go.Scatter(x=X, y=Y, mode='lines', fill='toself', name='Cardioide', line=dict(color='#FF3366', width=3)))
    ecuacion_latex = r"r = A + B \cos(\theta)"
    explicacion_teorica = "Es una curva con forma de corazón trazada por un punto en el borde de un círculo que rueda alrededor de otro círculo fijo del mismo radio. Es muy usada en el diseño de micrófonos para captar sonido de frente y cancelar el de atrás."

elif figura == "Rosas Polares (2D)":
    es_2d = True
    tipo = st.sidebar.radio("Función trigonométrica:", ["Coseno", "Seno"])
    a = st.sidebar.slider("Longitud del pétalo (a)", 0.5, 4.0, 2.0, 0.1)
    n = st.sidebar.slider("Frecuencia (n)", 1, 10, 3, 1)
    
    th = np.linspace(0, 2*np.pi, 400)
    if tipo == "Coseno":
        r = a * np.cos(n * th)
        ecuacion_latex = r"r = a \cos(n\theta)"
    else:
        r = a * np.sin(n * th)
        ecuacion_latex = r"r = a \sin(n\theta)"
        
    X = r * np.cos(th)
    Y = r * np.sin(th)
    
    fig.add_trace(go.Scatter(x=X, y=Y, mode='lines', fill='toself', name='Rosa Polar', line=dict(color='#00FFCC', width=2)))
    explicacion_teorica = "Las rosas polares se crean modificando la frecuencia del ángulo. Si 'n' es impar, la flor tendrá 'n' pétalos. Si 'n' es par, tendrá el doble ('2n' pétalos)."

elif figura == "Cilindros":
    tipo = st.sidebar.radio("Tipo de Cilindro:", ["Circular", "Parabólico"])
    if tipo == "Circular":
        r = st.sidebar.slider("Radio", 0.5, 3.0, 1.0, 0.1)
        z_vals = np.linspace(-2, 2, 50)
        th_vals = np.linspace(0, 2*np.pi, 50)
        TH, Z = np.meshgrid(th_vals, z_vals)
        X = r * np.cos(TH)
        Y = r * np.sin(TH)
        fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Viridis', showscale=False))
        ecuacion_latex = r"x^2 + y^2 = r^2"
        explicacion_teorica = "En 3D, si una ecuación no menciona una variable (como la 'z' aquí), significa que la figura se estira infinitamente a lo largo de ese eje, creando un tubo."
    else:
        x_vals = np.linspace(-2, 2, 50)
        z_vals = np.linspace(-2, 2, 50)
        X, Z = np.meshgrid(x_vals, z_vals)
        Y = X**2
        fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Plasma', showscale=False))
        ecuacion_latex = r"y = x^2"
        explicacion_teorica = "Es como tomar la curva de una parábola tradicional y extruirla (estirarla) como si fuera una lámina de techo de zinc."

elif figura == "Esferas":
    radio = st.sidebar.slider("Radio", 0.5, 4.0, 2.0, 0.1)
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    U, V = np.meshgrid(u, v)
    X = radio * np.cos(U) * np.sin(V)
    Y = radio * np.sin(U) * np.sin(V)
    Z = radio * np.cos(V)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Blues', showscale=False))
    ecuacion_latex = r"x^2 + y^2 + z^2 = r^2"
    explicacion_teorica = "La forma tridimensional más perfecta. Todos los puntos de la superficie están a exactamente la misma distancia (radio) del centro."

elif figura == "Elipsoide":
    a = st.sidebar.slider("Eje X (a)", 0.5, 5.0, 4.0, 0.1)
    b = st.sidebar.slider("Eje Y (b)", 0.5, 5.0, 2.5, 0.1)
    c = st.sidebar.slider("Eje Z (c)", 0.5, 5.0, 1.5, 0.1)
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    U, V = np.meshgrid(u, v)
    X = a * np.cos(U) * np.sin(V)
    Y = b * np.sin(U) * np.sin(V)
    Z = c * np.cos(V)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Reds', showscale=False))
    ecuacion_latex = r"\frac{x^2}{a^2} + \frac{y^2}{b^2} + \frac{z^2}{c^2} = 1"
    explicacion_teorica = "Es una esfera estirada o aplastada. Piensa en la forma de un balón de rugby o de fútbol americano. Los parámetros a, b y c controlan qué tan ancha es en cada dirección."

elif figura == "Paraboloide Elíptico":
    a = st.sidebar.slider("Apertura en X (a)", 0.5, 5.0, 2.0, 0.1)
    b = st.sidebar.slider("Apertura en Y (b)", 0.5, 5.0, 3.0, 0.1)
    x_vals = np.linspace(-5, 5, 50)
    y_vals = np.linspace(-5, 5, 50)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = (X**2)/(a**2) + (Y**2)/(b**2)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Viridis', showscale=False))
    ecuacion_latex = r"z = \frac{x^2}{a^2} + \frac{y^2}{b^2}"
    explicacion_teorica = "Tiene forma de copa o antena parabólica. Es una de las formas más importantes en ingeniería para concentrar señales (luz, ondas de radio) en un solo punto."

elif figura == "Paraboloide Hiperbólico":
    a = st.sidebar.slider("Curvatura X (a)", 0.5, 5.0, 2.0, 0.1)
    b = st.sidebar.slider("Curvatura Y (b)", 0.5, 5.0, 3.0, 0.1)
    x_vals = np.linspace(-5, 5, 50)
    y_vals = np.linspace(-5, 5, 50)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = (X**2)/(a**2) - (Y**2)/(b**2)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Plasma', showscale=False))
    ecuacion_latex = r"z = \frac{x^2}{a^2} - \frac{y^2}{b^2}"
    explicacion_teorica = "Famoso por su forma de 'silla de montar' o como una papa frita Pringles. Es interesante porque desde una dirección parece que sube (como un valle) y desde otra parece que baja (como una montaña)."

elif figura == "Hiperboloide de Una Hoja":
    a = st.sidebar.slider("Grosor en X (a)", 0.5, 3.0, 1.5, 0.1)
    b = st.sidebar.slider("Grosor en Y (b)", 0.5, 3.0, 1.5, 0.1)
    c = st.sidebar.slider("Estiramiento Z (c)", 0.5, 3.0, 2.0, 0.1)
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(-2, 2, 50)
    U, V = np.meshgrid(u, v)
    X = a * np.cos(U) * np.cosh(V)
    Y = b * np.sin(U) * np.cosh(V)
    Z = c * np.sinh(V)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Blues', showscale=False))
    ecuacion_latex = r"\frac{x^2}{a^2} + \frac{y^2}{b^2} - \frac{z^2}{c^2} = 1"
    explicacion_teorica = "Es la forma típica de las torres de refrigeración de las plantas de energía. Aunque es curvo, se puede construir completamente cruzando líneas de acero rectas, lo que lo hace muy fuerte estructuralmente."

elif figura == "Hiperboloide de Dos Hojas":
    a = st.sidebar.slider("Apertura en X (a)", 0.5, 3.0, 1.0, 0.1)
    b = st.sidebar.slider("Apertura en Y (b)", 0.5, 3.0, 1.0, 0.1)
    c = st.sidebar.slider("Separación (c)", 0.5, 3.0, 2.0, 0.1)
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(0, 2, 50)
    U, V = np.meshgrid(u, v)
    X = a * np.cos(U) * np.sinh(V)
    Y = b * np.sin(U) * np.sinh(V)
    Z_pos = c * np.cosh(V)
    Z_neg = -c * np.cosh(V)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z_pos, colorscale='Greens', showscale=False))
    fig.add_trace(go.Surface(x=X, y=Y, z=Z_neg, colorscale='Greens', showscale=False))
    ecuacion_latex = r"\frac{z^2}{c^2} - \frac{x^2}{a^2} - \frac{y^2}{b^2} = 1"
    explicacion_teorica = "A diferencia del anterior, este está partido en dos mitades que se alejan una de la otra. Se usa en óptica y en astronomía para modelar trayectorias de cometas que pasan una vez cerca del sol y nunca vuelven."

elif figura == "Cono Elíptico":
    a = st.sidebar.slider("Apertura X (a)", 0.5, 3.0, 1.0, 0.1)
    b = st.sidebar.slider("Apertura Y (b)", 0.5, 3.0, 2.0, 0.1)
    c = st.sidebar.slider("Estiramiento Z (c)", 0.5, 3.0, 3.0, 0.1)
    r_vals = np.linspace(0, 3, 50)
    th_vals = np.linspace(0, 2*np.pi, 50)
    R, TH = np.meshgrid(r_vals, th_vals)
    X = a * R * np.cos(TH)
    Y = b * R * np.sin(TH)
    Z_pos = c * R
    Z_neg = -c * R
    fig.add_trace(go.Surface(x=X, y=Y, z=Z_pos, colorscale='Oranges', showscale=False))
    fig.add_trace(go.Surface(x=X, y=Y, z=Z_neg, colorscale='Oranges', showscale=False))
    ecuacion_latex = r"\frac{x^2}{a^2} + \frac{y^2}{b^2} = \frac{z^2}{c^2}"
    explicacion_teorica = "Formado por líneas rectas que pasan todas por un punto central (el vértice). Se extiende tanto hacia arriba como hacia abajo creando dos 'conos de helado' unidos por la punta."


# --- AJUSTES DE VISUALIZACIÓN ---
if es_2d:
    fig.update_layout(
        height=550, 
        xaxis=dict(title='Eje X', scaleanchor='y', scaleratio=1), 
        yaxis=dict(title='Eje Y', scaleanchor='x', scaleratio=1),
        plot_bgcolor='rgb(20,20,20)',
        paper_bgcolor='rgb(20,20,20)',
        margin=dict(l=40, r=40, b=40, t=40)
    )
else:
    fig.update_layout(
        scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z'), 
        height=600,
        margin=dict(l=0, r=0, b=0, t=0),
        paper_bgcolor='rgb(20,20,20)',
        showlegend=False
    )

# --- RENDERIZADO DEL DASHBOARD ---
col_grafico, col_texto = st.columns([5, 4])

with col_grafico:
    st.subheader(f"Visor: {figura}")
    st.plotly_chart(fig, use_container_width=True)

with col_texto:
    st.subheader("📚 Entendiendo la Figura")
    
    with st.expander("1. Ecuación Matemática", expanded=True):
        st.write("Esta es la regla exacta que le dice a la computadora cómo dibujar cada punto de la figura:")
        st.latex(ecuacion_latex)
        
    with st.expander("2. ¿Qué significa esto en palabras simples?", expanded=True):
        st.write(explicacion_teorica)
        st.info("💡 **Tip:** Mueve los controles en la barra lateral para ver cómo cambian las proporciones de la figura en tiempo real. En matemáticas, a esto se le llama alterar los 'parámetros' de la ecuación.")
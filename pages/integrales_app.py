import streamlit as st
import sympy as sp
import numpy as np

# Configuración del Dashboard
st.set_page_config(page_title="Cálculo Vectorial: Integrales Múltiples", layout="wide")
st.title("🧊 Motor de Resolución: Integrales Dobles y Triples")
st.markdown("Configura los límites y la función integrando. El sistema aplicará automáticamente el Jacobiano correspondiente al sistema de coordenadas seleccionado y resolverá paso a paso.")

# --- DEFINICIÓN DE SÍMBOLOS SIMBÓLICOS ---
# Cartesianas
x, y, z = sp.symbols('x y z', real=True)
# Polares / Cilíndricas
r, theta = sp.symbols('r theta', real=True, positive=True)
# Esféricas
rho, phi = sp.symbols('rho phi', real=True, positive=True)

# Diccionario de Sistemas de Coordenadas y Jacobianos
sistemas = {
    "Cartesiano 2D (x, y)": {"vars": (x, y), "jacobiano": 1, "diff": "dx dy"},
    "Polar 2D (r, θ)": {"vars": (r, theta), "jacobiano": r, "diff": "dr d\\theta"},
    "Cartesiano 3D (x, y, z)": {"vars": (x, y, z), "jacobiano": 1, "diff": "dx dy dz"},
    "Cilíndrico 3D (r, θ, z)": {"vars": (r, theta, z), "jacobiano": r, "diff": "dz dr d\\theta"},
    "Esférico 3D (ρ, φ, θ)": {"vars": (rho, phi, theta), "jacobiano": rho**2 * sp.sin(phi), "diff": "d\\rho d\\phi d\\theta"}
}

# --- BARRA LATERAL: CONFIGURACIÓN DE LA INTEGRAL ---
st.sidebar.header("1. Definición del Problema")
tipo_integral = st.sidebar.radio("Tipo de Integral", ["Integral Doble (2D)", "Integral Triple (3D)"])

if tipo_integral == "Integral Doble (2D)":
    sistema_sel = st.sidebar.selectbox("Sistema de Coordenadas", ["Cartesiano 2D (x, y)", "Polar 2D (r, θ)"])
else:
    sistema_sel = st.sidebar.selectbox("Sistema de Coordenadas", ["Cartesiano 3D (x, y, z)", "Cilíndrico 3D (r, θ, z)", "Esférico 3D (ρ, φ, θ)"])

config = sistemas[sistema_sel]
vars_sim = config["vars"]
jacobiano = config["jacobiano"]

st.sidebar.header("2. Función a Integrar f(•)")
st.sidebar.info("Usa las variables correctas según el sistema: x, y, z, r, theta, rho, phi.")
func_str = st.sidebar.text_input("Función integrando:", "1" if tipo_integral == "Integral Triple (3D)" else "x**2 + y**2" if "x" in str(vars_sim) else "r**2")

st.sidebar.header("3. Límites de Integración")
limites = []
for var in reversed(vars_sim): # Se pide de la más externa a la más interna
    st.sidebar.subheader(f"Límites para diferencial d{var}")
    c1, c2 = st.sidebar.columns(2)
    inf_str = c1.text_input(f"Inf ({var})", "0", key=f"inf_{var}")
    sup_str = c2.text_input(f"Sup ({var})", "2*pi" if str(var) == "theta" else "1", key=f"sup_{var}")
    limites.append((var, inf_str, sup_str))

# Invertir para que quede en el orden: [Interna, Media, Externa] para SymPy
limites.reverse()

# --- PROCESAMIENTO MATEMÁTICO ---
try:
    f = sp.sympify(func_str)
    integrando_real = f * jacobiano
    
    tuplas_integracion = []
    limites_latex = []
    
    for var, inf_s, sup_s in limites:
        inf_val = sp.sympify(inf_s.replace('pi', 'pi'))
        sup_val = sp.sympify(sup_s.replace('pi', 'pi'))
        tuplas_integracion.append((var, inf_val, sup_val))
        limites_latex.append((sp.latex(inf_val), sp.latex(sup_val)))

    # --- RENDERIZADO DEL DASHBOARD ---
    col_teoria, col_calculo = st.columns([1, 1])

    with col_teoria:
        st.markdown("### 📐 Planteamiento Teórico")
        st.write(f"**Sistema seleccionado:** {sistema_sel}")
        
        st.markdown("**1. El Jacobiano de Transformación ($J$):**")
        st.latex(r"J = " + sp.latex(jacobiano))
        
        # --- NUEVA SECCIÓN EXPLICATIVA DEL JACOBIANO ---
        if jacobiano != 1:
            st.info("El sistema inyecta este Jacobiano automáticamente para corregir la distorsión geométrica del diferencial de área o volumen.")
            
            with st.expander("🔍 ¿Por qué se necesita este Jacobiano? (Desarrollo Matemático)"):
                st.write("Al transformar variables, necesitamos un **'peso' o factor de corrección** para no perder la proporción original de la información. El Jacobiano mide exactamente cuánto se estira o comprime el espacio al pasar de una cuadrícula recta a una curva.")
                st.write("Matemáticamente, se obtiene calculando el determinante de la matriz de derivadas parciales:")
                
                if "Polar" in sistema_sel or "Cilíndrico" in sistema_sel:
                    st.latex(r"J = \det \begin{vmatrix} \frac{\partial x}{\partial r} & \frac{\partial x}{\partial \theta} \\ \frac{\partial y}{\partial r} & \frac{\partial y}{\partial \theta} \end{vmatrix} = \det \begin{vmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{vmatrix} = r(\cos^2\theta + \sin^2\theta) = r")
                    st.markdown("**Interpretación Geométrica:** En el espacio polar, los 'cuadritos' de la malla son más grandes a medida que te alejas del centro. Multiplicar por $r$ corrige ese ensanchamiento para que el área calculada sea fiel a la realidad.")
                
                elif "Esférico" in sistema_sel:
                    st.latex(r"J = \det \begin{vmatrix} \frac{\partial x}{\partial \rho} & \frac{\partial x}{\partial \phi} & \frac{\partial x}{\partial \theta} \\ \frac{\partial y}{\partial \rho} & \frac{\partial y}{\partial \phi} & \frac{\partial y}{\partial \theta} \\ \frac{\partial z}{\partial \rho} & \frac{\partial z}{\partial \phi} & \frac{\partial z}{\partial \theta} \end{vmatrix} = \rho^2 \sin(\phi)")
                    st.markdown("**Interpretación Geométrica:** El volumen de un 'cubo esférico' crece cuadráticamente con el radio ($\\rho^2$) y se encoge hacia los polos en función del ángulo cenital ($\\sin\\phi$). Si no agregamos este peso, estaríamos asumiendo erróneamente que un diferencial de volumen en el polo mide lo mismo que uno en el ecuador.")

        st.markdown("**2. Integral Estructurada:**")
        
        latex_int = ""
        for i in range(len(tuplas_integracion)-1, -1, -1):
            latex_int += r"\int_{" + limites_latex[i][0] + r"}^{" + limites_latex[i][1] + r"} "
            
        latex_int += r"\left(" + sp.latex(f) + r"\right) "
        if jacobiano != 1:
            latex_int += r" \textcolor{red}{(" + sp.latex(jacobiano) + r")} "
        latex_int += config["diff"]
        
        st.latex(latex_int)

    with col_calculo:
        st.markdown("### ⚙️ Resolución Paso a Paso")
        
        resultado_actual = integrando_real
        pasos = []
        
        for step, (var, inf_val, sup_val) in enumerate(tuplas_integracion):
            st.markdown(f"**Paso {step + 1}: Integrar respecto a ${var}$**")
            
            int_indef = sp.integrate(resultado_actual, var)
            resultado_actual = sp.integrate(resultado_actual, (var, inf_val, sup_val))
            
            st.latex(r"\int \left(" + sp.latex(integrando_real if step == 0 else pasos[-1]) + r"\right) d" + str(var) + r" = " + sp.latex(int_indef))
            st.latex(r"\text{Evaluando de } " + sp.latex(inf_val) + r" \text{ a } " + sp.latex(sup_val) + r":")
            st.latex(r"\Rightarrow " + sp.latex(resultado_actual))
            st.markdown("---")
            pasos.append(resultado_actual)

        st.success("**Resultado Final:**")
        st.latex(r"\mathbf{" + sp.latex(resultado_actual) + r"}")
        
        if resultado_actual.is_number:
            st.metric(label="Valor Numérico Aproximado", value=f"{float(resultado_actual):.4f}")

except Exception as e:
    st.error("⚠️ Error en el procesamiento matemático.")
    st.warning("Verifica que estás utilizando las variables correctas (ej. `theta` para θ, `rho` para ρ, `phi` para φ) y que los límites estén bien formulados algebraicamente.")
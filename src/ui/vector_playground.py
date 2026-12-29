"""Interactive linear algebra workbench using the existing numerical engines."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.spaces import axioms, parse_values, spaces
from core.vector_operations import operations
from visualization.vector_plots import vector_plot
from .studio import show_chart

SECTIONS = ("Vector Operations","Linear Combinations","Linear Independence","Span Explorer",
            "Basis and Dimension","Subspace Explorer","Vector Space Axioms")
EXAMPLES = {
    "Dependent columns · R³":"1 2 1\n2 4 0\n3 6 1",
    "Line · R²":"2 4\n1 2",
    "Plane · R²":"2 1\n1 3",
    "Full space · R³":"1 0 0\n0 1 0\n0 0 1",
    "Wide matrix":"1 2 0 3\n0 1 2 1",
    "Zero matrix":"0 0\n0 0\n0 0",
}


def _table(a, names=None):
    if not a.size:
        st.caption("Empty basis · the zero subspace")
    else:
        frame = pd.DataFrame(a,columns=names if names is not None else
                             [f"v{i+1}" for i in range(a.shape[1])])
        st.dataframe(frame,hide_index=True,width="stretch")


def _plot(vectors, key, basis=None, highlight=None):
    dim = len(next(iter(vectors.values()))) if vectors else basis.shape[0]
    if basis is not None:
        rank = basis.shape[1]
        label = ("Origin only" if not rank else "Whole ambient space" if rank==dim
                 else "Line through the origin" if rank==1 else "Plane through the origin" if rank==2
                 else f"Subspace of dimension {rank}")
        st.caption(f"{label} · dimension {rank} in R^{dim}")
    if dim in (2,3):
        st.plotly_chart(vector_plot(vectors,basis,highlight),width="stretch",key=key)
    else:
        st.caption(f"Showing coordinates in R^{dim}. A direct plot requires two or three dimensions.")


def _vector_fields(laws=False):
    choice = st.radio("Ambient space",["R²","R³","Custom Rⁿ"],horizontal=True,key="vector_dimension")
    n = (int(st.number_input("Dimension",1,20,5)) if choice=="Custom Rⁿ" else
         2 if choice=="R²" else 3)
    values = []
    for i,col in enumerate(st.columns(3 if laws else 2)):
        default = ([2,1,1],[1,3,-1],[-1,2,0])[i]
        text = " ".join(map(str,(default+[0]*n)[:n]))
        label = ("x","y","z")[i] if laws else ("u","v")[i]
        a = parse_values(col.text_input(label,text,key=f"{label}_{n}"))
        if len(a)!=n:
            raise ValueError(f"Enter exactly {n} coordinates for {label}.")
        values.append(a)
    return values


def _operations():
    u,v = _vector_fields()
    scalar = st.number_input("Scalar c",value=2.0,step=.25)
    q = operations(u,v,scalar)
    for col,label,key in zip(st.columns(5),["u · v","‖u‖","‖v‖","Distance","Angle (°)"],
                             ["dot","norm_u","norm_v","distance","angle"]):
        col.metric(label,"Undefined" if q[key] is None else f"{q[key]:.6g}")
    vectors = {"u":u,"v":v,"u + v":q["sum"],"u − v":q["difference"],"cu":q["scaled"]}
    if q["projection"] is not None:
        vectors["Projection of v onto u"] = q["projection"]
    if q["angle"] is None:
        st.info("A zero vector has no direction. The angle is undefined. Projection requires nonzero u.")
    _table(np.column_stack(list(vectors.values())),list(vectors))
    draw = st.selectbox("Draw the result",list(vectors)[2:])
    _plot({key:vectors[key] for key in ("u","v",draw)},"operation",highlight=draw)
    st.latex(r"\mathrm{proj}_u(v)=\frac{v\cdot u}{u\cdot u}u,\qquad "
             r"\theta=\arccos\frac{u\cdot v}{\|u\|\|v\|}")


def _laws():
    x,y,z = _vector_fields(True)
    a,b = st.columns(2)
    rules = axioms(x,y,z,a.number_input("Scalar a",value=2.),b.number_input("Scalar b",value=-1.))
    rows = [{"Axiom":r["name"],"Test":r["law"],"Left":str(r["left"]),"Right":str(r["right"]),
             "Within tolerance":r["verified"]} for r in rules]
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    st.caption("Equality checks use an absolute tolerance of 10⁻¹⁰ and relative tolerance of 10⁻⁹. "
               "Closure checks the dimension and finite coordinates of each result.")
    st.write("A finite test illustrates the identities for these inputs. A proof must hold for every "
             "allowed vector and scalar. A nonempty subset of a vector space inherits the other laws "
             "once it is closed under addition and scalar multiplication.")
    st.latex(r"A(\alpha x+\beta y)=\alpha Ax+\beta Ay")
    st.write("If Ax and Ay are zero, every such combination stays in the nullspace. "
             "A span is closed because combinations of its generators can be combined again. "
             "The column space is the span of the matrix columns.")


def _matrix(lab):
    options = [*EXAMPLES,"Current image","Custom Rⁿ"]
    preset = st.selectbox("Generators or matrix",options,key="matrix_preset")
    if preset=="Custom Rⁿ":
        a,b = st.columns(2)
        d = int(a.number_input("Dimension",1,20,5))
        count = int(b.number_input("Vector count",1,20,3))
        default = np.eye(d,count,dtype=int)
    elif preset=="Current image":
        default = lab.source.frame.channels[0,:4,:4]
    else:
        default = parse_values(EXAMPLES[preset],True).astype(int)
    tag = f"{preset}_{default.shape}_{st.session_state.revision}"
    value = "\n".join(" ".join(map(str,row)) for row in default)
    text = st.text_area("Matrix A · one row per line, one vector per column",value,
                        key="generators_"+tag,height=130)
    mat = parse_values(text,True)
    if max(mat.shape)>20:
        raise ValueError("Use at most 20 rows and 20 columns.")
    if preset=="Custom Rⁿ" and mat.shape!=default.shape:
        raise ValueError("Match the matrix to the indicated dimension and vector count.")
    if preset.startswith("Dependent") and text==value:
        st.caption("Here v₂ = 2v₁. The pair v₁ and v₃ spans a plane. Pivoted QR may keep the longer v₂ instead of v₁.")
    return mat


def _analyze(lab,section):
    mat = _matrix(lab)
    m,n = mat.shape
    target, weights = np.zeros(m),np.ones(n)
    if section in ("Linear Combinations","Span Explorer"):
        weights = parse_values(st.text_input("Coefficients c · one per column",
                                            " ".join(["1"]*n),key=f"weights_{n}"))
    if section=="Span Explorer":
        target = parse_values(st.text_input("Target b · one coordinate per row",
                                            " ".join(["1"]*m),key=f"target_{m}"))
    tol = 10.**st.slider("Singular-value cutoff · power of ten",-14,0,-9)
    residual_tol = (10.**st.slider("Residual tolerance · power of ten",-14,0,-9)
                    if section=="Span Explorer" else tol)
    q = spaces(mat,target,weights,tol,residual_tol=residual_tol)
    columns = {f"v{i+1}":v for i,v in enumerate(mat.T)}
    a,b,c = st.columns(3)
    a.metric("Matrix",f"{m} × {n}")
    b.metric("Span dimension",q["rank"])
    c.metric("Nullity",q["nullity"])
    st.caption(f"Rank counts singular values strictly above {tol:.1e}. Increasing the cutoff can "
               "treat nearly dependent directions as redundant.")
    if section in ("Linear Combinations","Span Explorer"):
        st.latex(r"Ac=\sum_{j=1}^n c_jv_j")
        vectors = {**columns,"Ac":q["combination"]}
        if section=="Span Explorer":
            st.write(f"**Target {'inside' if q['in_span'] else 'outside'} the numerical span** · "
                     f"residual norm {q['span_residual']:.6g} · threshold {residual_tol:.2g}")
            st.write("Minimum-norm least-squares coefficients",q["weights"])
            _table(np.column_stack((target,q["approximation"],q["residual"])),["b","Fitted b","Residual"])
            st.caption(f"Rank of [A | b] = {q['augmented_rank']}. Membership uses ‖b − Aĉ‖ ≤ "
                       "the residual tolerance. Rank and residual checks can differ near a cutoff.")
            vectors.update({"b":target,"Fitted b":q["approximation"]})
        _table(np.column_stack(list(vectors.values())),list(vectors))
        _plot(vectors,"span",q["column_basis"],"b" if section=="Span Explorer" else "Ac")
    elif section in ("Linear Independence","Basis and Dimension"):
        st.write(f"**{'Independent' if q['independent'] else 'Dependent'} columns** · "
                 f"rank {q['rank']} of {n}")
        _table(mat)
        ids = [f"v{i}" for i in q["original_columns"]]
        st.write("Original columns selected by pivoted QR",", ".join(ids) or "None")
        for j,col in enumerate(q["redundant_columns"]):
            expression = " + ".join(f"({v:.6g}){name}" for name,v in zip(ids,q["relations"][:,j])) or "0"
            st.write(f"v{col} ≈ {expression} · residual {q['relation_errors'][j]:.3g} · "
                     f"limit {q['relation_limits'][j]:.3g} · "
                     f"{'verified' if q['verified'][j] else 'unresolved'}")
        if section=="Linear Independence":
            fig = go.Figure(go.Bar(x=list(range(1,len(q["singular_values"])+1)),y=q["singular_values"]))
            fig.add_hline(y=tol,line_dash="dot",line_color="#c5662b")
            show_chart(fig,"Index","Singular value",260)
            _plot(columns,"independence",q["column_basis"])
        else:
            st.subheader("Original independent columns · pivoted QR")
            _table(q["qr_basis"],ids)
            st.subheader("Orthonormal directions · SVD")
            _table(q["column_basis"])
            st.caption("QR selects input columns. The left singular vectors form a perpendicular unit basis "
                       "of the same numerical column space.")
            _plot({name:columns[name] for name in ids},"basis",q["column_basis"])
    else:
        st.latex(r"\operatorname{rank}(A)+\operatorname{nullity}(A)="
                 +f"{q['rank']}+{q['nullity']}={n}")
        st.write("Rank–nullity verified" if q["rank_nullity_verified"] else "Check the numerical rank.")
        for label,key in (("Column space","column_basis"),("Row space","row_basis"),("Nullspace","null_basis")):
            basis = q[key]
            st.subheader(f"{label} · dimension {basis.shape[1]}")
            _table(basis)
            _plot({f"q{i+1}":v for i,v in enumerate(basis.T)},key,basis)
        st.caption(f"‖A N‖F = {np.linalg.norm(mat@q['null_basis']):.4g} for nullspace basis N. "
                   "Column vectors live in the output space. Row and null vectors live in the input space.")


def render(lab) -> None:
    section = st.radio("Explore",SECTIONS,horizontal=True,key="vector_section")
    st.header(section)
    if section=="Vector Operations":
        _operations()
    elif section=="Vector Space Axioms":
        _laws()
    else:
        _analyze(lab,section)

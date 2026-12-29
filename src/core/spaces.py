"""Small-matrix experiments with explicit numerical cutoffs."""
import numpy as np
from .independence import analyze_independence
from .matrix_analysis import as_matrix, numerical_rank
from .vector_operations import MAX_DIM, linear_combination, vector
from .subspace_engine import analyze_subspaces


def _array(value):
    v=np.asarray(value,dtype=float)
    if not np.isfinite(v).all() or v.size==0 or np.max(abs(v))>1e8:
        raise ValueError("Enter finite values of magnitude ≤ 1e8.")
    return v


def spaces(matrix, target, coefficients, tol=1e-9, *, residual_tol=None):
    """Solve the truncated-SVD least-squares problem, treating columns as generators.

    Singular values must exceed tol. Span membership uses an absolute Euclidean
    residual cutoff, independently adjustable in units of the target vector.
    """
    a,b,v = as_matrix(matrix),vector(target),vector(coefficients)
    if max(a.shape)>MAX_DIM or b.size!=a.shape[0] or v.size!=a.shape[1]:
        raise ValueError("Use up to 20 rows and columns, one target entry per row and one weight per column.")
    if residual_tol is None:
        residual_tol = tol
    for t in (tol,residual_tol):
        if (isinstance(t,bool) or not isinstance(t,(int,float,np.integer,np.floating))
                or not 1e-14<=t<=1):
            raise ValueError("Choose absolute tolerances from 1e-14 to 1.")
    combination = linear_combination(a,v)
    sub = analyze_subspaces(a,rtol=0.0,atol=tol)
    r,s,q = sub.rank,sub.singular_values,sub.column_basis
    relations = analyze_independence(a,rtol=0.0,atol=tol)
    ids = np.asarray(relations.independent_columns,dtype=int)
    fit = sub.row_basis@((q.T@b)/s[:r])
    predicted = a@fit
    residual = b-predicted
    length = float(np.hypot.reduce(residual))
    augmented = numerical_rank(np.column_stack((a,b)),rtol=0.,atol=tol)
    return dict(rank=r,nullity=sub.nullity,columns=a.shape[1],rows=a.shape[0],
                independent=r==a.shape[1],rank_nullity_verified=sub.rank_nullity_verified,
                combination=combination,in_span=length<=residual_tol,span_residual=length,
                residual=residual,residual_tolerance=residual_tol,approximation=predicted,weights=fit,
                augmented_rank=augmented,column_basis=q,row_basis=sub.row_basis,
                null_basis=sub.null_basis,qr_basis=a[:,ids],original_columns=ids+1,
                redundant_columns=np.asarray(relations.redundant_columns,dtype=int)+1,
                relations=relations.coefficients,relation_errors=relations.residuals,
                relation_limits=relations.residual_limits,verified=relations.verified,
                singular_values=s,tolerance=tol)


def axioms(x,y,z,a=2.,b=-1.):
    x,y,z=map(vector,(x,y,z))
    a,b=map(float,_array([a,b]))
    if x.shape!=y.shape or x.shape!=z.shape:
        raise ValueError(f"Use three vectors of the same length (1-{MAX_DIM}).")
    pairs=[
        ("Addition closure",x+y,None),("Scalar closure",a*x,None),
        ("(x + y) + z = x + (y + z)",(x+y)+z,x+(y+z)),
        ("x + y = y + x",x+y,y+x),("x + 0 = x",x+np.zeros_like(x),x),
        ("x + (−x) = 0",x+(-x),np.zeros_like(x)),("1x = x",1*x,x),
        ("a(bx) = (ab)x",a*(b*x),(a*b)*x),
        ("a(x + y) = ax + ay",a*(x+y),a*x+a*y),
        ("(a + b)x = ax + bx",(a+b)*x,a*x+b*x)]
    names = ("Closure under addition","Closure under scalar multiplication","Associativity of addition",
             "Commutativity of addition","Additive identity","Additive inverse","Multiplicative identity",
             "Compatibility of scalar multiplication","Distributivity over vector addition",
             "Distributivity over scalar addition")
    return [{"name":name,"law":label,"left":lhs.tolist(),"right":rhs.tolist() if rhs is not None else f"real vector of length {x.size}",
             "verified":bool(np.allclose(lhs,rhs,rtol=1e-9,atol=1e-10) if rhs is not None else
                             np.isfinite(lhs).all() and lhs.shape==x.shape)} for name,(label,lhs,rhs) in zip(names,pairs,strict=True)]


def parse_values(text, matrix=False):
    rows=[s.replace(","," ").split() for s in text.replace(";",chr(10)).splitlines() if s.strip()]
    if not rows or max(map(len,rows))>MAX_DIM or len(rows)>MAX_DIM or (not matrix and len(rows)!=1):
        raise ValueError(f"Enter up to {MAX_DIM} values per row. Separate matrix rows with a newline.")
    if matrix and len({len(row) for row in rows})>1:
        raise ValueError("All matrix rows must have the same number of entries.")
    try:
        return _array(rows if matrix else rows[0])
    except (ValueError,OverflowError) as exc:
        raise ValueError("Use finite numbers separated by spaces or commas, up to magnitude 1e8.") from exc

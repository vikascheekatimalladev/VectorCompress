"""Plotly views of vectors in their true two- or three-dimensional ambient space."""
import numpy as np
import plotly.graph_objects as go

COLORS = ("#087666","#345db0","#a45a9a","#aa762a","#385361")


def vector_plot(vectors: dict, basis: np.ndarray | None = None, highlight: str | None = None):
    """Draw directions, with a bounded view of a span through the origin."""
    dim = len(next(iter(vectors.values()))) if vectors else basis.shape[0]
    if dim not in (2,3):
        raise ValueError("Only vectors in two or three dimensions can be drawn directly.")
    extent = max([float(np.max(np.abs(a))) for a in vectors.values()]+[0.]) or 1.
    extent *= 1.24
    fig = go.Figure()
    if basis is not None:
        rank = basis.shape[1]
        if rank == 1:
            line = 2*extent*np.outer([-1,1],basis[:,0])
            args = dict(x=line[:,0],y=line[:,1],mode="lines",name="Span",
                        line=dict(color="#77bdb1",width=5,dash="dash"))
            if dim == 2:
                fig.add_scatter(**args)
            else:
                fig.add_trace(go.Scatter3d(z=line[:,2],**args))
        elif rank == 2 and dim == 3:
            corners = extent*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])@basis.T
            fig.add_trace(go.Mesh3d(x=corners[:,0],y=corners[:,1],z=corners[:,2],
                          i=[0,0],j=[1,2],k=[2,3],opacity=.2,color="#087666",name="Span"))
        elif rank == dim and dim == 2:
            fig.add_shape(type="rect",x0=-extent,x1=extent,y0=-extent,y1=extent,
                          line_width=0,fillcolor="rgba(8,118,102,.08)",layer="below")
        elif rank == dim:
            corners = extent*np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
            fig.add_trace(go.Mesh3d(x=corners[:,0],y=corners[:,1],z=corners[:,2],alphahull=0,
                          color="#087666",opacity=.07,name="Whole space",hoverinfo="skip"))
    if not vectors:
        vectors = {"Origin":np.zeros(dim)}
    for i,(label,point) in enumerate(vectors.items()):
        v = np.asarray(point,dtype=float)
        color = "#d16428" if label==highlight else COLORS[i%len(COLORS)]
        width = 5 if label==highlight else 3
        if dim == 2:
            fig.add_scatter(x=[0,v[0]],y=[0,v[1]],mode="lines+markers",name=label,
                            line=dict(color=color,width=width),marker=dict(color=color,size=[4,8]))
            if np.any(v):
                fig.add_annotation(x=v[0],y=v[1],ax=.87*v[0],ay=.87*v[1],axref="x",ayref="y",
                                   text="",showarrow=True,arrowhead=3,arrowwidth=2,arrowcolor=color)
        else:
            fig.add_trace(go.Scatter3d(x=[0,v[0]],y=[0,v[1]],z=[0,v[2]],mode="lines+markers",
                          marker=dict(size=3,color=color),line=dict(width=width+2,color=color),name=label))
            if np.any(v):
                fig.add_trace(go.Cone(x=[v[0]],y=[v[1]],z=[v[2]],u=[v[0]],v=[v[1]],w=[v[2]],
                              anchor="tip",sizemode="absolute",sizeref=.09*extent,showscale=False,
                              colorscale=[[0,color],[1,color]],hoverinfo="skip",showlegend=False))
    axis = dict(range=[-extent,extent],zeroline=True,zerolinecolor="#879ba4",gridcolor="#dae5e4")
    if dim == 2:
        fig.update_xaxes(**axis,title="x",constrain="domain")
        fig.update_yaxes(**axis,title="y",scaleanchor="x",scaleratio=1)
    else:
        fig.update_layout(scene=dict(aspectmode="cube",xaxis=axis,yaxis=axis,zaxis=axis))
    fig.update_layout(height=420,margin=dict(l=16,r=16,t=10,b=14),
                      plot_bgcolor="#f7faf9",legend=dict(orientation="h"))
    return fig

"""Central design tokens; native Streamlit theming owns controls and fonts."""
TOKENS={"sage":"#ccd5ae","light_sage":"#e9edc9","cream":"#fefae0","beige":"#faedcd",
        "tan":"#d4a373","text":"#26332B","green":"#526645","brown":"#865431"}
CSS="""
<style>
:root{--sage:#ccd5ae;--light-sage:#e9edc9;--cream:#fefae0;--beige:#faedcd;--tan:#d4a373;--ink:#26332B}
html{font-size:16px}
.stMainBlockContainer{max-width:1080px;padding-top:2.5rem;padding-bottom:3rem}
h1{font-size:2.4rem!important;line-height:1.15!important;letter-spacing:-.03em}
h2{font-size:1.55rem!important;line-height:1.3!important;margin-top:1.2rem!important}
h3{font-size:1.15rem!important}
p,li{line-height:1.65}
button,input,textarea,select{font-family:inherit}
button,label{font-weight:500!important}
[data-testid="stCaptionContainer"]{color:#43513a!important;opacity:1}
label p{font-weight:500!important}
button:focus-visible,a:focus-visible,input:focus-visible,textarea:focus-visible{
 outline:3px solid #865431!important;outline-offset:3px}
a{color:#405637;text-underline-offset:3px}
.kicker{font-size:.85rem;font-weight:500;letter-spacing:.08em;text-transform:uppercase;margin-bottom:.75rem}
.intro{max-width:760px;margin-bottom:1rem}
.data-card{border:1px solid var(--sage);padding:1rem;background:var(--light-sage);min-height:124px}
.data-card dt{font-size:1.2rem;font-weight:600;margin-bottom:.4rem}
.data-card dd{font-size:.95rem;line-height:1.5;margin:0}
.flow{display:flex;flex-wrap:wrap;align-items:stretch;gap:.6rem;margin:1rem 0}
.flow span{padding:.7rem .9rem;background:var(--light-sage);border:1px solid var(--sage);flex:1;min-width:120px;text-align:center}
.flow b{align-self:center;font-weight:500}
.pipeline-cards span{text-align:left;min-width:0}
.pipeline-cards small{display:block;font-size:.95rem;line-height:1.5;margin-top:.6rem}
.overview-flow{flex-wrap:nowrap;gap:.4rem}
.overview-flow span{min-width:0;padding:.8rem;text-align:left;overflow-wrap:anywhere}
.overview-flow small{display:block;font-size:.9rem;line-height:1.5;margin-top:.6rem}
.overlap-example{display:grid;gap:.5rem;margin:.8rem 0}
.overlap-example div{display:grid;grid-template-columns:minmax(145px,1fr) 2fr;gap:1rem;padding:.7rem .9rem;background:var(--light-sage);border:1px solid var(--sage)}
.overlap-example span{border-left:3px solid #526645;padding-left:.8rem}
.arrival-timeline{display:grid;grid-template-columns:3rem 1fr;align-items:center;gap:1rem;padding:.6rem 1rem}
.arrival-timeline>div{position:relative;height:1rem;border-bottom:2px solid var(--sage);margin-right:.4rem}
.arrival-timeline i{position:absolute;bottom:-5px;width:9px;height:9px;border-radius:50%;background:#526645;transform:translateX(-50%)}
.channel-grid{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:3px;margin:.7rem 0}
.channel-grid i{height:6px;background:#526645;border-radius:2px}
.caption{font-size:.9rem;line-height:1.5}
.card-label{font-size:.85rem;font-weight:500;color:#526645;margin-bottom:.75rem}
.small-title{font-size:1.2rem;font-weight:600;margin-bottom:.5rem}
hr{border-color:var(--sage)}
@media(max-width:700px){
 .stMainBlockContainer{padding:1.2rem 1rem 2rem}
 h1{font-size:1.9rem!important}
 h2{font-size:1.35rem!important}
 .flow{flex-direction:column}
 .flow b{transform:rotate(90deg)}
 .data-card{min-height:0}
}
</style>
"""


def figure_style(fig,title,x,y,height=330):
    fig.update_layout(title=dict(text=title,font=dict(size=17)),xaxis_title=x,yaxis_title=y,
        template="plotly_white",height=height,margin=dict(l=40,r=20,t=125,b=65),
        font=dict(family="Figtree, sans-serif",size=14,color=TOKENS["text"]),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h",y=1.0,yanchor="bottom"),hovermode="closest")
    fig.update_xaxes(gridcolor="#e1dfc7",automargin=True)
    fig.update_yaxes(gridcolor="#e1dfc7",automargin=True)
    return fig

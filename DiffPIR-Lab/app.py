import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image, ImageFilter, ImageDraw
from engine import ROOT, REPO, RUNS, prepare_image, run, history
import yaml

st.set_page_config(page_title='DiffPIR Interactive Lab',page_icon='🔬',layout='wide')
st.sidebar.title('DIFFPIR / LAB')
page=st.sidebar.radio('Navigation',['Introduction','Dégradation','Diffusion','Algorithme','Hyperparamètres','Code source','Restauration réelle','Optimisation','Article scientifique'])
st.sidebar.caption('NTIRE 2023 · Laboratoire pédagogique')
st.title(page)

def demo():
    im=Image.new('RGB',(256,256),'#85b6cf'); d=ImageDraw.Draw(im)
    d.polygon([(0,190),(70,35),(150,180),(205,75),(256,180),(256,256),(0,256)],fill='#466b69')
    d.rectangle((90,150,165,215),fill='#e5c394'); d.polygon([(80,150),(127,110),(175,150)],fill='#9a4935'); d.rectangle((120,180,140,215),fill='#513c32'); return im

def image_input(key):
    f=st.file_uploader('Image propre de référence (recadrée à 256 × 256)',type=['png','jpg','jpeg'],key=key)
    return prepare_image(Image.open(f)) if f else demo()

def show_images(images,labels):
    for col,im,label in zip(st.columns(len(images)),images,labels): col.image(im,caption=label,use_container_width=True)

def params_ui(task):
    defaults={'deblur':(7.,.3,100,12.75),'sr':(8.,.2,100,12.75),'inpaint':(7.,1.,20,0.)}[task]
    a,b=st.columns(2)
    p=dict(lambda_=a.slider('λ — régularisation',.1,25.,defaults[0],.1,key=task+'l'),zeta=b.slider('ζ — bruit neuf',0.,1.,defaults[1],.05,key=task+'z'),iter_num=a.slider('iter_num — étapes demandées',10,200,defaults[2],10,key=task+'n'),noise_level_img=b.number_input('σ nominal (échelle 0–255)',0.,51.,defaults[3],.25,key=task+'s'),seed=int(a.number_input('Seed',0,999999,42,key=task+'seed')),model_name=b.selectbox('Checkpoint',['diffusion_ffhq_10m','256x256_diffusion_uncond'],key=task+'m'),calc_LPIPS=b.checkbox('Calcul LPIPS (poids VGG requis)',True,key=task+'lp'))
    if task=='sr': p['sf']=4
    if task=='inpaint': p['mask_type']=a.selectbox('Masque',['random','box']); v=a.slider('Probabilité de masque aléatoire',.1,.9,.5); p['mask_prob_range']=[v,v]
    return p

if page=='Introduction':
    st.subheader('Restaurer une image par diffusion et optimisation')
    st.latex(r'y=\mathcal H(x)+n')
    st.write('Le problème inverse consiste à retrouver x à partir de y. DiffPIR combine un débruiteur génératif pré-entraîné et une correction de fidélité aux observations.')
    show_images([demo(),demo().filter(ImageFilter.GaussianBlur(5))],['Référence synthétique','Observation floue (illustration)'])
    a,b,c=st.columns(3); a.metric('Tâches','3'); b.metric('NFE de référence','100'); c.metric('Réentraînement','Non requis')
    st.latex(r'\hat x=\arg\min_x \frac{\|y-\mathcal H(x)\|^2}{2\sigma_n^2}+\lambda\mathcal P(x)')
elif page=='Dégradation':
    im=image_input('degrade'); task=st.selectbox('Opérateur',['Flou gaussien','Super-résolution','Inpainting']); rng=np.random.default_rng(42)
    if task=='Flou gaussien': out=im.filter(ImageFilter.GaussianBlur(st.slider('Rayon du flou',0.,15.,3.)))
    elif task=='Super-résolution': sf=st.selectbox('Facteur',[2,4,8]); out=im.resize((256//sf,256//sf),Image.Resampling.BICUBIC)
    else:
        arr=np.array(im); mask=rng.random((256,256))<st.slider('Fraction masquée',0.,.9,.5); arr[mask]=0; out=Image.fromarray(arr)
    sigma=st.slider('Bruit gaussien (pixels)',0.,50.,0.); arr=np.asarray(out,dtype=float); out=Image.fromarray(np.clip(arr+rng.normal(0,sigma,arr.shape),0,255).astype('uint8'))
    show_images([im,out],['Original','Dégradation simulée']); st.info('Simulation indépendante : le pipeline réel utilise les opérateurs du dépôt.')
elif page=='Diffusion':
    im=image_input('diffusion'); t=st.slider('Nombre de transitions de bruitage',0,1000,500); alpha=np.r_[1.,np.cumprod(1-np.linspace(.0001,.02,1000))]; a=alpha[t]; x=np.asarray(im)/127.5-1; eps=np.random.default_rng(42).normal(size=x.shape); xt=np.sqrt(a)*x+np.sqrt(1-a)*eps
    show_images([im,Image.fromarray(np.clip((xt+1)*127.5,0,255).astype('uint8'))],['x₀','xₜ (affichage écrêté)']); st.latex(r'x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon'); st.metric('Coefficient signal',f'{np.sqrt(a):.4f}'); st.line_chart(pd.DataFrame({'Signal':np.sqrt(alpha),'Bruit':np.sqrt(1-alpha)})); st.caption('t=0 désigne ici l’image propre, avant la première transition; le dépôt indexe ses 1000 coefficients de 0 à 999.')
elif page=='Algorithme':
    stages=[('Initialisation',r'x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon','État initial bruité.'),('Prior U-Net',r'x_0^{(t)}=D_\theta(x_t,t)','Estimation propre par le modèle pré-entraîné.'),('Correction HQS',r'\hat x_0^{(t)}=\arg\min_x\|y-H(x)\|^2+\rho_t\|x-x_0^{(t)}\|^2','Respect des observations.'),('Bruit résiduel',r'\hat\epsilon=(x_t-\sqrt{\bar\alpha_t}\hat x_0^{(t)})/\sqrt{1-\bar\alpha_t}','Recalcul après correction.'),('Transition (η=0)',r'x_s=\sqrt{\bar\alpha_s}\hat x_0^{(t)}+\sqrt{1-\bar\alpha_s}(\sqrt{1-\zeta}\hat\epsilon+\sqrt\zeta\epsilon)','Passage au prochain timestep s<t.'),('Répétition',r'\hat x=\hat x_0^{(0)}','Répéter puis retourner l’estimation finale.')]
    i=st.slider('Étape',1,6,1)-1; title,eq,desc=stages[i]; st.progress((i+1)/6); st.subheader(title); st.latex(eq); st.write(desc); st.code(['sqrt_alphas_cumprod','utils_model.model_fn','sr.data_solution','eps','torch.randn_like(x)','util.imsave_batch'][i],language='python')
elif page=='Hyperparamètres':
    task=st.selectbox('Tâche',['deblur','sr','inpaint']); p=params_ui(task); alpha=np.cumprod(1-np.linspace(.0001,.02,1000)); rho=p['lambda_']*max(.001,p['noise_level_img']/255)**2/((1-alpha)/alpha); st.latex(r'\rho_t=\lambda\sigma_n^2/\bar\sigma_t^2'); st.plotly_chart(px.line(x=np.arange(1000),y=rho,log_y=True,labels={'x':'t','y':'ρ'})); st.code(yaml.safe_dump(p),language='yaml'); st.caption('Valeurs effectives pour le runner Lab; pas de prédiction de PSNR.')
elif page=='Code source':
    files=['main_ddpir.py','configs/deblur.yaml','configs/sisr.yaml','configs/inpaint.yaml','utils/utils_model.py','utils/utils_sisr.py','guided_diffusion/unet.py','guided_diffusion/gaussian_diffusion.py','lab_runner.py']; f=st.selectbox('Fichier',files); path=REPO/f
    if path.exists():
        lines=path.read_text(encoding='utf-8').splitlines(); start=st.number_input('Première ligne',1,len(lines),1); st.code('\n'.join(f'{i+1:4}  {lines[i]}' for i in range(start-1,min(start+199,len(lines)))),language='yaml' if f.endswith('yaml') else 'python')
    else: st.warning('Cloner le dépôt ou lancer une première restauration pour générer le runner.')
elif page in ['Restauration réelle','Optimisation']:
    st.warning('Expérience contrôlée : importer une image propre. Le dépôt fabrique lui-même l’observation. Pas de restauration directe d’une observation inconnue.')
    task=st.selectbox('Tâche',['deblur','sr','inpaint']); im=image_input('real'); p=params_ui(task)
    if page=='Optimisation':
        variable=st.selectbox('Variable à étudier',['lambda_','zeta','iter_num']); values=st.text_input('Valeurs séparées par virgules',{'lambda_':'3,7,12','zeta':'0,0.3,0.8','iter_num':'20,50,100'}[variable]); st.caption('Une variable à la fois; même image et seed. Chaque essai recharge le modèle.')
    if st.button('Lancer les expériences' if page=='Optimisation' else 'Lancer DiffPIR',type='primary'):
        st.session_state.pop('last_run', None)
        try:
            configs=[p]
            if page=='Optimisation':
                vals=[float(v.strip()) for v in values.split(',')]; assert 1<=len(vals)<=8,'Maximum 8 essais'; assert all(np.isfinite(v) and ((.1<=v<=25) if variable=='lambda_' else (0<=v<=1) if variable=='zeta' else (10<=v<=200 and v.is_integer())) for v in vals),'Valeurs invalides'; configs=[dict(p,**{variable:int(v) if variable=='iter_num' else v}) for v in vals]
            status=st.empty(); rows=[]
            for j,cfg in enumerate(configs):
                r=run(im,task,cfg,lambda line:status.code(f'Essai {j+1}/{len(configs)}\n{line}')); rows.append(r)
            st.session_state['last_run']=rows[-1]['run']; st.success('Expériences terminées')
        except Exception as e: st.error(str(e))
    if st.session_state.get('last_run'):
        folder=RUNS/st.session_state['last_run']; show_images([Image.open(folder/f'{n}.png') for n in ['reference','degraded','restored']],['Référence','Observation réelle','Sortie DiffPIR']); st.download_button('Image restaurée',(folder/'restored.png').read_bytes(),'restored.png','image/png')
    rows=history()
    if rows:
        df=pd.DataFrame(rows); st.subheader('Historique réel'); st.dataframe(df); st.download_button('Exporter CSV',df.to_csv(index=False),'experiences.csv','text/csv')
        if page=='Optimisation':
            ids=df.image_id.unique(); selected=st.selectbox('Image à comparer',ids); subset=df[(df.image_id==selected)&(df.task==task)]; metric=st.selectbox('Métrique',['psnr','lpips','seconds']); st.plotly_chart(px.scatter(subset,x=variable,y=metric,hover_data=['run','seed','model_name'])); st.caption('Comparer uniquement les essais dont les autres paramètres sont identiques. Temps total incluant chargement.')
elif page=='Article scientifique':
    st.subheader('Zhu et al. — NTIRE 2023'); st.markdown('[Article original](https://arxiv.org/pdf/2305.08995.pdf) · [Dépôt officiel](https://github.com/yuanzhi-zhu/DiffPIR)'); st.write('Résultats publiés : FFHQ, flou gaussien, σ=0.05. Ne pas confondre avec les expériences locales.'); st.table(pd.DataFrame([['DiffPIR','100',27.36,59.65,.236],['DPS','1000',25.46,65.57,.247],['DDRM','20',25.93,101.89,.298],['DPIR','>20',27.79,123.99,.450]],columns=['Méthode','NFE','PSNR','FID','LPIPS'])); st.write('PSNR : fidélité pixel; LPIPS : distance perceptuelle; FID : comparaison de distributions sur un ensemble, non calculée ici sur une seule image.'); st.write('Correspondance : prior → model_fn; sous-problème de données → data_solution (flou/SR analytique); transition → boucle de main_ddpir.py.')
